import torch
from torch import nn
from torch.nn import functional as F
from .models import build_model, optimizer_group_lrs, AdaptiveTimesNetTCN

class GateVariant(AdaptiveTimesNetTCN):
    def __init__(self,base,variant,params):
        nn.Module.__init__(self)
        self.context_length,self.horizon,self.input_size=160,80,2
        self.timesnet_branch,self.tcn_branch=base.timesnet_branch,base.tcn_branch
        self.variant=variant
        if variant=="static":
            self.gate=nn.Parameter(torch.zeros(1,80,2))
        else:
            ins={"candidate":320,"stats":8}.get(variant,328)
            outs={"scalar":1,"component":2,"step":80}.get(variant,160)
            if ins==328 and outs==160:
                self.gate=base.gate
            else:
                self.gate=nn.Sequential(nn.Linear(ins,params["gate_hidden"]),nn.ReLU(),
                    nn.Dropout(params["gate_dropout"]),nn.Linear(params["gate_hidden"],outs))
                nn.init.zeros_(self.gate[-1].weight)
                nn.init.zeros_(self.gate[-1].bias)

    def forward_components(self,x):
        a,b=self.timesnet_branch(x),self.tcn_branch(x)
        if self.variant=="static":
            weight=self.gate.sigmoid().expand_as(a)
        else:
            parts=[]
            if self.variant!="stats":
                candidates=[a,b] if self.variant!="detached" else [a.detach(),b.detach()]
                parts.extend(y.flatten(1) for y in candidates)
            if self.variant!="candidate":
                parts.append(self._history_stats(x))
            shape={"scalar":(1,1),"component":(1,2),"step":(80,1)}.get(self.variant,(80,2))
            weight=self.gate(torch.cat(parts,1)).sigmoid().reshape(-1,*shape).expand_as(a)
        return weight*a+(1-weight)*b,a,b,weight

class DLinear(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.k=k
        self.trend=nn.Linear(160,80)
        self.season=nn.Linear(160,80)
    def forward(self,x):
        y=x.transpose(1,2)
        trend=F.avg_pool1d(F.pad(y,(self.k//2,self.k//2),mode="replicate"),self.k,stride=1)
        return (self.trend(trend)+self.season(y-trend)).transpose(1,2)

class DirectGRU(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.encoder=nn.GRU(2,h,batch_first=True)
        self.head=nn.Linear(h,160)
    def forward(self,x):
        _,state=self.encoder(x)
        return self.head(state[-1]).reshape(-1,80,2)

class ModernBlock(nn.Module):
    """Large-kernel temporal depthwise convolution and two grouped variable/feature FFNs."""
    def __init__(self,d,large,small,expansion):
        super().__init__()
        width=2*d
        def depth(k):
            return nn.Sequential(nn.Conv1d(width,width,k,padding=k//2,groups=width,bias=False),
                                 nn.BatchNorm1d(width))
        def ffn(groups):
            return nn.Sequential(nn.Conv1d(width,width*expansion,1,groups=groups),nn.GELU(),
                                 nn.Conv1d(width*expansion,width,1,groups=groups))
        self.large,self.small=depth(large),depth(small)
        self.norm=nn.BatchNorm1d(d)
        self.features,self.variables=ffn(2),ffn(d)
    def forward(self,x):
        b,v,d,l=x.shape
        flat=x.reshape(b,v*d,l)
        y=(self.large(flat)+self.small(flat)).reshape(b*v,d,l)
        y=self.features(self.norm(y).reshape(b,v*d,l)).reshape(b,v,d,l)
        y=y.transpose(1,2).reshape(b,d*v,l)
        return x+self.variables(y).reshape(b,d,v,l).transpose(1,2)

class ModernTCN(nn.Module):
    """Single-stage small-data forecasting configuration of the ModernTCN architecture."""
    def __init__(self,p):
        super().__init__()
        d=p["width"]
        self.patch,self.stride=p["patch"],p["stride"]
        self.stem=nn.Conv1d(1,d,self.patch,stride=self.stride)
        self.blocks=nn.Sequential(*(ModernBlock(d,p["large"],p["small"],p["expansion"])
                                    for _ in range(p["blocks"])))
        self.head=nn.Linear(d*(160//self.stride),80)
    def forward(self,x):
        mean=x.mean(1,keepdim=True).detach()
        scale=(x.var(1,unbiased=False,keepdim=True)+1e-5).sqrt().detach()
        y=((x-mean)/scale).transpose(1,2).reshape(-1,1,160)
        y=self.stem(F.pad(y,(0,self.patch-self.stride),mode="replicate"))
        y=self.blocks(y.reshape(len(x),2,*y.shape[1:])).flatten(2)
        return self.head(y).transpose(1,2)*scale+mean

def network(name,cfg,lr=None):
    if name in cfg["models"]:
        p=cfg["models"][name]
        return build_model(name,context_length=160,horizon=80,model_parameters=p),p,optimizer_group_lrs(name,p)
    baselines=cfg["revision"]["neural_baselines"]
    if name in baselines:
        p=baselines[name]
        choices={"dlinear":lambda:DLinear(p["moving_average"]),"gru":lambda:DirectGRU(p["hidden"]),
                 "moderntcn":lambda:ModernTCN(p)}
        return choices[name](),{"learning_rate":lr or p["learning_rates"][0],"weight_decay":.0001},None
    p=cfg["models"]["timesnet_tcn_gate"]
    base=build_model("timesnet_tcn_gate",context_length=160,horizon=80,model_parameters=p)
    model=GateVariant(base,name,p)
    return model,p,optimizer_group_lrs("timesnet_tcn_gate",p)

