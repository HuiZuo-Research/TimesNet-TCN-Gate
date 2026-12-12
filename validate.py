"""Protocol, model, future-data, training parity and exact epoch-resume checks."""
import json
import tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
from core.config import ROOT
from core.protocol import configuration,checked_data,Job,make_bundle
from core.extensions import network
from core.classical import forecast
from core.training import train_model,set_reproducibility
from core.fit import fit
from core.storage import write_json

def main():
    (ROOT/"reports").mkdir(exist_ok=True)
    cfg=configuration()
    torch.set_num_threads(cfg["revision"]["cpu_threads"])
    data,_=checked_data(cfg)
    r=cfg["revision"]
    passed=[]
    for stage,case,n in [("A","fold1",481),("A","fold2",721),("A","fold3",961),("B","local",961),
                        ("B","global",3844),("B","cross",2883),("E","only_320",81),("E","joint_320",2964),
                        ("E","original_320",2964),("E","joint_0",2883)]:
        b=make_bundle(cfg,data,Job(stage,case,"tcn",42))
        assert len(b.train)==n
        if stage=="A":
            assert len(b.validation)==81 and b.evaluation is None
        else:
            assert len(b.evaluation)==161
            np.testing.assert_array_equal(b.evaluation.origins,np.arange(1360,1521))
        for c,interval in b.train_intervals_by_condition:
            tar=b.train.target_indices[b.train.condition_ids==c]
            assert tar.min()>=interval.start and tar.max()<interval.end
        assert all(span.end<=1200 for _,span in b.scaler.fit_intervals)
        if case in ("cross","joint_0"):
            assert 4 not in b.scaler.fit_conditions
        passed.append(case+" intervals/windows")
    j=Job("B","local","tcn",42)
    base=make_bundle(cfg,data,j)
    altered=dict(data)
    vals=data[4].values.copy()
    vals[1360:]+=100.
    altered[4]=replace(data[4],values=vals)
    b=make_bundle(cfg,altered,j)
    for left,right in [(base.train,b.train),(base.validation,b.validation)]:
        np.testing.assert_array_equal(left.x,right.x)
        np.testing.assert_array_equal(left.y,right.y)
    np.testing.assert_array_equal(base.scaler.mean,b.scaler.mean)
    np.testing.assert_array_equal(base.evaluation.x[0],b.evaluation.x[0])
    passed.append("test-target perturbation leaves training, validation, scaler and first test history unchanged")
    x=torch.tensor(base.train.x[:2])
    models=list(dict.fromkeys(r["models"]+list(r["variants"].values())+r["controls"]+list(r["neural_baselines"])))
    counts={}
    for name in models:
        set_reproducibility(42)
        model,_,_=network(name,cfg)
        counts[name]=sum(p.numel() for p in model.parameters())
        if hasattr(model,"forward_components"):
            y,a,b,g=model.forward_components(x)
            assert g.shape==(2,80,2) and torch.all(g==.5)
            torch.testing.assert_close(y,(a+b)/2)
        else:
            y=model(x)
        assert y.shape==(2,80,2)
        y.mean().backward()
    passed.append("all neural variants: forward, backward, initial gate and shapes")
    for name in r["classical"]:
        result=forecast(name,base.train.x[0],r)
        assert result.shape==(80,2) and np.isfinite(result).all()
    # Compare ORIGINAL unmodified training function and the checkpointable loop on same CPU, seed, data.
    b=make_bundle(cfg,data,Job("A","fold1","tcn",42))
    settings=dict(cfg["training"],epochs=2)
    cfg=dict(cfg,training=settings)
    device=torch.device("cpu")
    def init():
        set_reproducibility(42)
        return network("tcn",cfg)
    m,p,g=init()
    old=train_model(m,train=b.train,validation=b.validation,config=cfg,model_parameters=p,
                    group_lrs=g,seed=42,device=device)
    with tempfile.TemporaryDirectory() as tmp:
        m,p,g=init()
        hist,summary=fit(m,b.train,b.validation,settings,p,g,42,device,Path(tmp)/"continuous")
        delta=float(np.max(np.abs(hist.validation_mse_scaled-old.history.validation_mse_scaled)))
        assert delta<1e-10
        max_parameter_difference=max((a-b).abs().max().item() for a,b in zip(old.best_state.values(),m.state_dict().values()))
        assert max_parameter_difference==0.
        m,p,g=init()
        fit(m,b.train,b.validation,dict(settings,epochs=1),p,g,42,device,Path(tmp)/"resumed")
        m,p,g=init()
        resumed,_=fit(m,b.train,b.validation,settings,p,g,42,device,Path(tmp)/"resumed")
        np.testing.assert_array_equal(hist.validation_mse_scaled,resumed.validation_mse_scaled)
        assert all(torch.equal(v,m.state_dict()[k]) for k,v in old.best_state.items())
    passed+=["original vs revision training objective and best checkpoint","epoch interruption and exact continuation"]
    output={"passed":passed,"two_epoch_max_validation_delta":delta,
            "max_checkpoint_parameter_difference":max_parameter_difference,"parameter_counts":counts}
    write_json(ROOT/"reports/validation.json",output)
    print(json.dumps(output,indent=2))
if __name__=="__main__":
    main()

