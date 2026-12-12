"""Export per-seed scores, t intervals and exact tests from completed runs."""
from itertools import combinations, product
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from core.storage import valid_completion

G, F, W = "timesnet_tcn_gate", "timesnet_tcn_fixed", "tcn_tcn_gate"
CORE = ("tcn", "timesnet", F, G)
BASE = ("dlinear", "moderntcn", "gru")
VARS = ("static", "candidate", "detached")

def paired(scores):
    """Only compute a family when its exact ten matched seeds are available."""
    signs = np.array(list(product((-1,1),repeat=10)))
    out = []
    def family(label, table, pairs):
        rows = []
        for a,b in pairs:
            if a not in table or b not in table:
                return
            d = (table[a]-table[b]).reindex(range(42,52)).to_numpy()
            if not np.isfinite(d).all():
                return
            m = d.mean()
            width = d.std(ddof=1)*t.ppf(.975,9)/np.sqrt(10)
            p = np.mean(abs(signs@d) >= abs(d.sum())-1e-12)
            rows.append(dict(family=label,a=a,b=b,mean_a_minus_b=m,lo=m-width,hi=m+width,
                             seeds_favoring_b=int(sum(d>0)),p=p))
        adj = 0.
        for i,row in enumerate(sorted(rows,key=lambda x:x["p"])):
            adj = min(1.,max(adj,(len(rows)-i)*row["p"]))
            row["p_holm"] = adj
        out.extend(rows)
    def pivot(exp,case):
        x = scores[scores.experiment.isin(exp)&(scores.case==case)]
        return x.pivot(index="seed",columns="model",values="macro_nrmse")
    def gate_pairs(names):
        return [(m,G) for m in names if m!=G]
    av = pd.concat([pivot(["A","C"],"fold"+str(i)) for i in (1,2,3)])
    av = av.groupby(level=0).mean().where(av.groupby(level=0).count()==3)
    family("T8 three-fold mean",av,gate_pairs(CORE+VARS+("stats","scalar","step","component","auxiliary","stacking")))
    for case in ("local","global"):
        x = pivot(["B","D","E-A","E-D"],case)
        family("T9-10 "+case,x,gate_pairs(CORE+BASE))
        family("B1 weights "+case,x,gate_pairs((F,)+VARS)+[(m,F) for m in VARS])
        family("B1 branches "+case,x,combinations(("tcn",G,W),2))
    for case in ("fold1","fold2","fold3","local","global"):
        family("B2 "+case,pivot(["A","B"],case),gate_pairs((F,"tcn")))
    family("T16 C3",pivot(["E-B"],"local"),gate_pairs(CORE+BASE[:2]+("static",)))
    allbudgets=[]
    for n in ("320","640","960","1200"):
        joint = pivot(["E"],"joint_"+n)
        only = pivot(["E","E-C"],"only_"+n)
        family("T15 "+n,joint.join(only.add_suffix("_only")),[(m,m+"_only") for m in CORE])
        family("B3 only "+n,only,combinations(CORE+BASE[:2],2))
        family("B3 joint "+n,joint,combinations(CORE,2))
        allbudgets.append(pivot(["E"],"original_"+n).add_suffix("_"+n))
    family("T14 across budgets",pd.concat(allbudgets,axis=1),
           [("timesnet_"+n,G+"_"+n) for n in ("320","640","960","1200")])
    family("T14 at 1200",pivot(["E"],"original_1200"),gate_pairs(CORE))
    return pd.DataFrame(out,columns=["family","a","b","mean_a_minus_b","lo","hi","seeds_favoring_b","p","p_holm"])

def summarize(root,cfg):
    frames,details,branches,events = [],[],[],[]
    for manifest in sorted(root.glob("*/*/*/seed_*/complete.json")):
        folder = manifest.parent
        if not valid_completion(folder):
            raise ValueError("Invalid result at "+str(folder))
        job = json.loads(manifest.read_text(encoding="utf8"))["job"]
        frames.append(pd.read_csv(folder/"metrics.csv").assign(**job))
        details.append({**json.loads((folder/"training_summary.json").read_text(encoding="utf8")),**job})
        if job["model"]==G and job["experiment"]=="B":
            p=json.loads((folder/"scaler.json").read_text(encoding="utf8"))
            for i,ch in enumerate(("pitch","heave")):
                with np.load(folder/"gate_weights.npz") as pack:
                    w=pack["timesnet_weight"][:,:,i]
                with np.load(folder/"branch_predictions.npz") as bp:
                    for model,coeff in (("timesnet",w),("tcn",1-w)):
                        physical=bp[model][:,:,i]
                        z=(physical-p["mean"][ch])/p["std"][ch]
                        branches.append(dict(**job,channel=ch,branch=model,
                            rms_weighted_std_space=np.sqrt(np.mean((z*coeff)**2)),
                            output_sd=physical.std(),mean_weight=coeff.mean()))
        if (folder/"events.csv").is_file() and job["experiment"]=="B":
            ev=pd.read_csv(folder/"events.csv")
            x=ev[ev.status=="matched"].groupby(["target","event"])[["amplitude_abs","timing_abs_s"]].mean()
            events.append(x.reset_index().assign(**job))
    if not frames:
        raise ValueError("No completed jobs in "+str(root))
    out=root/"tables"
    out.mkdir(exist_ok=True)
    frame=pd.concat(frames,ignore_index=True)
    full=frame[frame.lead_range=="overall"]
    cols=["experiment","case","model","seed"]
    macro=full[full.target=="pitch"][cols+["macro_nrmse"]]
    full.to_csv(out/"Overall_by_seed.csv",index=False)
    frame[frame.lead_range!="overall"].rename(columns={"lead_end":"lead"}).to_csv(out/"Lead_by_seed.csv",index=False)
    macro.groupby(cols[:3]).macro_nrmse.agg(["count","mean","std","median"]).to_csv(out/"Macro_summary.csv")
    pd.DataFrame(details).to_csv(out/"Run_details.csv",index=False)
    if branches:
        pd.DataFrame(branches).to_csv(out/"Weighted_terms.csv",index=False)
    if events:
        pd.concat(events).to_csv(out/"Extrema_by_seed.csv",index=False)
    paired(macro).to_csv(out/"Paired_R2.csv",index=False)
    print("Completed jobs:",len(macro),"Tables:",out)

