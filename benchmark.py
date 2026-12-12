"""Sequentially time saved predictors on identical C4 histories without training."""
import argparse,json,time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from core.config import ROOT
from core.protocol import checked_data,configuration,Job
from core.storage import valid_completion,environment,write_json
from core.experiment import identity
from core.training import resolve_device
from core.extensions import network
from core.classical import forecast

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--profile",default="formal",choices=["formal","smoke"])
    args=parser.parse_args()
    cfg=configuration(); r=cfg["revision"]
    torch.set_num_threads(r["cpu_threads"]); device=resolve_device(args.device)
    root,_=identity(cfg,args.profile,device)
    data,_=checked_data(cfg)
    # Every timer sees the same sequence of 160-point histories; time excludes disk IO.
    seq=[data[4].values[k-160:k] for k in range(1360,1521)]
    rows=[]
    for path in sorted(root.glob("*/*/*/seed_*/complete.json")):
        folder=path.parent
        if path.relative_to(root).parts[0].startswith("E-"):
            continue
        if not valid_completion(folder):
            raise ValueError(f"Integrity check failed: {folder}")
        record=json.loads((folder/"config.json").read_text(encoding="utf8"))
        j=Job(**record["job"])
        if j.experiment.startswith("E-"):
            continue
        spec=json.loads((folder/"scaler.json").read_text())
        mu=np.array([spec["mean"][k] for k in ["pitch","heave"]])
        sd=np.array([spec["std"][k] for k in ["pitch","heave"]])
        seed_cols=dict(experiment=j.experiment,case=j.case,model=j.model,seed=j.seed)
        if j.model in r["classical"]:
            def predict(x):
                return forecast(j.model,x,r)
            sync=lambda:None
            target="cpu"
        else:
            m,_,_=network(j.model,cfg)
            ck=torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
            m.load_state_dict(ck["state_dict"]); m.to(device).eval()
            def predict(x):
                inp=torch.from_numpy(((x-mu)/sd).astype(np.float32)[None]).to(device)
                return m(inp)[0].cpu().numpy().astype(np.float64)*sd+mu
            sync=(lambda:torch.cuda.synchronize(device)) if device.type=="cuda" else (lambda:None)
            target=str(device)
        with torch.inference_mode(),threadpool_limits(limits=1,user_api="blas"):
            for k in range(r["latency"]["warmup"]):
                predict(seq[k])
            for k in range(r["latency"]["repeats"]):
                sync(); start=time.perf_counter_ns()
                pred=predict(seq[k]); sync()
                elapsed=(time.perf_counter_ns()-start)/1e6
                if pred.shape!=(80,2):
                    raise ValueError("Invalid prediction shape")
                rows.append(dict(**seed_cols,trial=k,device=target,batch=1,ms=elapsed))
    if not rows:
        parser.error("No completed checkpoints in the selected profile and hardware version")
    table=pd.DataFrame(rows)
    out=root/"tables";out.mkdir(exist_ok=True)
    table.to_csv(out/"Latency_sequential_trials.csv",index=False)
    summary=table.groupby(["experiment","case","model","seed","device","batch"]).ms.agg(
        median_ms="median",p95_ms=lambda v:v.quantile(.95),repeats="count").reset_index()
    summary.to_csv(out/"Latency_sequential.csv",index=False)
    write_json(out/"Latency_method.json",dict(environment=environment(device),warmup=r["latency"]["warmup"],
        scope="direct 160x2 in-memory physical history to 80x2 physical output; includes scaling, host/device transfer, inference, inverse scaling; excludes IO and acquisition",
        common_origins="warmups 1360 onwards; timed origins 1360 onwards",single_process=True,concurrency_note="Run after other training workers have exited."))
    print("Benchmarked",len(summary),"completed runs")
if __name__=="__main__":
    main()

