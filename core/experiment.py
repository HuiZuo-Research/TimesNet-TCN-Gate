import hashlib
import json
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .classical import forecast
from .config import ROOT,Interval
from .data import ChannelScaler, WindowSet, make_windows
from .engineering import errors
from .extensions import network
from .fit import fit
from .metrics import build_metric_table, reference_standard_deviation
from .models import parameter_count
from .protocol import make_bundle, protocol_details, Job
from .storage import write_json,save_state,digest,valid_completion,run_lock,code_version,environment
from .training import set_reproducibility

def grouped_metrics(windows,pred,scaler,ref):
    spans=[dict(name="overall",start=1,end=80)]
    spans += [dict(name=str(h),start=h,end=h) for h in range(1,81)]
    out=build_metric_table(windows=windows,prediction_scaled=pred,scaler=scaler,reference_std=ref,lead_ranges=spans)
    out["unit"]=out["target"].map({"pitch":"degree","heave":"mm"})
    out["macro_nrmse"]=out.groupby("lead_range")["nrmse"].transform("mean")
    return out

def identity(cfg,profile,device):
    code,files=code_version()
    identity={"code_sha256":code,"source_files":files,"configuration":cfg,"profile":profile,
              "environment":environment(device)}
    value=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    return ROOT/"runs"/profile/value[:16],identity

def tuned_lr(cfg,root,model):
    candidates=cfg["revision"]["neural_baselines"][model]["learning_rates"]
    scores=[]
    for i,lr in enumerate(candidates):
        means=[]
        for fold in cfg["development_folds"]:
            scores_fold=[]
            for seed in cfg["revision"]["tuning_seeds"]:
                folder=Job("tune",f"{fold['name']}_lr{i}",model,seed).location(root)
                if not valid_completion(folder):
                    raise RuntimeError(f"Run tuning before D ({folder})")
                m=pd.read_csv(folder/"metrics.csv")
                scores_fold.append(m.loc[m.lead_range=="overall","macro_nrmse"].iloc[0])
            means.append(np.mean(scores_fold))
        scores.append(float(np.mean(means)))
    win=int(np.argmin(scores))
    return candidates[win],dict(candidates=candidates,fold_mean_scores=scores,chosen=win)

def masking(w,mask):
    return WindowSet(**{f.name:getattr(w,f.name)[mask] for f in fields(w)})

def stacking_data(data,bundle,cfg):
    end=bundle.train_interval.end
    cut=end-cfg["revision"]["stack_calibration_points"]
    scaler=ChannelScaler.fit(data,(4,),Interval(0,cut))
    def windows(span):
        return make_windows(data[4],scaler,context_length=160,prediction_length=80,target_interval=span)
    return (replace(bundle,scaler=scaler,train=windows(Interval(cut,end)),validation=windows(bundle.validation_interval)),
            windows(Interval(0,cut)),cut)

@torch.inference_mode()
def neural_predictions(model,x,device):
    model.eval()
    outputs=[]
    for row in x:
        batch=torch.as_tensor(row[None],device=device)
        if hasattr(model,"forward_components"):
            values=model.forward_components(batch)
        else:
            values=(model(batch),)
        outputs.append([v.cpu().numpy()[0] for v in values])
    return [np.stack(component) for component in zip(*outputs)]

def latency(fn,settings,device):
    def sync():
        if device.type=="cuda":
            torch.cuda.synchronize(device)
    with torch.inference_mode():
        for i in range(settings["warmup"]):
            fn(i)
        sync()
        times=[]
        for i in range(settings["repeats"]):
            sync()
            start=time.perf_counter_ns()
            fn(i)
            sync()
            times.append((time.perf_counter_ns()-start)/1e6)
    return dict(latency_median_ms=float(np.median(times)),latency_p95_ms=float(np.percentile(times,95)),
                latency_batch=1,latency_warmups=settings["warmup"],latency_repeats=len(times),
                latency_scope="forecast only; input already in memory, no IO/scaler/host transfers")

def execute(j,cfg,data,audit,root,identity_record,device):
    folder=j.location(root)
    profile=identity_record["profile"]
    with run_lock(folder):
        if valid_completion(folder):
            print(f"verified skip {j}",flush=True)
            return
        print(f"START {profile} {j}",flush=True)
        r=cfg["revision"]
        bundle=make_bundle(cfg,data,j)
        settings=cfg["training"].copy()
        if j.experiment=="E" and not j.case.startswith("original"):
            settings["epochs"]=r["budget_fixed_epochs"]
        if profile=="smoke":
            settings.update(epochs=1,steps_per_epoch=1)
        tuning={}
        lr=None
        if j.experiment=="tune":
            lr=r["neural_baselines"][j.model]["learning_rates"][int(j.case.split("_lr")[1])]
        elif j.model in r["neural_baselines"] and profile!="smoke":
            lr,tuning=tuned_lr(cfg,root,j.model)
        if j.model=="stacking":
            bundle,base_train,cut=stacking_data(data,bundle,cfg)
        windows=bundle.evaluation if bundle.evaluation is not None else bundle.validation
        detail=protocol_details(bundle)
        if j.model=="stacking":
            detail.update(stacking_base_train=[0,cut],stacking_calibration=[cut,bundle.train_interval.end],
                          stacking_base_windows=len(base_train),train_intervals={"4":{"start":cut,"end":bundle.train_interval.end}})
        record=dict(**identity_record,job=asdict(j),training=settings,data=audit,split=detail,baseline_tuning=tuning)
        write_json(folder/"config.json",record)
        write_json(folder/"scaler.json",bundle.scaler.to_dict())
        set_reproducibility(j.seed)
        classical=j.model in r["classical"]
        revision=cfg["revision"]
        extras={}
        if classical:
            params={}
            start=time.perf_counter()
            pred=np.array([forecast(j.model,row,revision) for row in windows.x])
            summary=dict(best_epoch=None,epochs_executed=0,early_stopped=False,train_seconds=0.,optimizer_steps=0,
                         prediction_seconds=time.perf_counter()-start,selection="origin-local historical fit",parameters=0,trainable_parameters=0)
            hist=pd.DataFrame(columns=["epoch","train_mse_scaled","validation_mse_scaled"])
            components=[pred]
            call=lambda i: forecast(j.model,windows.x[i%len(windows)],revision)
            checkpoint={"method":j.model,"state_dict":{},"description":"no offline parameters; fit per history"}
        else:
            model,params,groups=network(j.model,cfg,lr)
            base_seconds=0.
            if j.model=="stacking":
                base_cfg=dict(settings,epochs=1 if profile=="smoke" else r["stack_base_epochs"])
                for name in ["timesnet","tcn"]:
                    set_reproducibility(j.seed)
                    branch,p,g=network(name,cfg)
                    h0,s0=fit(branch,base_train,None,base_cfg,p,g,j.seed,device,folder/f"base_{name}")
                    h0.to_csv(folder/f"base_{name}/training_history.csv",index=False)
                    write_json(folder/f"base_{name}/summary.json",s0)
                    dest=getattr(model,name+"_branch")
                    dest.load_state_dict(branch.state_dict())
                    dest.requires_grad_(False)
                    base_seconds+=s0["train_seconds"]
                groups={"gate":params["gate_learning_rate"]}
            hist,summary=fit(model,bundle.train,bundle.validation,settings,params,groups,j.seed,device,folder,
                             variant=j.model,aux=r["auxiliary_weight"])
            model.eval()
            if j.model=="stacking":
                summary["gate_train_seconds"]=summary["train_seconds"]
                summary["base_train_seconds"]=base_seconds
                summary["train_seconds"]+=base_seconds
            summary["parameters"],summary["trainable_parameters"]=parameter_count(model)
            start=time.perf_counter()
            components=neural_predictions(model,windows.x,device)
            summary["prediction_seconds"]=time.perf_counter()-start
            tensor=torch.from_numpy(windows.x).to(device)
            call=lambda i:model(tensor[i%len(tensor):i%len(tensor)+1])
            checkpoint={"model":j.model,"state_dict":model.state_dict(),"parameters":params}
        summary.update(latency(call,r["latency"],device if not classical else torch.device("cpu")))
        summary.update(device="cpu" if classical else str(device),model=j.model,seed=j.seed,profile=profile)
        hist.to_csv(folder/"training_history.csv",index=False)
        save_state(folder/"checkpoint.pt",checkpoint)
        # First access to scoring denominators follows fitting/epoch selection.
        span=bundle.evaluation_interval or bundle.validation_interval
        ref=reference_standard_deviation(data[4],span.start,span.end)
        scaler=bundle.scaler
        pred_scaled=components[0]
        truth=scaler.inverse_transform(windows.y)
        pred=scaler.inverse_transform(pred_scaled)
        if pred.shape!=truth.shape or pred.shape[1:]!=(80,2) or not np.isfinite(pred).all():
            raise ValueError("Invalid forecast")
        raw=data[4].values[windows.target_indices]
        np.testing.assert_allclose(truth,raw,rtol=1e-5,atol=1e-6)
        index=dict(origin_index=windows.origins,history_index=windows.origins[:,None]+np.arange(-160,0),
                   target_index=windows.target_indices,target_time_s=data[4].time_s[windows.target_indices],
                   origin_time_s=data[4].time_s[windows.origins],condition=windows.condition_ids,
                   channels=np.array(["pitch","heave"]),units=np.array(["degree","mm"]))
        np.savez_compressed(folder/"predictions.npz",true=truth,prediction=pred,**index)
        table=grouped_metrics(windows,pred_scaled,scaler,ref)
        table.to_csv(folder/"metrics.csv",index=False)
        summary["macro_nrmse"]=float(table.macro_nrmse.iloc[0])
        summary["evaluation_reference_sd"]=ref.tolist()
        if len(components)==4:
            _,a,b,g=components
            np.testing.assert_allclose(pred_scaled,g*a+(1-g)*b,rtol=1e-5,atol=1e-6)
            np.savez_compressed(folder/"gate_weights.npz",timesnet_weight=g,**index)
            np.savez_compressed(folder/"branch_predictions.npz",timesnet=scaler.inverse_transform(a),
                                tcn=scaler.inverse_transform(b),**index)
            pd.concat([grouped_metrics(windows,v,scaler,ref).assign(branch=name)
                       for name,v in [("timesnet",a),("tcn",b)]]).to_csv(folder/"branch_metrics.csv",index=False)
        events,phase=errors(truth,pred,scaler.inverse_transform(windows.x),windows.origins,r["events"],r["frequency_search_hz"])
        events.to_csv(folder/"events.csv",index=False)
        phase.to_csv(folder/"phase.csv",index=False)
        write_json(folder/"training_summary.json",summary)
        files={p.relative_to(folder).as_posix():digest(p) for p in folder.rglob("*")
               if p.is_file() and p.name not in {".lock","resume.pt","complete.json"} and not p.name.endswith(".tmp")}
        write_json(folder/"complete.json",{"job":asdict(j),"profile":profile,"files":files})
        for tmp in folder.rglob("resume.pt"):
            tmp.unlink()
        print(f"DONE {j}: macro={summary['macro_nrmse']:.6f}",flush=True)

