import hashlib
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, Interval, DevelopmentFold, data_file_path
from .data import (build_e1_fold_bundle, build_final_bundle, build_target_budget_bundle,
                   ChannelScaler, load_conditions, make_windows, DataBundle)

def configuration():
    orig = json.loads((ROOT/"config/original.json").read_text(encoding="utf8"))
    rev = json.loads((ROOT/"config/revision.json").read_text(encoding="utf8"))
    import os
    orig["data_file"] = os.environ.get("OE_WORKBOOK") or rev["data_file"]
    orig["revision"] = rev
    return orig

def checked_data(cfg):
    path=data_file_path(cfg)
    if not path.is_file():
        raise FileNotFoundError("Supply the licensed workbook as described in README.md or run demo.py without data.")
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if cfg["revision"]["sha256"] and digest != cfg["revision"]["sha256"]:
        raise ValueError("Raw workbook hash differs from the frozen dataset")
    frame=pd.read_excel(path,sheet_name=cfg["sheet_name"])
    frame.columns=frame.columns.str.strip()
    required=["t","pitch","z","wave"]
    if not set(required)<=set(frame) or frame.columns.duplicated().any():
        raise ValueError("Unexpected workbook headers")
    if not np.isfinite(frame[required].to_numpy(dtype=float)).all():
        raise ValueError("Missing or nonfinite physical/time observations")
    resets=np.flatnonzero(np.isclose(frame.t,0)).tolist()
    if len(frame)!=6400 or resets!=[0,1600,3200,4800]:
        raise ValueError(f"Unexpected rows or time resets: {len(frame)}, {resets}")
    conditions=load_conditions(cfg)
    audit={"sha256":digest,"sheet":cfg["sheet_name"],"rows":len(frame),"columns":list(frame),
           "resets_zero_based":resets,"missing":frame.isna().sum().to_dict(),
           "channels":["pitch","z"],"units":cfg["revision"]["units"],"sample_hz":80,
           "unit_basis":"expected input units; no angle conversion","per_condition":{}}
    for i,c in conditions.items():
        audit["per_condition"][str(i)]={"n":len(c.time_s),"first_s":c.time_s[0],"last_s":c.time_s[-1],
                                        "pitch_heave_sd_population":c.values.std(0).tolist()}
    return conditions,audit

@dataclass(frozen=True,order=True)
class Job:
    experiment: str
    case: str
    model: str
    seed: int

    def location(self,root):
        return root/self.experiment/self.case/self.model/f"seed_{self.seed:04d}"

def matrix(cfg, controls=True):
    r=cfg["revision"]
    jobs=[]
    def add(stage,cases,models,seeds):
        jobs.extend(Job(stage,c,m,s) for c in cases for m in models for s in seeds)
    folds=[f["name"] for f in cfg["development_folds"]]
    add("A",folds,r["models"],r["seeds"])
    add("B",["local","global","cross"],r["models"],r["seeds"])
    variants=list(r["variants"].values())[1:-1]
    add("C",folds,variants+(r["controls"] if controls else []),r["seeds"])
    add("D",["history"],r["classical"],[0])
    add("D",["local","global"],r["neural_baselines"],r["seeds"])
    for model, spec in r["neural_baselines"].items():
        for i,_ in enumerate(spec["learning_rates"]):
            add("tune",[f"{fold}_lr{i}" for fold in folds],[model],r["tuning_seeds"])
    budgets=cfg["target_budget_protocol"]["budgets"]
    add("E",[f"{arm}_{b}" for arm in ["joint","only","original"] for b in budgets
             if b>0 or arm=="joint"],r["models"],r["seeds"])
    return jobs

def make_bundle(cfg, data, j):
    if j.case=="history":
        scaler=ChannelScaler(np.zeros(2),np.ones(2),(),None,())
        test=Interval(1360,1600)
        windows=make_windows(data[4],scaler,context_length=160,prediction_length=80,target_interval=test)
        return DataBundle(scaler,None,None,windows,(),(),4,Interval(0,0),Interval(0,0),test)
    if j.experiment in ("A","C","tune"):
        fold=next(f for f in cfg["development_folds"] if f["name"]==j.case.split("_")[0])
        return build_e1_fold_bundle(data,cfg,DevelopmentFold.from_dict(fold))
    if j.experiment=="E":
        arm,number=j.case.split("_")
        b=int(number)
        if arm=="original":
            return build_target_budget_bundle(data,cfg,b)
        if arm=="joint":
            bundle=build_target_budget_bundle(data,cfg,b)
            # No validation-based choices for either arm of this comparison.
            return training_only(bundle)
        interval=Interval(0,b)
        scaler=ChannelScaler.fit(data,(4,),interval)
        def windows(span):
            return make_windows(data[4],scaler,context_length=160,prediction_length=80,target_interval=span)
        test=Interval(1360,1600)
        return DataBundle(scaler,windows(interval),None,windows(test),(4,),(),4,interval,
                          Interval(0,0),test,((4,interval),),(),b)
    return build_final_bundle(data,cfg,"local" if j.case=="history" else j.case)

def training_only(bundle):
    from dataclasses import replace
    return replace(bundle,validation=None,validation_conditions=(),validation_interval=Interval(0,0),
                   validation_intervals_by_condition=())

def protocol_details(bundle):
    return {"train_intervals":{str(c):i.to_dict() for c,i in bundle.train_intervals_by_condition},
            "validation_intervals":{str(c):i.to_dict() for c,i in bundle.validation_intervals_by_condition},
            "evaluation_interval":(bundle.evaluation_interval or bundle.validation_interval).to_dict(),
            "target_condition":4,"training_windows":0 if bundle.train is None else len(bundle.train),
            "train_windows_per_condition":{str(c):int((bundle.train.condition_ids==c).sum()) for c in bundle.train_conditions},
            "validation_windows":len(bundle.validation) if bundle.validation is not None else 0,
            "evaluation_windows":len(bundle.evaluation if bundle.evaluation is not None else bundle.validation)}

