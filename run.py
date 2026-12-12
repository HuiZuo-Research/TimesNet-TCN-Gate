"""Batch runner for ship motion prediction experiments."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
from dataclasses import asdict
from pathlib import Path
import os
import sys
import time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from core.config import ROOT
from core.protocol import configuration,checked_data,matrix
from core.experiment import identity,execute
from core.storage import write_json
from core.training import resolve_device

class Tee:
    def __init__(self,terminal,log):
        self.terminal,self.log=terminal,log
    def write(self,message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
        return len(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["audit","list","run","export"])
    parser.add_argument("--experiment",nargs="+",choices=["A","B","C","D","E","F","tune"])
    parser.add_argument("--model",nargs="+")
    parser.add_argument("--case",nargs="+")
    parser.add_argument("--seed",nargs="+",type=int)
    parser.add_argument("--profile",choices=["formal","smoke"],default="formal")
    parser.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    parser.add_argument("--threads",type=int)
    parser.add_argument("--results-version",help="export an existing version folder by its 16-character ID")
    args=parser.parse_args()
    (ROOT/"reports").mkdir(exist_ok=True)
    cfg=configuration()
    from frozen_task import validate
    validate(cfg)
    if args.model:
        aliases={**cfg["revision"]["variants"],"Fixed":"timesnet_tcn_fixed","Gate":"timesnet_tcn_gate"}
        args.model=[aliases.get(name,name) for name in args.model]
    threads=args.threads or cfg["revision"]["cpu_threads"]
    torch.set_num_threads(threads)
    device=resolve_device(args.device)
    if args.action in ("audit","run") and args.experiment!=["F"]:
        data,audit=checked_data(cfg)
    root,version=identity(cfg,args.profile,device)
    if args.results_version:
        if args.action!="export" or len(args.results_version)!=16 or not all(c in "0123456789abcdef" for c in args.results_version):
            parser.error("--results-version requires export and a 16-character version ID")
        root=ROOT/"runs"/args.profile/args.results_version
        if not root.is_dir():
            parser.error("Unknown results version")
        first=next(root.glob("*/*/*/seed_*/config.json"),None)
        if first:
            import json
            cfg=json.loads(first.read_text(encoding="utf8"))["configuration"]
    if args.action=="audit":
        write_json(ROOT/"reports/data_audit.json",audit)
        write_json(ROOT/"reports/environment.json",version["environment"])
        print(audit,version["environment"])
        return
    if args.action=="export" or (args.action=="run" and args.experiment==["F"]):
        from export import summarize
        if not args.results_version:
            from provenance import snapshot
            snapshot(root)
        summarize(root,cfg)
        return
    all_jobs=matrix(cfg)
    jobs=[]
    for j in all_jobs:
        if args.experiment and j.experiment not in args.experiment:
            if not ("C" in args.experiment and j.experiment=="A" and j.model in ("timesnet_tcn_fixed","timesnet_tcn_gate")):
                continue
        if args.model and j.model not in args.model or args.case and j.case not in args.case:
            continue
        if args.seed and j.seed not in args.seed:
            continue
        jobs.append(j)
    if not jobs:
        parser.error("No matching jobs. Historical-window methods use seed 0, case history; use list to inspect.")
    if args.action=="list":
        for j in jobs:
            print(j)
        print("Total",len(jobs))
        return
    if args.profile=="formal":
        neural={j.model for j in jobs if j.experiment=="D" and j.model in cfg["revision"]["neural_baselines"]}
        prereq=[j for j in all_jobs if j.experiment=="tune" and j.model in neural]
        jobs=prereq+[j for j in jobs if j not in prereq]
    root.mkdir(parents=True,exist_ok=True)
    from provenance import snapshot
    snapshot(root)
    (ROOT/"logs").mkdir(exist_ok=True)
    log=ROOT/"logs"/f"{args.profile}_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}.log"
    with log.open("a",encoding="utf8") as f, redirect_stdout(Tee(sys.stdout,f)),redirect_stderr(Tee(sys.stderr,f)),threadpool_limits(limits=1,user_api="blas"):
        import traceback
        print("Result directory",root,"Jobs",len(jobs),"Device",device,flush=True)
        try:
            for j in jobs:
                execute(j,cfg,data,audit,root,version,device)
            if not args.experiment or "F" in args.experiment:
                from export import summarize
                summarize(root,cfg)
        except BaseException:
            traceback.print_exc()
            raise

if __name__=="__main__":
    main()

