"""Run any subset of additional experiments without archived checkpoints."""
import argparse
from itertools import groupby
import torch
from threadpoolctl import threadpool_limits
from core.protocol import configuration, checked_data
from core.controls import jobs, prepare, run_one
from core.experiment import identity
from frozen_task import validate
from provenance import snapshot

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("experiment","case","model","seed"):
        parser.add_argument("--"+name,nargs="+",type=int if name=="seed" else str)
    parser.add_argument("--profile",choices=["formal","smoke"],default="formal")
    parser.add_argument("--list",action="store_true")
    args = parser.parse_args()
    cfg = configuration()
    validate(cfg)
    selected = [j for j in jobs() if all(not getattr(args,k) or getattr(j,k) in getattr(args,k)
                                        for k in ("experiment","case","model","seed"))]
    if not selected:
        parser.error("No matching jobs")
    if args.list:
        for j in selected:
            print(j)
        print("Total",len(selected))
        return
    torch.set_num_threads(cfg["revision"]["cpu_threads"])
    device = torch.device("cpu")
    data,audit = checked_data(cfg)
    root,version = identity(cfg,args.profile,device)
    version.update(data=audit,frozen_lr=cfg["revision"]["extra_learning_rates"])
    snapshot(root)
    with threadpool_limits(limits=1,user_api="blas"):
        for _,group in groupby(selected,key=lambda j:(j.experiment,j.case)):
            group = list(group)
            bundle = prepare(group[0],cfg,data)
            for j in group:
                print(j,flush=True)
                run_one(j,bundle,data,root,version,device)
    print("Results",root)
if __name__ == "__main__":
    main()
