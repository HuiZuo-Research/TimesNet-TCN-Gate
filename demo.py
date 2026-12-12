"""Check the implementation on in-memory sinusoids, without experimental records."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from core.classical import forecast
from core.config import ROOT
from core.controls import jobs, prepare, TWIN, construct
from core.data import ConditionData
from core.extensions import network
from core.fit import fit
from core.protocol import configuration, Job, make_bundle
from core.training import set_reproducibility
from frozen_task import validate

def main():
    cfg=configuration()
    validate(cfg)
    torch.set_num_threads(2)
    splits=json.loads((ROOT/"config/split_indices.json").read_text())["splits"]
    for key,spec in splits.items():
        a,b=spec["target_interval"]
        assert spec["first_target_indices"] == list(range(max(a,160),b-79)),key
    time=np.arange(1600)/80
    data={i:ConditionData(i,time,np.stack([np.sin(time*(i+3)),np.cos(time*(i+4))],-1),
                           Path("synthetic")) for i in range(1,5)}
    for fold,n in enumerate((481,721,961),1):
        b=make_bundle(cfg,data,Job("A",f"fold{fold}","tcn",42))
        assert len(b.train)==n and len(b.validation)==81
        for part,windows in [("train",b.train),("validation",b.validation)]:
            np.testing.assert_array_equal(windows.origins,splits[f"E1_fold{fold}_{part}"]["first_target_indices"])
    b=make_bundle(cfg,data,Job("B","local","tcn",42))
    for part,windows in [("train",b.train),("validation",b.validation),("test",b.evaluation)]:
        np.testing.assert_array_equal(windows.origins,splits["final_"+part]["first_target_indices"])
    checked=set()
    for job in jobs():
        key=(job.experiment,job.case)
        if key in checked: continue
        checked.add(key)
        u=prepare(job,cfg,data)
        assert len(u.evaluation)==161
        if job.case.startswith("only_"):
            np.testing.assert_array_equal(u.train.origins,splits["budget_"+job.case[5:]]["first_target_indices"])
    for name in cfg["revision"]["classical"]:
        out=forecast(name,b.train.x[0],cfg["revision"])
        assert out.shape==(80,2) and np.isfinite(out).all()
    with TemporaryDirectory() as tmp:
        for name in [*cfg["revision"]["models"],"static","candidate","detached","dlinear","gru","moderntcn",TWIN]:
            set_reproducibility(42)
            net,p,g=construct(name,cfg,{}) if name==TWIN else network(name,cfg)
            if name=="timesnet_tcn_gate":
                fit(net,b.train,None,dict(cfg["training"],epochs=1,steps_per_epoch=1),p,g,42,
                    torch.device("cpu"),Path(tmp))
            net.eval()
            with torch.inference_mode():
                pred=net(torch.from_numpy(b.evaluation.x[:1]))
                assert tuple(pred.shape)==(1,80,2) and torch.isfinite(pred).all()
    print("OK: synthetic split checks, classical methods, neural forward passes and one Gate update.")
    print("This check uses no measured time histories and gives no estimate of experimental accuracy.")

if __name__=="__main__":
    main()

