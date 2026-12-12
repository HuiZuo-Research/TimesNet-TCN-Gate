import copy
import random
import time
import numpy as np
import pandas as pd
import torch
from .training import (_condition_balanced_loader,_optimizer,channel_balanced_mse,
                       set_reproducibility,validation_mse)
from .storage import save_state

def fit(model, train, validation, settings, params, groups, seed, device, folder, *, variant="", aux=.25):
    """Resume at a fully committed epoch, including dropout RNG and sampler state."""
    folder.mkdir(parents=True,exist_ok=True)
    set_reproducibility(seed)
    model.to(device)
    opt=_optimizer(model,learning_rate=params["learning_rate"],weight_decay=params["weight_decay"],group_lrs=groups)
    loader=_condition_balanced_loader(train,batch_size=settings["train_batch_size"],
                                     steps_per_epoch=settings["steps_per_epoch"],seed=seed)
    sampler=loader.sampler.generator
    path=folder/"resume.pt"
    rows=[]
    best=float("inf")
    best_epoch=0
    best_state=None
    stale=0
    elapsed=0.
    if path.exists():
        s=torch.load(path,map_location="cpu",weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["optimizer"])
        sampler.set_state(s["sampler"])
        torch.set_rng_state(s["rng"])
        random.setstate(s["python"])
        np.random.set_state(s["numpy"])
        if device.type=="cuda":
            torch.cuda.set_rng_state_all(s["cuda"])
        rows,best,best_epoch,best_state,stale,elapsed=(s[k] for k in ("rows","best","best_epoch","best_state","stale","elapsed"))
    start=time.perf_counter()
    for epoch in range(len(rows)+1,settings["epochs"]+1):
        if validation is not None and stale>=settings["patience"]:
            break
        model.train()
        if variant=="stacking":
            model.timesnet_branch.eval()
            model.tcn_branch.eval()
        sums=torch.zeros(2,dtype=torch.float64)
        count=0
        objectives=[]
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            if variant=="auxiliary":
                out,a,b,_=model.forward_components(x)
                loss=channel_balanced_mse(out,y)+aux*(channel_balanced_mse(a,y)+channel_balanced_mse(b,y))/2
            else:
                out=model(x)
                loss=channel_balanced_mse(out,y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at epoch {epoch}")
            sums+=((out-y)**2).sum((0,1)).detach().cpu().to(torch.float64)
            objectives.append(loss.detach().item())
            count+=y.shape[0]*y.shape[1]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),settings["gradient_clip"])
            opt.step()
        train_mse=(sums/count).numpy()
        vm=validation_mse(model,validation,batch_size=1,device=device) if validation is not None else None
        value=float(vm.mean()) if vm is not None else None
        if vm is not None and not np.isfinite(vm).all():
            raise ValueError("Nonfinite validation loss")
        if value is None or value < best-settings["min_delta"]:
            best=float("inf") if value is None else value
            best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            stale=0
        else:
            stale+=1
        rows.append({"epoch":epoch,"training_objective":np.mean(objectives),"train_mse_scaled":train_mse.mean(),
                     "train_pitch":train_mse[0],"train_heave":train_mse[1],"validation_mse_scaled":value,
                     "val_pitch":None if vm is None else vm[0],"val_heave":None if vm is None else vm[1]})
        duration=elapsed+time.perf_counter()-start
        save_state(path,dict(model=model.state_dict(),optimizer=opt.state_dict(),sampler=sampler.get_state(),
              rng=torch.get_rng_state(),python=random.getstate(),numpy=np.random.get_state(),
              cuda=torch.cuda.get_rng_state_all() if device.type=="cuda" else [],rows=rows,
              best=best,best_epoch=best_epoch,best_state=best_state,stale=stale,elapsed=duration))
        if epoch==1 or epoch%10==0:
            print(f"  epoch {epoch}: train {train_mse.mean():.6g}, val {value}",flush=True)
    if best_state is None:
        raise RuntimeError("No completed epoch")
    model.load_state_dict(best_state)
    history=pd.DataFrame(rows)
    return history,{"best_epoch":best_epoch,"epochs_executed":len(rows),"optimizer_steps":len(rows)*settings["steps_per_epoch"],
        "train_seconds":elapsed+time.perf_counter()-start,"early_stopped":validation is not None and stale>=settings["patience"],
        "best_validation_mse":best if np.isfinite(best) else None,"selection":"validation" if validation is not None else "fixed final epoch"}

