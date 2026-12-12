import hashlib
import json
import os
import platform
import sys
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import torch
from .config import ROOT

def write_json(path,obj):
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding="utf8")
    os.replace(tmp,path)

def save_state(path,obj):
    tmp=path.with_name(path.name+".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,path)

def digest(path):
    return hashlib.file_digest(path.open("rb"),"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(path.read_bytes()).hexdigest()

def code_version():
    files={str(p.relative_to(ROOT)).replace(os.sep,"/"):digest(p) for p in sorted((ROOT/"core").glob("*.py"))}
    return hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),files

def environment(device):
    return {"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,"pandas":pd.__version__,
            "scipy":scipy.__version__,"platform":platform.platform(),"processor":platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER",""),
            "device":str(device),"gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
            "cuda_build":torch.version.cuda,"threads":torch.get_num_threads()}

@contextmanager
def run_lock(folder):
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/".lock").open("a+b") as handle:
        handle.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=="nt":
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle,fcntl.LOCK_UN)

def valid_completion(folder):
    path=folder/"complete.json"
    if not path.exists():
        return False
    manifest=json.loads(path.read_text(encoding="utf8"))
    return all((folder/k).is_file() and digest(folder/k)==v for k,v in manifest["files"].items())

