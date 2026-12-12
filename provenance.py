"""Save a portable, content-addressed source snapshot for a result version."""
import hashlib
import os
import tempfile
import zipfile
from pathlib import Path
from core.config import ROOT

def snapshot(version_root):
    paths=sorted(list(ROOT.glob("*.py"))+list((ROOT/"core").glob("*.py"))+
                 list((ROOT/"config").glob("*.json"))+list(ROOT.glob("requirements*.txt")))
    digest=hashlib.sha256()
    source={}
    for p in paths:
        name=p.relative_to(ROOT).as_posix()
        content=p.read_bytes()
        digest.update((name+"\n"+hashlib.sha256(content).hexdigest()+"\n").encode())
        source[name]=content
    directory=version_root/"provenance"
    directory.mkdir(parents=True,exist_ok=True)
    dest=directory/(digest.hexdigest()[:20]+".zip")
    if dest.is_file():
        return dest
    with tempfile.NamedTemporaryFile(dir=directory,suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
    try:
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            for name,content in source.items():
                z.writestr(name,content)
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest

