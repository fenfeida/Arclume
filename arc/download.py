"""Pinned, resumable downloads. No remote Python, model imports or credentials."""
from pathlib import Path
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
WIN = os.name == "nt"
LOCK = json.loads((ROOT/"models.lock.json").read_bytes())
MODELS = Path(os.environ.get("ARCLUME_MODELS", ROOT/"models")).expanduser().resolve()
ONE = Path(os.environ.get("ARCLUME_ONEAPI", ROOT/"windows/tools/oneapi")).resolve()
IGCL = "https://raw.githubusercontent.com/intel/drivers.gpu.control-library/52c15725b52e372ca53a9896976cf08f47a39053/include/igcl_api.h"
IGCL_HASH = "8a60349ac2c5cbbc24dcfd68529881c07bff4ccc28327a4ea4221e807af37c26"

def files(draft):
    if draft not in ("bl-mix", "bl-dblaze", "both"):
        raise ValueError("Unknown drafter")
    for folder in ("bl-q4", *(("bl-mix","bl-dblaze") if draft=="both" else (draft,))):
        info = LOCK[folder]
        url = "https://huggingface.co/{}/resolve/{}/".format(info["repo"],info["revision"])
        for name, entry in info['files'].items():
            dest = MODELS/folder/name
            if not dest.resolve().is_relative_to(MODELS):
                raise ValueError("Unexpected model path")
            yield dest, url+quote(name), entry["size"], entry["sha256"]

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def matches(path, size):
    return path.is_file() and path.stat().st_size == size

def inventory(draft):
    items = list(files(draft))
    installed = sum(n for path,_,n,_ in items if matches(path,n))
    return {"total":sum(n for _,_,n,_ in items),"installed":installed,
            "missing":[p.name for p,_,n,_ in items if not matches(p,n)]}

def fetch(path,url,size,expected,progress=print,opener=urllib.request.urlopen):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        if matches(path,size) and digest(path)==expected:
            return
        raise RuntimeError(f"文件校验失败，已保留原件。请先移走 {path.name} 再重试")
    part = path.with_name(path.name+".part")
    if part.is_symlink():
        raise RuntimeError("Unexpected download link")
    for attempt in range(5):
        n = part.stat().st_size if part.exists() else 0
        if n==size:
            break
        if n>size:
            raise ValueError(f"{part.name} is too large")
        headers = {"User-Agent":"Arclume-S842/1.0","Accept-Encoding":"identity"}
        if n:
            headers["Range"]=f"bytes={n}-"
        try:
            req=urllib.request.Request(url,headers=headers)
            with opener(req,timeout=75) as response:
                if response.status==206:
                    cr=response.headers.get("Content-Range","")
                    if not cr.startswith(f"bytes {n}-") or not cr.endswith(f"/{size}"):
                        raise ValueError("Unexpected Content-Range")
                elif response.status==200:
                    n=0
                else:
                    raise ValueError(str(response.status))
                last=0
                with part.open("ab" if n else "wb") as stream:
                    while block:=response.read(1024*1024):
                        if n+len(block)>size:
                            raise ValueError("Download larger than pinned file")
                        stream.write(block)
                        n+=len(block)
                        if time.monotonic()-last>=1:
                            progress(f"{path.name}  {100*n/size:.1f}%")
                            last=time.monotonic()
            if n==size:
                break
        except (OSError,http.client.HTTPException) as e:
            if attempt==4:
                raise RuntimeError(f"下载中断 {path.name}，重新运行可续传 · {e}") from e
            time.sleep(min(2**attempt,10))
    if not matches(part,size):
        raise RuntimeError(f"下载不完整 {part.name}")
    if digest(part)!=expected:
        part.replace(part.with_name(part.name+".bad-"+str(time.time_ns())))
        raise RuntimeError(f"SHA-256 mismatch · {path.name}")
    if path.exists():
        raise RuntimeError("Destination changed during transfer")
    part.replace(path)

def acquire(draft,verify=False,metadata=False,progress=print):
    items=[x for x in files(draft) if not metadata or x[0].suffix!='.safetensors']
    if not verify:
        MODELS.mkdir(exist_ok=True,parents=True)
        remaining=0
        for path,_,size,_ in items:
            if path.exists():
                continue
            part=path.with_name(path.name+".part")
            available=part.stat().st_size if part.is_file() and not part.is_symlink() else 0
            remaining+=size-min(available,size)
        if remaining>shutil.disk_usage(MODELS).free:
            raise RuntimeError(f"磁盘空间不足，缺失文件共 {remaining/2**30:.2f} GiB")
    for i,(path,url,n,h) in enumerate(items,1):
        progress(f"{i}/{len(items)}  {path.parent.name}/{path.name}")
        if verify:
            if not matches(path,n) or digest(path)!=h:
                raise RuntimeError("Missing or corrupt · "+path.name)
        else:
            fetch(path,url,n,h,progress)
    progress(f"校验完成 · {len(items)} 个文件")

def setup_windows():
    if not WIN:
        raise RuntimeError("Use bash linux/build.sh on Linux")
    tools=ROOT/"windows/tools"
    packages=json.loads((tools/"oneapi-lock.json").read_text("utf-8-sig"))
    cache=tools/"packages"
    ONE.mkdir(parents=True,exist_ok=True)
    fetch(ROOT/"windows/vendor/include/igcl_api.h",IGCL,508441,IGCL_HASH)
    for pkg in packages:
        name=pkg["Name"]
        dst=cache/name
        fetch(dst,"https://software.repos.intel.com/python/conda/win-64/"+name,pkg["Size"],pkg["Sha"])
        # Intel distributes .conda files containing a zstd-compressed tar.
        with zipfile.ZipFile(dst) as z:
            entry,=[m for m in z.namelist() if m.startswith("pkg-") and m.endswith(".tar.zst")]
            tmp=dst.with_suffix(".tar.zst")
            with z.open(entry) as src,tmp.open("wb") as out:
                shutil.copyfileobj(src,out)
            subprocess.run(["tar.exe","-xf",str(tmp),"-C",str(ONE)],check=True)
            tmp.unlink()
    if not (ONE/"Library/bin/icx.exe").exists():
        raise RuntimeError("Intel compiler missing")
    print("Intel toolkit ready")
