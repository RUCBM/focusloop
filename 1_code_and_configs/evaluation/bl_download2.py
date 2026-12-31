"""Download extra models into /tmp/bl and add them to /tmp/bl/models.json.
Usage: python3 bl_download2.py repo [repo ...]   (prefix "ms:" = ModelScope, plain HTTP API, file-by-file)"""
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download  # noqa: E402

ROOT = Path("/tmp/bl")
MJ = ROOT / "models.json"


def retry(fn, what, tries=8):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            wait = min(600, 30 * 2 ** k)
            print(f"[retry {k+1}/{tries}] {what}: {type(e).__name__}: {str(e)[:200]} -> sleep {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed: {what}")


def ms_download(repo):
    api = f"https://www.modelscope.cn/api/v1/models/{repo}/repo"
    files = json.load(urllib.request.urlopen(f"{api}/files?Revision=master&Recursive=true", timeout=60))["Data"]["Files"]
    dst = ROOT / "ms" / repo.replace("/", "--")
    dst.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f["Type"] != "blob":
            continue
        p = dst / f["Path"]
        if p.exists() and p.stat().st_size == f["Size"]:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        url = f"{api}?Revision=master&FilePath={urllib.parse.quote(f['Path'])}"

        def get():
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as o:
                while True:
                    b = r.read(1 << 24)
                    if not b:
                        break
                    o.write(b)
            assert tmp.stat().st_size == f["Size"], (tmp.stat().st_size, f["Size"])
            tmp.rename(p)
        retry(get, f["Path"])
        print("  got", f["Path"], f["Size"], flush=True)
    return str(dst)


import urllib.parse  # noqa: E402

for repo in sys.argv[1:]:
    out = json.loads(MJ.read_text()) if MJ.exists() else {}
    if repo in out:
        continue
    if repo.startswith("ms:"):
        path = ms_download(repo[3:])
    else:
        path = retry(lambda: snapshot_download(repo_id=repo, cache_dir=str(ROOT / "hf"), max_workers=4), repo)
    out = json.loads(MJ.read_text()) if MJ.exists() else {}
    out[repo] = path
    MJ.write_text(json.dumps(out, indent=1))
    print("MODEL", repo, path, flush=True)
print("ALL_DONE", flush=True)
