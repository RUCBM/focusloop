"""Download ScreenSpot-Pro (pinned, checksum-verified) + baseline model weights into /tmp/bl, with retry/backoff.
Writes /tmp/bl/models.json mapping repo -> local snapshot path."""
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download  # noqa: E402

ROOT = Path("/tmp/bl")
SSPRO = ROOT / "sspro"
REV = "210e78d3844251110bff86c95835ebd37a6930fa"
EXPECTED = "7980c4ed7f662b9bee19b3f16e47966bcbe83fbc9962a6001f3034e85a726153"
MODELS = [
    "Tongyi-MAI/MAI-UI-2B", "Tongyi-MAI/MAI-UI-8B",
    "inclusionAI/UI-Venus-1.5-2B", "inclusionAI/UI-Venus-1.5-8B",
    "Hcompany/Holo2-4B", "Hcompany/Holo2-8B",
    "mPLUG/GUI-Owl-1.5-2B-Instruct", "mPLUG/GUI-Owl-1.5-8B-Instruct",
    "microsoft/GUI-Actor-3B-Qwen2.5-VL", "microsoft/GUI-Actor-7B-Qwen2.5-VL",
    "smz8599/GUI-AIMA-3B",
    "ByteDance-Seed/UI-TARS-1.5-7B",
    "Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct",
]


def retry(fn, what, tries=8):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:  # rate limits etc.
            wait = min(600, 30 * 2 ** k)
            print(f"[retry {k+1}/{tries}] {what}: {type(e).__name__}: {str(e)[:200]} -> sleep {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"failed: {what}")


retry(lambda: snapshot_download(repo_id="likaixin/ScreenSpot-Pro", repo_type="dataset", revision=REV,
                                local_dir=str(SSPRO), allow_patterns=["annotations/*.json", "images/**"],
                                max_workers=4), "dataset")
merged = []
for p in sorted((SSPRO / "annotations").glob("*.json")):
    if p.name != "all.json":
        merged.extend(json.loads(p.read_text(encoding="utf-8-sig")))
blob = json.dumps(merged, indent=2, ensure_ascii=False).encode("utf-8")
assert len(merged) == 1581 and hashlib.sha256(blob).hexdigest() == EXPECTED
(SSPRO / "annotations" / "all.json").write_bytes(blob)
missing = [r["img_filename"] for r in merged if not (SSPRO / "images" / r["img_filename"]).is_file()]
print("DATA rows", len(merged), "missing", len(missing), flush=True)
assert not missing

out = {}
mj = ROOT / "models.json"
if mj.exists():
    out = json.loads(mj.read_text())
for m in MODELS:
    if m in out:
        continue
    out[m] = retry(lambda: snapshot_download(repo_id=m, cache_dir=str(ROOT / "hf"), max_workers=4), m)
    mj.write_text(json.dumps(out, indent=1))
    print("MODEL", m, out[m], flush=True)
print("ALL_DONE", flush=True)
