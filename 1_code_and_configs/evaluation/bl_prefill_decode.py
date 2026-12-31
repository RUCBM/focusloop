"""Profile per-click latency split into prefill (vision + lm_prefill) and decode on ScreenSpot-Pro.

Matches bl_eval.py's exact build/run/parse timed region and sharding.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

import bl_adapters as A

SSPRO = Path("/tmp/bl/sspro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, choices=sorted(A.REGISTRY))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--stride", type=int, default=4, help="take rows[::stride] before sharding (1 = full 1581)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(0)

    ad = A.REGISTRY[a.adapter](a.ckpt)
    inner = ad.model.model  # Qwen2_5_VLModel / Qwen3VLModel
    T = {"vision": 0.0, "tv0": 0.0, "t_prefill_end": None, "calls": 0}

    def vis_pre(mod, args):
        torch.cuda.synchronize()
        T["tv0"] = time.perf_counter()

    def vis_post(mod, args, out):
        torch.cuda.synchronize()
        T["vision"] += time.perf_counter() - T["tv0"]

    inner.visual.register_forward_pre_hook(vis_pre)
    inner.visual.register_forward_hook(vis_post)

    target_mod = ad.model if isinstance(ad, A.GenBase) else inner

    def fwd_post(mod, args, out):
        idx = T["calls"]
        T["calls"] = idx + 1
        if idx == 0:
            torch.cuda.synchronize()
            T["t_prefill_end"] = time.perf_counter()

    target_mod.register_forward_hook(fwd_post)

    rows = json.loads((SSPRO / "annotations" / "all.json").read_text(encoding="utf-8"))
    pool = list(range(0, len(rows), a.stride))
    idxs = pool[a.shard::a.nshards]
    if a.limit:
        idxs = idxs[: a.limit]

    def load(row):
        with Image.open(SSPRO / "images" / row["img_filename"]) as s:
            return s.convert("RGB")

    for row in [rows[i] for i in idxs[: a.warmup]]:
        inputs, ctx = ad.build(load(row), row["instruction"])
        T["vision"] = 0.0; T["t_prefill_end"] = None; T["calls"] = 0
        ad.run(inputs, ctx)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        t0 = time.time()
        for n, i in enumerate(idxs):
            row = rows[i]
            img = load(row)
            inputs, ctx = ad.build(img, row["instruction"])
            T["vision"] = 0.0; T["t_prefill_end"] = None; T["calls"] = 0
            torch.cuda.synchronize()
            ts = time.perf_counter()
            text, n_gen = ad.run(inputs, ctx)
            (x, y), ok = ad.parse(text, ctx)
            torch.cuda.synchronize()
            te = time.perf_counter()
            assert T["t_prefill_end"] is not None, "prefill hook did not fire"
            model_s = te - ts
            prefill_s = T["t_prefill_end"] - ts
            vision_s = T["vision"]
            lm_prefill_s = prefill_s - vision_s
            decode_s = te - T["t_prefill_end"]
            rec = dict(
                index=i,
                group=row.get("group"),
                ui_type=row.get("ui_type"),
                n_input_tokens=ctx.get("n_input_tokens"),
                n_gen_tokens=n_gen,
                calls=T["calls"],
                model_s=model_s,
                prefill_s=prefill_s,
                vision_s=vision_s,
                lm_prefill_s=lm_prefill_s,
                decode_s=decode_s,
            )
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"{a.adapter} s{a.shard}: {n+1}/{len(idxs)} tot={model_s:.3f} pre={prefill_s:.3f} dec={decode_s:.3f} ({time.time()-t0:.0f}s)", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
