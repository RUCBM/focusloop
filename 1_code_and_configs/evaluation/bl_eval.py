"""Unified ScreenSpot-Pro evaluation for open GUI-grounding baselines (single call, greedy, batch 1).

Each sample: prep (resize + processor, CPU) -> timed region [inputs on GPU -> generate -> decode -> parse -> point]
-> hit test against the original-resolution bbox. Shard k of n processes rows[k::n]. Output: one JSON line per sample.
Adapters live in bl_adapters.py; each defines build(image, instruction) -> (inputs, ctx) and parse(text, ctx) -> (x, y)
in [0,1] of the ORIGINAL image, plus ok flag.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image

import bl_adapters as A

EVAL_ROOT = Path(os.environ.get("FOCUSLOOP_EVAL_ROOT", "/tmp/bl"))
SSPRO = EVAL_ROOT / "sspro"
OSG = EVAL_ROOT / "osg"  # made by osg_prep.py: rows.json (OSWorld-G original + refined, 2 x 564) + images/


def point_in_polygon(x, y, poly):
    """OSWorld-G evaluation/eval.py _is_point_in_polygon (ray casting), poly = [x1, y1, x2, y2, ...]."""
    n, inside, j = len(poly) // 2, False, len(poly) // 2 - 1
    for i in range(n):
        xi, yi, xj, yj = poly[2 * i], poly[2 * i + 1], poly[2 * j], poly[2 * j + 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def osg_hit(row, px, py):
    """OSWorld-G official rule: bbox [x, y, w, h] inclusive; polygon ray casting; refusal needs a negative point."""
    t, c = row["box_type"], row["box_coordinates"]
    if t == "bbox":
        return c[0] <= px <= c[0] + c[2] and c[1] <= py <= c[1] + c[3]
    if t == "polygon":
        return point_in_polygon(px, py, c)
    assert t == "refusal", t
    return px < 0 and py < 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, choices=sorted(A.REGISTRY))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only first N rows of this shard")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default="sspro", choices=["sspro", "osg"])
    ap.add_argument("--pre-resize", default="none", choices=["none", "area5.76m"],
                    help="area5.76m: rescale the screenshot to 5.76 MP (3200x1800 area, aspect kept) before the adapter")
    a = ap.parse_args()
    torch.manual_seed(0)

    ad = A.REGISTRY[a.adapter](a.ckpt)
    root = SSPRO if a.bench == "sspro" else OSG
    if a.bench == "sspro":
        rows = json.loads((SSPRO / "annotations" / "all.json").read_text(encoding="utf-8"))
    else:
        rows = json.loads((OSG / "rows.json").read_text(encoding="utf-8"))
    idxs = list(range(len(rows)))[a.shard::a.nshards]
    if a.limit:
        idxs = idxs[: a.limit]
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["index"] for l in out.read_text().splitlines() if l.strip()}

    def load(row):
        with Image.open(root / "images" / row["img_filename"]) as s:
            img = s.convert("RGB")
        if a.pre_resize == "area5.76m":
            img = A.resize_area(img)  # adapters return points normalized to the image they get -> same fractions
        return img

    for row in [rows[i] for i in idxs[: a.warmup]]:  # warmup, not recorded
        inputs, ctx = ad.build(load(row), row["instruction"])
        ad.run(inputs, ctx)

    f = out.open("a")
    t0 = time.time()
    for n, i in enumerate(idxs):
        if i in done:
            continue
        row = rows[i]
        img = load(row)
        tp = time.perf_counter()
        inputs, ctx = ad.build(img, row["instruction"])
        prep_s = time.perf_counter() - tp
        torch.cuda.synchronize(); ts = time.perf_counter()
        text, n_gen = ad.run(inputs, ctx)
        (x, y), ok = ad.parse(text, ctx)
        torch.cuda.synchronize(); model_s = time.perf_counter() - ts
        w0, h0 = row["img_size"]
        px, py = x * w0, y * h0
        if a.bench == "sspro":
            x1, y1, x2, y2 = row["bbox"]
            hit = x1 <= px <= x2 and y1 <= py <= y2
            extra = dict(group=row.get("group"), ui_type=row.get("ui_type"))
        else:
            # a parse-failure fallback of (-1, -1) must not count as a deliberate refusal
            hit = osg_hit(row, px, py) and (ok or row["box_type"] != "refusal")
            extra = dict(bench=row["bench"], id=row["id"], box_type=row["box_type"], categories=row["categories"])
        rec = dict(index=i, **extra, hit=int(hit), parsed=ok, point=[x, y],
                   response=text if isinstance(text, str) else None, n_gen_tokens=n_gen,
                   n_input_tokens=ctx.get("n_input_tokens"), prep_s=prep_s, model_s=model_s)
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        if n % 25 == 0:
            print(f"{a.adapter} shard {a.shard}: {n+1}/{len(idxs)} {time.time()-t0:.0f}s", flush=True)
    f.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
