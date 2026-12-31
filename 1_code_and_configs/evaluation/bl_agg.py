"""Aggregate bl_eval shard outputs: python bl_agg.py <res_dir> > summary.json"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

recs = defaultdict(dict)
for f in sorted(Path(sys.argv[1]).glob("*_s[0-9].jsonl")):
    tag = f.stem.rsplit("_s", 1)[0]
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[tag][r["index"]] = r
out = {}
for tag, rs in sorted(recs.items()):
    rs = list(rs.values())
    pct = lambda xs: round(100 * sum(x["hit"] for x in xs) / len(xs), 2) if xs else None
    s = dict(n=len(rs), overall=pct(rs), correct=sum(r["hit"] for r in rs), unparsed=sum(not r["parsed"] for r in rs),
             text=pct([r for r in rs if r["ui_type"] == "text"]), icon=pct([r for r in rs if r["ui_type"] == "icon"]))
    for g in sorted({r["group"] for r in rs}):
        s[g] = pct([r for r in rs if r["group"] == g])
    s["model_s_mean"] = round(statistics.mean(r["model_s"] for r in rs), 4)
    s["model_s_median"] = round(statistics.median(r["model_s"] for r in rs), 4)
    s["clicks_per_s"] = round(1 / s["model_s_mean"], 3)
    s["gen_tokens_mean"] = round(statistics.mean(r["n_gen_tokens"] for r in rs), 1)
    s["input_tokens_mean"] = round(statistics.mean(r["n_input_tokens"] for r in rs), 0)
    out[tag] = s
print(json.dumps(out, indent=1))
