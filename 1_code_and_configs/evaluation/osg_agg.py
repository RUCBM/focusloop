"""Aggregate OSWorld-G shard outputs: python osg_agg.py <res_osg_dir> > osg_summary.json
Per bench (osg / osg_refined): overall on all 564 (official; refusal counts), w/o refusal (510), and the 5 official
capability categories (multi-label)."""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

CATS = ["text_matching", "element_recognition", "layout_understanding", "fine_grained_manipulation", "refusal"]
recs = defaultdict(dict)
for f in sorted(Path(sys.argv[1]).glob("*_s[0-9].jsonl")):
    tag = f.stem.rsplit("_s", 1)[0]
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[tag][r["index"]] = r
pct = lambda xs: round(100 * sum(x["hit"] for x in xs) / len(xs), 2) if xs else None
out = {}
for tag, rs in sorted(recs.items()):
    rs = list(rs.values())
    s = dict(n=len(rs), unparsed=sum(not r["parsed"] for r in rs),
             model_s_mean=round(statistics.mean(r["model_s"] for r in rs), 4))
    for b in ("osg", "osg_refined"):
        br = [r for r in rs if r["bench"] == b]
        s[b] = dict(n=len(br), overall=pct(br), no_refusal=pct([r for r in br if r["box_type"] != "refusal"]),
                    **{c: pct([r for r in br if c in r["categories"]]) for c in CATS})
    out[tag] = s
print(json.dumps(out, indent=1))
