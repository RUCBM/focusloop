"""Build /tmp/bl/osg/{rows.json,images/} from a checkout of xlang-ai/OSWorld-G (benchmark/ is treated as data only).
rows = OSWorld-G original (bench "osg") followed by OSWorld-G_refined (bench "osg_refined"), 564 each.
categories come from benchmark/classification_result.json (text_matching, element_recognition, layout_understanding,
fine_grained_manipulation, refusal; one sample can be in several). Usage: python3 -I osg_prep.py <repo_dir> <out_dir>"""
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

repo, out = Path(sys.argv[1]) / "benchmark", Path(sys.argv[2])
(out / "images").mkdir(parents=True, exist_ok=True)
cls = json.loads((repo / "classification_result.json").read_text(encoding="utf-8"))["classified"]
cat_of = {}
for c, items in cls.items():
    for it in items:
        cat_of.setdefault(it["id"], []).append(c)
rows, sizes = [], {}
for bench, fn in [("osg", "OSWorld-G.json"), ("osg_refined", "OSWorld-G_refined.json")]:
    data = json.loads((repo / fn).read_text(encoding="utf-8"))
    assert len(data) == 564, (fn, len(data))
    for d in data:
        img = d["image_path"]
        assert "/" not in img and "\\" not in img and not img.startswith(".")
        if img not in sizes:
            with Image.open(repo / "images" / img) as im:
                sizes[img] = list(im.size)
            shutil.copyfile(repo / "images" / img, out / "images" / img)
        assert sizes[img] == list(d["image_size"]), (img, sizes[img], d["image_size"])
        assert d["box_type"] in ("bbox", "polygon", "refusal")
        rows.append(dict(bench=bench, id=d["id"], instruction=d["instruction"], img_filename=img, img_size=d["image_size"],
                         box_type=d["box_type"], box_coordinates=[float(v) for v in d["box_coordinates"]],
                         categories=sorted(cat_of.get(d["id"], []))))
(out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
print(len(rows), "rows,", len(sizes), "images; uncategorized:", sum(not r["categories"] for r in rows),
      "; refusal:", sum(r["box_type"] == "refusal" for r in rows))
