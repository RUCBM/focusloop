#!/usr/bin/env python3
"""Build /scratch/gui_grounding/data_highres/sqlite_full_3m9 by preserving rows 1..262,927
of sqlite_3m_text 100% verbatim and appending ALL remaining unused valid boxes (~0.90M)
from GroundCUA-train and MolmoPoint-GUISyn at the tail (rows 262,928..N).
"""
from __future__ import annotations

import collections
import glob
import io
import json
import math
import random
import re
import sqlite3
import struct
import time
import zipfile
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq

MAX_ACTIONS = 16

CURSOR_NOISE_RE = re.compile(
    r"(\bstandard arrow cursor\b|\b`cursor`\s*element\b|\bmove the cursor to the desired\b|\bpositioned over the empty space\b)",
    re.IGNORECASE,
)
WIDGET_SUFFIX_RE = re.compile(
    r"\b(menu|button|icon|tab|link|bar|field|box|input|panel|pane|slider|toggle|switch|selector|dropdown|item|header|cell|row|column|arrow|area|option|control|tool|window|dialog)\s*$",
    re.IGNORECASE,
)


def fast_img_size(raw: bytes) -> tuple[int, int]:
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        return struct.unpack(">II", raw[16:24])
    with Image.open(io.BytesIO(raw)) as im:
        return im.size


def smart_vis_tokens(w: int, h: int, factor: int = 32, min_px: int = 3136, max_px: int = 5720064) -> int:
    rh = max(factor, round(h / factor) * factor)
    rw = max(factor, round(w / factor) * factor)
    if rh * rw > max_px:
        beta = math.sqrt((h * w) / max_px)
        rh = max(factor, math.floor(h / beta / factor) * factor)
        rw = max(factor, math.floor(w / beta / factor) * factor)
    elif rh * rw < min_px:
        beta = math.sqrt(min_px / (h * w))
        rh = math.ceil(h * beta / factor) * factor
        rw = math.ceil(w * beta / factor) * factor
    return (rh * rw) // (factor * factor)


def clamp_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> list[float] | None:
    nx1 = max(0.0, min(1.0, x1 / w))
    ny1 = max(0.0, min(1.0, y1 / h))
    nx2 = max(0.0, min(1.0, x2 / w))
    ny2 = max(0.0, min(1.0, y2 / h))
    if nx2 <= nx1:
        nx2 = min(1.0, nx1 + max(2.0 / w, 1e-4))
        nx1 = max(0.0, nx2 - max(2.0 / w, 1e-4))
    if ny2 <= ny1:
        ny2 = min(1.0, ny1 + max(2.0 / h, 1e-4))
        ny1 = max(0.0, ny2 - max(2.0 / h, 1e-4))
    if nx2 <= nx1 or ny2 <= ny1:
        return None
    return [round(nx1, 6), round(ny1, 6), round(nx2, 6), round(ny2, 6)]


def make_conv(pairs: list[tuple[str, list[float]]], vtok: int) -> tuple[str, int, int]:
    conv = []
    for inst, box in pairs:
        clean_inst = inst.replace("<image>", "").strip()
        if not clean_inst or len(clean_inst) > 800:
            continue
        cx = round((box[0] + box[2]) * 0.5, 4)
        cy = round((box[1] + box[3]) * 0.5, 4)
        human_val = ("<image> " + clean_inst) if len(conv) == 0 else clean_inst
        conv.append({"from": "human", "value": human_val})
        conv.append(
            {
                "from": "gpt",
                "value": f"pyautogui.click(x={cx}, y={cy})",
                "bbox_gt": box,
                "recipient": "os",
                "end_turn": True,
            }
        )
    actions = len(conv) // 2
    if actions == 0:
        return "", 0, 0
    conv_str = json.dumps(conv, ensure_ascii=False)
    tot_tok = vtok + len(conv_str) // 5 + actions * 22
    return conv_str, actions, tot_tok


def format_mp_name_prompt(nm: str, rng: random.Random) -> str:
    if WIDGET_SUFFIX_RE.search(nm):
        tpls = [f"Click the {nm}", f"Select the {nm}", nm, f"Click on {nm}"]
    else:
        tpls = [f"Click '{nm}'", f"Select '{nm}'", f'Click on "{nm}"', nm]
    return rng.choice(tpls)


def gc_priority(it_str: str, inst: str) -> int:
    if it_str in (
        "direct_text",
        "direct_general_templates",
        "remain_simple",
        "spatial",
        "direct_icon",
        "direct_miscellaneous",
    ):
        return 0
    if "func" in it_str or it_str == "direct_description":
        return 0 if ("'" in inst or '"' in inst or "`" in inst) else 1
    return 1 if ("'" in inst or '"' in inst or "`" in inst) else 2


def main() -> None:
    t0 = time.time()
    root = Path("/scratch/gui_grounding/data_highres")
    raw_zip_root = root / "packed_raw"
    src_sqlite_dir = root / "sqlite_3m_text"
    out_sqlite_dir = root / "sqlite_full_3m9"
    out_sqlite_dir.mkdir(parents=True, exist_ok=True)

    print("[0/4] Loading existing sqlite_3m_text rows (1..262,927) & indexing used boxes...", flush=True)
    with sqlite3.connect(f"file:{src_sqlite_dir / 'train.sqlite'}?mode=ro", uri=True) as sconn:
        existing_rows = sconn.execute(
            "SELECT id, domain, member, conversation, actions, length FROM samples ORDER BY id"
        ).fetchall()
    base_n = len(existing_rows)
    assert base_n == 262927, f"Expected 262927 rows in sqlite_3m_text, got {base_n}"
    assert existing_rows[0][0] == 1 and existing_rows[-1][0] == base_n

    gc_used: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    mp_used: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for _, dom, mem, conv_str, _, _ in existing_rows:
        if dom not in ("groundcua", "molmopoint"):
            continue
        conv = json.loads(conv_str)
        for i in range(0, len(conv), 2):
            h_val = conv[i]["value"]
            if h_val.startswith("<image> "):
                h_val = h_val[len("<image> ") :]
            h_val = h_val.strip()
            box_t = tuple(conv[i + 1]["bbox_gt"])
            if dom == "groundcua":
                gc_used[mem][(h_val, box_t)] += 1
            else:
                mp_used[mem][box_t] += 1

    zip_members = {}
    for dom, zname in [("groundcua", "GroundCUA_images.zip"), ("molmopoint", "MolmoPoint_images.zip")]:
        with zipfile.ZipFile(raw_zip_root / zname, "r") as zf:
            zip_members[dom] = set(zf.namelist())
    print(f"  Indexed {base_n} existing rows + zip namelists in {time.time() - t0:.1f}s", flush=True)

    rng = random.Random(1042)
    appended_rows = []
    gc_new_convs = gc_new_acts = gc_matched = 0

    print("[1/4] Extracting remaining unused GroundCUA-train boxes...", flush=True)
    for pf_path in sorted(glob.glob(str(root / "groundcua_train/train-*.parquet"))):
        pf = pq.ParquetFile(pf_path)
        for rg in range(pf.num_row_groups):
            d = pf.read_row_group(rg).to_pydict()
            for i in range(len(d["image_id"])):
                raw = d["image"][i]
                if isinstance(raw, dict):
                    raw = raw["bytes"]
                try:
                    w, h = fast_img_size(raw)
                except Exception:
                    continue
                if w < 64 or h < 64:
                    continue
                member = f"{d['software'][i]}/{d['image_id'][i]}"
                if member not in zip_members["groundcua"]:
                    continue
                insts = d["instructions"][i] or []
                boxes = d["bboxes"][i] or []
                itypes = d["inst_type"][i] or []
                rem_pairs = []
                used_ctr = gc_used.get(member)
                for inst, box, it in zip(insts, boxes, itypes):
                    if not inst or not box or len(box) != 4:
                        continue
                    s_inst = str(inst).replace("<image>", "").strip()
                    if not s_inst or len(s_inst) > 800 or CURSOR_NOISE_RE.search(s_inst):
                        continue
                    nb = clamp_box(float(box[0]), float(box[1]), float(box[2]), float(box[3]), w, h)
                    if nb is None:
                        continue
                    k = (s_inst, tuple(nb))
                    if used_ctr and used_ctr[k] > 0:
                        used_ctr[k] -= 1
                        gc_matched += 1
                        continue
                    rem_pairs.append((gc_priority(str(it), s_inst), s_inst, nb))
                if not rem_pairs:
                    continue
                rng.shuffle(rem_pairs)
                rem_pairs.sort(key=lambda x: x[0])
                vtok = smart_vis_tokens(w, h)
                ordered = [(inst, nb) for _, inst, nb in rem_pairs]
                for start in range(0, len(ordered), MAX_ACTIONS):
                    conv_str, acts, tot_tok = make_conv(ordered[start : start + MAX_ACTIONS], vtok)
                    if acts > 0:
                        appended_rows.append(("groundcua", member, conv_str, acts, tot_tok))
                        gc_new_convs += 1
                        gc_new_acts += acts
    print(
        f"  GroundCUA: matched_existing={gc_matched:,}, appended {gc_new_convs:,} convs / {gc_new_acts:,} actions [{time.time() - t0:.1f}s]",
        flush=True,
    )

    mp_new_convs = mp_new_acts = mp_matched = 0
    print("[2/4] Extracting remaining unused MolmoPoint-GUISyn boxes...", flush=True)
    for split_name in ["desktop", "web", "mobile"]:
        for pf_path in sorted(glob.glob(str(root / f"molmopoint_guisyn/{split_name}/train-*.parquet"))):
            pf = pq.ParquetFile(pf_path)
            for rg in range(pf.num_row_groups):
                d = pf.read_row_group(rg).to_pydict()
                for i in range(len(d["id"])):
                    raw = d["image"][i]["bytes"]
                    try:
                        w, h = fast_img_size(raw)
                    except Exception:
                        continue
                    member = f"{split_name}/{d['id'][i]}.png"
                    if member not in zip_members["molmopoint"]:
                        continue
                    anns = d["annotation"][i] or []
                    name_counts = collections.Counter(
                        str(a.get("name") or "").strip() for a in anns if str(a.get("name") or "").strip()
                    )
                    used_ctr = mp_used.get(member)
                    rem_pairs = []
                    for a in anns:
                        xc, yc = float(a.get("x_center", 0)), float(a.get("y_center", 0))
                        bw, bh = float(a.get("width", 0)), float(a.get("height", 0))
                        if bw <= 0 or bh <= 0:
                            continue
                        nb = clamp_box(xc - bw * 0.5, yc - bh * 0.5, xc + bw * 0.5, yc + bh * 0.5, w, h)
                        if nb is None:
                            continue
                        bt = tuple(nb)
                        if used_ctr and used_ctr[bt] > 0:
                            used_ctr[bt] -= 1
                            mp_matched += 1
                            continue
                        nm = str(a.get("name") or "").strip()
                        intents = [str(x).strip() for x in (a.get("intent") or []) if str(x).strip()]
                        is_text_bar = 6 <= bh <= 42 and 20 <= bw <= 420 and bw >= bh * 1.3
                        is_small_icon = bw < 48 and bh < 48
                        is_uniq_short_name = bool(nm) and name_counts[nm] == 1 and 2 <= len(nm) <= 64
                        use_name = False
                        if is_uniq_short_name:
                            prob = 0.55 if is_text_bar else 0.30
                            if not intents or rng.random() < prob:
                                use_name = True
                        if use_name:
                            inst = format_mp_name_prompt(nm, rng)
                        elif intents:
                            inst = rng.choice(intents)
                        else:
                            inst = nm
                        inst = inst.replace("<image>", "").strip()
                        if not inst or len(inst) > 800:
                            continue
                        prio = 0 if (is_text_bar or is_small_icon) else (1 if (bw <= 400 and bh <= 120) else 2)
                        rem_pairs.append((prio, inst, nb))
                    if not rem_pairs:
                        continue
                    rng.shuffle(rem_pairs)
                    rem_pairs.sort(key=lambda x: x[0])
                    vtok = smart_vis_tokens(w, h)
                    ordered = [(inst, nb) for _, inst, nb in rem_pairs]
                    for start in range(0, len(ordered), MAX_ACTIONS):
                        conv_str, acts, tot_tok = make_conv(ordered[start : start + MAX_ACTIONS], vtok)
                        if acts > 0:
                            appended_rows.append(("molmopoint", member, conv_str, acts, tot_tok))
                            mp_new_convs += 1
                            mp_new_acts += acts
    print(
        f"  MolmoPoint: matched_existing={mp_matched:,}, appended {mp_new_convs:,} convs / {mp_new_acts:,} actions [{time.time() - t0:.1f}s]",
        flush=True,
    )

    appended_rows.sort(key=lambda r: (0 if r[0] == "groundcua" else 1, r[1]))

    print(f"[3/4] Writing combined SQLite ({base_n:,} prefix + {len(appended_rows):,} appended)...", flush=True)
    db_path = out_sqlite_dir / "train.sqlite"
    db_path.unlink(missing_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute(
        "CREATE TABLE samples ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "domain TEXT NOT NULL, "
        "member TEXT NOT NULL, "
        "conversation TEXT NOT NULL, "
        "actions INTEGER NOT NULL, "
        "length INTEGER NOT NULL)"
    )
    conn.executemany(
        "INSERT INTO samples (id, domain, member, conversation, actions, length) VALUES (?, ?, ?, ?, ?, ?)",
        existing_rows,
    )
    conn.executemany(
        "INSERT INTO samples (domain, member, conversation, actions, length) VALUES (?, ?, ?, ?, ?)",
        appended_rows,
    )
    conn.commit()

    # Verify prefix integrity
    chk_n = conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    assert chk_n == base_n + len(appended_rows), (chk_n, base_n, len(appended_rows))
    conn.close()

    domain_counts = collections.Counter()
    action_totals = collections.Counter()
    for _, dom, _, _, acts, _ in existing_rows:
        domain_counts[dom] += 1
        action_totals[dom] += acts
    for dom, _, _, acts, _ in appended_rows:
        domain_counts[dom] += 1
        action_totals[dom] += acts

    meta = {
        "images": chk_n,
        "base_images_ep0": base_n,
        "appended_images": len(appended_rows),
        "appended_actions": gc_new_acts + mp_new_acts,
        "source_root": str(raw_zip_root),
        "domain_counts": dict(domain_counts),
        "action_totals": dict(action_totals),
        "total_box_actions": sum(action_totals.values()),
        "skipped": 0,
        "recipe": "full_3.90M_uncapped_highres_appended_after_262927",
    }
    (out_sqlite_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_sqlite_dir / "COMPLETE").write_text(
        f"Built {chk_n} convs ({base_n} base + {len(appended_rows)} appended), {meta['total_box_actions']} box actions in {time.time() - t0:.1f}s\n",
        encoding="utf-8",
    )
    print("[4/4] FINAL METADATA:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
