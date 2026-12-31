#!/usr/bin/env python3
# Build 3.00M-action Text-Enriched High-Res SQLite reusing existing packed_raw/*.zip.
from __future__ import annotations

import collections
import glob
import io
import json
import random
import re
import sqlite3
import struct
import time
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq

MAX_ACTIONS = 16
TARGET_TOTAL_ACTIONS = 3_000_000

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


def make_conv(pairs: list[tuple[str, list[float]]]) -> tuple[list[dict], int, int]:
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
    approx_len = sum(len(t["value"]) // 4 for t in conv) + 1024
    return conv, actions, approx_len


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
    out_sqlite = root / "sqlite_3m_text"
    out_sqlite.mkdir(parents=True, exist_ok=True)
    for z in ["GroundCUA_images.zip", "GroundGUIRL_images.zip", "MolmoPoint_images.zip"]:
        assert (raw_zip_root / z).is_file(), f"Missing {raw_zip_root / z}"

    rng = random.Random(42)

    print("[1/3] Scanning GroundCUA-train (prioritizing literal text/labels & spatial, cap=64/img) ...", flush=True)
    gc_files = sorted(glob.glob(str(root / "groundcua_train/train-*.parquet")))
    gc_tier0_rows, gc_extra_rows = [], []
    gc_acts = 0
    gc_cursor_dropped = 0
    for pf_path in gc_files:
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
                insts = d["instructions"][i] or []
                boxes = d["bboxes"][i] or []
                itypes = d["inst_type"][i] or []
                valid_pairs = []
                for inst, box, it in zip(insts, boxes, itypes):
                    if not inst or not box or len(box) != 4:
                        continue
                    s_inst = str(inst).strip()
                    if CURSOR_NOISE_RE.search(s_inst):
                        gc_cursor_dropped += 1
                        continue
                    nb = clamp_box(float(box[0]), float(box[1]), float(box[2]), float(box[3]), w, h)
                    if nb is not None:
                        p = gc_priority(str(it), s_inst)
                        valid_pairs.append((p, s_inst, nb))
                if not valid_pairs:
                    continue
                rng.shuffle(valid_pairs)
                valid_pairs.sort(key=lambda x: x[0])
                ordered = [(inst, nb) for _, inst, nb in valid_pairs[: 4 * MAX_ACTIONS]]
                for chunk_idx, start in enumerate(range(0, len(ordered), MAX_ACTIONS)):
                    chunk = ordered[start : start + MAX_ACTIONS]
                    conv, acts, alen = make_conv(chunk)
                    if acts > 0:
                        row = ("groundcua", member, json.dumps(conv, ensure_ascii=False), acts, alen)
                        if chunk_idx < 3:
                            gc_tier0_rows.append(row)
                        else:
                            gc_extra_rows.append(row)
                        gc_acts += acts
    print(
        f"  GroundCUA candidate: {len(gc_tier0_rows)+len(gc_extra_rows)} convs, {gc_acts} actions "
        f"(dropped {gc_cursor_dropped} cursor-noise) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    print("[2/3] Scanning GroundGUI_RL (4x upsampled) ...", flush=True)
    grl_files = sorted(glob.glob(str(root / "groundgui_rl/data/train-*.parquet")))
    grl_rows = []
    grl_acts = 0
    for pf_path in grl_files:
        pf = pq.ParquetFile(pf_path)
        for rg in range(pf.num_row_groups):
            d = pf.read_row_group(rg).to_pydict()
            for i in range(len(d["sample_id"])):
                raw = d["images"][i][0]["bytes"]
                try:
                    w, h = fast_img_size(raw)
                except Exception:
                    continue
                member = f"{d['sample_id'][i]}.png"
                coord = d["solution"][i]["arguments"]["coordinate"]
                nb = clamp_box(float(coord[0]), float(coord[1]), float(coord[2]), float(coord[3]), w, h)
                if nb is None:
                    continue
                msgs = d["messages"][i]
                user_txt = next((m["content"] for m in msgs if m["role"] == "user"), "")
                conv, acts, alen = make_conv([(user_txt, nb)])
                if acts > 0:
                    rec = ("groundgui_rl", member, json.dumps(conv, ensure_ascii=False), acts, alen)
                    for _ in range(4):
                        grl_rows.append(rec)
                        grl_acts += acts
    print(f"  GroundGUI_RL: {len(grl_rows)} convs, {grl_acts} actions [{time.time()-t0:.1f}s]", flush=True)

    print("[3/3] Scanning MolmoPoint-GUISyn (text-bar + unique-name enriched) ...", flush=True)
    mp_core_rows, mp_extra_rows = [], []
    mp_acts = 0
    mp_name_used = 0
    for split_name, core_convs, max_convs in [("desktop", 3, 5), ("web", 2, 3), ("mobile", 1, 2)]:
        split_files = sorted(glob.glob(str(root / f"molmopoint_guisyn/{split_name}/train-*.parquet")))
        for pf_path in split_files:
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
                    anns = d["annotation"][i] or []
                    name_counts = collections.Counter(
                        str(a.get("name") or "").strip() for a in anns if str(a.get("name") or "").strip()
                    )
                    pairs = []
                    for a in anns:
                        xc, yc = float(a.get("x_center", 0)), float(a.get("y_center", 0))
                        bw, bh = float(a.get("width", 0)), float(a.get("height", 0))
                        if bw <= 0 or bh <= 0:
                            continue
                        nb = clamp_box(xc - bw * 0.5, yc - bh * 0.5, xc + bw * 0.5, yc + bh * 0.5, w, h)
                        if nb is None:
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
                            mp_name_used += 1
                        elif intents:
                            inst = rng.choice(intents)
                        else:
                            inst = nm
                        if not inst.strip():
                            continue
                        if is_text_bar or is_small_icon:
                            prio = 0
                        elif bw <= 400 and bh <= 120:
                            prio = 1
                        else:
                            prio = 2
                        pairs.append((prio, inst, nb))
                    if not pairs:
                        continue
                    rng.shuffle(pairs)
                    pairs.sort(key=lambda x: x[0])
                    ordered = [(inst, nb) for _, inst, nb in pairs[: max_convs * MAX_ACTIONS]]
                    for chunk_idx, start in enumerate(range(0, len(ordered), MAX_ACTIONS)):
                        chunk = ordered[start : start + MAX_ACTIONS]
                        conv, acts, alen = make_conv(chunk)
                        if acts > 0:
                            row = ("molmopoint", member, json.dumps(conv, ensure_ascii=False), acts, alen)
                            if chunk_idx < core_convs:
                                mp_core_rows.append(row)
                            else:
                                mp_extra_rows.append(row)
                            mp_acts += acts
    print(
        f"  MolmoPoint candidate: {len(mp_core_rows)+len(mp_extra_rows)} convs, {mp_acts} actions "
        f"(literal name prompts={mp_name_used}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    base_rows = gc_tier0_rows + grl_rows + mp_core_rows
    base_acts = sum(r[3] for r in base_rows)
    pool_rows = gc_extra_rows + mp_extra_rows
    rng.shuffle(pool_rows)
    kept_extra = []
    cur_acts = base_acts
    for r in pool_rows:
        if cur_acts + r[3] > TARGET_TOTAL_ACTIONS + 8:
            continue
        kept_extra.append(r)
        cur_acts += r[3]
        if cur_acts >= TARGET_TOTAL_ACTIONS:
            break

    all_rows = base_rows + kept_extra
    all_rows.sort(key=lambda r: ({"groundcua": 0, "groundgui_rl": 1, "molmopoint": 2}[r[0]], r[1]))

    db_path = out_sqlite / "train.sqlite"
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
        "INSERT INTO samples (domain, member, conversation, actions, length) VALUES (?, ?, ?, ?, ?)",
        all_rows,
    )
    conn.commit()
    conn.close()

    domain_counts = collections.Counter(r[0] for r in all_rows)
    action_totals = collections.Counter()
    for r in all_rows:
        action_totals[r[0]] += r[3]

    meta = {
        "images": len(all_rows),
        "source_root": str(raw_zip_root),
        "domain_counts": dict(domain_counts),
        "action_totals": dict(action_totals),
        "total_box_actions": sum(action_totals.values()),
        "skipped": 0,
        "recipe": "3.00M_text_enriched_clean_highres",
        "mp_literal_name_prompts": mp_name_used,
        "gc_cursor_noise_dropped": gc_cursor_dropped,
    }
    (out_sqlite / "metadata.json").write_text(json.dumps(meta, indent=2))
    (out_sqlite / "COMPLETE").write_text(
        f"Built {len(all_rows)} convs, {meta['total_box_actions']} box actions in {time.time()-t0:.1f}s\n"
    )
    print("FINAL METADATA:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
