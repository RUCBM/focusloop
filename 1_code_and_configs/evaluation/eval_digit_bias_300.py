#!/usr/bin/env python3
"""Controlled 300-scene horizontal target translation experiment for Ones-Digit Preference.

Slides a 1000x800 native-resolution crop window across 140 consecutive 1-pixel horizontal
steps (x* in [181, 320], exact 14 full cycles of 0..9 = 42,000 inputs per model across
300 ScreenSpot-Pro scenes), keeping y* strictly constant.

Matches eval_translation_loss_spike_v3.py and figures/analysis_digit_bias.py 1-to-1
with exact B=1 greedy decoding and step-0 no-cache equivalence verification.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


CROP_W = 1000
CROP_H = 800
TARGET_Y_IN_CROP = 437


def load_sspro_rows(sspro_root: Path) -> list[dict]:
    all_p = sspro_root / "annotations" / "all.json"
    if all_p.exists():
        return json.loads(all_p.read_text(encoding="utf-8"))
    rows = []
    for fn in sorted((sspro_root / "annotations").glob("*.json")):
        if fn.name != "all.json":
            rows.extend(json.loads(fn.read_text(encoding="utf-8")))
    return rows


def select_clean_samples_300(
    rows: list[dict],
    hit_indices: list[int],
    x_min: int,
    x_max: int,
    n_samples: int = 300,
) -> list[dict]:
    hit_set = set(hit_indices)
    text_cands, icon_cands = [], []
    for idx, r in enumerate(rows):
        if idx not in hit_set:
            continue
        w0, h0 = r["img_size"]
        x1, y1, x2, y2 = r["bbox"]
        bw, bh = x2 - x1, y2 - y1
        xc = int(round((x1 + x2) / 2.0))
        yc = int(round((y1 + y2) / 2.0))
        if w0 < 1920 or h0 < 1080:
            continue
        if xc - x_max < 8 or (xc - x_min + CROP_W) > (w0 - 8):
            continue
        if not (8 <= bw <= 240 and 8 <= bh <= 160):
            continue
        y_top = max(0, min(h0 - CROP_H, yc - TARGET_Y_IN_CROP))
        y_in_crop = yc - y_top
        if not (80 <= y_in_crop <= CROP_H - 80):
            continue
        if y_in_crop % 10 in (0, 9):
            if y_top + 3 <= h0 - CROP_H:
                y_top += 3
                y_in_crop = yc - y_top
            elif y_top - 3 >= 0:
                y_top -= 3
                y_in_crop = yc - y_top
        item = dict(
            index=idx,
            img_filename=r["img_filename"],
            instruction=r["instruction"],
            group=r.get("group", ""),
            ui_type=r.get("ui_type", ""),
            orig_size=[w0, h0],
            orig_bbox=[x1, y1, x2, y2],
            xc=xc,
            yc=yc,
            y_top=int(y_top),
            y_in_crop=int(y_in_crop),
            y_norm_1000=int(round(1000.0 * y_in_crop / CROP_H)),
        )
        if r.get("ui_type") == "text":
            text_cands.append(item)
        else:
            icon_cands.append(item)

    def pick_even(lst: list[dict], k: int) -> list[dict]:
        if len(lst) <= k:
            return lst
        idxs = [int(round(i * (len(lst) - 1) / max(1, k - 1))) for i in range(k)]
        assert len(set(idxs)) == k, f"Duplicate indices in pick_even: {len(lst)} -> {k}"
        return [lst[i] for i in idxs]

    n_icon = min(len(icon_cands), n_samples // 2)
    n_text = n_samples - n_icon
    picked = pick_even(text_cands, n_text) + pick_even(icon_cands, n_icon)
    picked.sort(key=lambda d: d["index"])
    assert len(picked) == n_samples, f"Expected {n_samples} samples, got {len(picked)}"
    assert len({d["index"] for d in picked}) == n_samples
    return picked


def make_crop(full_img: Image.Image, sample: dict, x_star: int) -> Image.Image:
    x_left = sample["xc"] - x_star
    y_top = sample["y_top"]
    return full_img.crop((x_left, y_top, x_left + CROP_W, y_top + CROP_H))


def get_coord_prefix(adapter_name: str) -> str:
    if adapter_name == "venus15":
        return "["
    if adapter_name == "holo2":
        return '{"x":'
    if adapter_name in ("qwen3vl", "owl15", "kvground"):
        return '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": ['
    raise ValueError(f"Unsupported coordinate adapter: {adapter_name}")


@torch.inference_mode()
def eval_coord_greedy_100_399(
    ad,
    crop: Image.Image,
    instruction: str,
    pref_str: str,
    digit_ids: list[int],
    dig_t: torch.Tensor,
    verify_once: bool = False,
) -> int:
    """Exact B=1 greedy decoding over x in [100, 399] (d1 in {1,2,3}, d2 in {0..9}, d3 in {0..9})."""
    img = ad.resize(crop)
    ctx = dict(orig_w=crop.width, orig_h=crop.height, w=img.width, h=img.height)
    msgs = ad.messages(instruction, ctx)
    text = ad.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **ad.chat_kwargs)
    text = text + ctx.get("assistant_prefix", "") + pref_str
    raw_inputs = ad.processor(text=[text], images=[img], padding=True, return_tensors="pt")
    inputs = {k: v.to("cuda") for k, v in raw_inputs.items()}
    full_pref_ids = inputs["input_ids"]
    L = full_pref_ids.shape[1]
    attn_mask = inputs["attention_mask"]

    mm_kwargs = dict(
        pixel_values=inputs["pixel_values"],
        image_grid_thw=inputs["image_grid_thw"],
    )
    if "mm_token_type_ids" in inputs:
        mm_kwargs["mm_token_type_ids"] = inputs["mm_token_type_ids"]

    inner = getattr(ad.model, "model", None)
    if inner is not None and hasattr(inner, "rope_deltas"):
        inner.rope_deltas = None

    out0 = ad.model(
        input_ids=full_pref_ids,
        attention_mask=attn_mask,
        use_cache=True,
        return_dict=True,
        **mm_kwargs,
    )
    lp0 = out0.logits[0, -1].float().log_softmax(dim=-1)
    d1_lp = torch.stack([lp0[digit_ids[1]], lp0[digit_ids[2]], lp0[digit_ids[3]]])
    g1_idx = int(d1_lp.argmax().item())  # 0 -> '1', 1 -> '2', 2 -> '3'
    d1_val = g1_idx + 1
    t1_id = digit_ids[d1_val]

    rope_deltas = getattr(inner, "rope_deltas", None) if inner is not None else None

    def make_pos(cpos: torch.Tensor):
        if rope_deltas is None:
            return None
        delta = rope_deltas.to(cpos.device)  # [1, 1]
        pos_1d = cpos.unsqueeze(0) + delta   # [1, 1]
        return pos_1d.unsqueeze(0).expand(3, 1, 1).contiguous()

    # Step 1: d2 | d1
    cpos1 = torch.tensor([L], dtype=torch.long, device=full_pref_ids.device)
    kw1 = dict(
        input_ids=torch.tensor([[t1_id]], dtype=torch.long, device=full_pref_ids.device),
        attention_mask=torch.ones((1, L + 1), dtype=attn_mask.dtype, device=full_pref_ids.device),
        past_key_values=out0.past_key_values,
        cache_position=cpos1,
        use_cache=True,
        return_dict=True,
    )
    p1 = make_pos(cpos1)
    if p1 is not None:
        kw1["position_ids"] = p1
    out1 = ad.model(**kw1)
    lp1 = out1.logits[0, -1].float().log_softmax(dim=-1)
    g2_val = int(lp1[dig_t].argmax().item())
    t2_id = digit_ids[g2_val]

    # Step 2: d3 | d1, d2
    cpos2 = torch.tensor([L + 1], dtype=torch.long, device=full_pref_ids.device)
    kw2 = dict(
        input_ids=torch.tensor([[t2_id]], dtype=torch.long, device=full_pref_ids.device),
        attention_mask=torch.ones((1, L + 2), dtype=attn_mask.dtype, device=full_pref_ids.device),
        past_key_values=out1.past_key_values,
        cache_position=cpos2,
        use_cache=False,
        return_dict=True,
    )
    p2 = make_pos(cpos2)
    if p2 is not None:
        kw2["position_ids"] = p2
    out2 = ad.model(**kw2)
    lp2 = out2.logits[0, -1].float().log_softmax(dim=-1)
    g3_val = int(lp2[dig_t].argmax().item())
    t3_id = digit_ids[g3_val]

    if verify_once:
        seq_test = torch.cat(
            [full_pref_ids, torch.tensor([[t1_id, t2_id, t3_id]], dtype=full_pref_ids.dtype, device=full_pref_ids.device)],
            dim=1,
        )
        mm_test = dict(mm_kwargs)
        if "mm_token_type_ids" in mm_test:
            mm_test["mm_token_type_ids"] = torch.cat(
                [mm_test["mm_token_type_ids"], torch.zeros((1, 3), dtype=mm_test["mm_token_type_ids"].dtype, device=full_pref_ids.device)],
                dim=1,
            )
        if inner is not None and hasattr(inner, "rope_deltas"):
            inner.rope_deltas = None
        out_ref = ad.model(
            input_ids=seq_test,
            attention_mask=torch.ones_like(seq_test),
            use_cache=False,
            return_dict=True,
            **mm_test,
        )
        ref_lps = out_ref.logits[0, L - 1 : L + 2].float().log_softmax(dim=-1)
        ref_g1 = int(torch.stack([ref_lps[0, digit_ids[1]], ref_lps[0, digit_ids[2]], ref_lps[0, digit_ids[3]]]).argmax().item()) + 1
        ref_g2 = int(ref_lps[1, dig_t].argmax().item())
        ref_g3 = int(ref_lps[2, dig_t].argmax().item())
        err = abs(
            math.exp(float(ref_lps[0, t1_id] + ref_lps[1, t2_id] + ref_lps[2, t3_id]))
            - math.exp(float(lp0[t1_id] + lp1[t2_id] + lp2[t3_id]))
        )
        print(
            f"[VERIFY B=1 KV vs NoCache] kv=({d1_val},{g2_val},{g3_val}) ref=({ref_g1},{ref_g2},{ref_g3}) prob_err={err:.6f}",
            flush=True,
        )
        assert err < 0.10, f"KV vs NoCache prob error too large: {err}"

    if inner is not None and hasattr(inner, "rope_deltas"):
        inner.rope_deltas = None

    return d1_val * 100 + g2_val * 10 + g3_val


@torch.inference_mode()
def eval_focusloop_click(ad, crop: Image.Image, instruction: str, protocol: str) -> tuple[float, float]:
    import eval_decode_tricks as E

    b, _ = E.prepare_image_input(ad.processor, crop, instruction, protocol, ad.lt)
    b = {
        k: v.to(device="cuda", dtype=ad.model.dtype) if k == "pixel_values" else v.to("cuda")
        for k, v in b.items()
    }
    m = ad.model
    m._actor_visual_features.clear()
    m._actor_pre_merger_features.clear()
    ids = b["input_ids"]
    pos = (ids == m.config.action_token_id)[0].nonzero(as_tuple=False).flatten()
    out = m.model(
        input_ids=ids,
        attention_mask=b["attention_mask"],
        pixel_values=b["pixel_values"],
        image_grid_thw=b["image_grid_thw"],
        mm_token_type_ids=b["mm_token_type_ids"],
        use_cache=False,
        return_dict=True,
    )
    patches = m._actor_visual_features.pop()
    pre = m._actor_pre_merger_features.pop()
    query = out.last_hidden_state[0, pos]
    _, gh, gw = b["image_grid_thw"][0].tolist()
    merge = m.config.vision_config.spatial_merge_size
    mh, mw = gh // merge, gw // merge
    inv = m.model.visual.rotary_pos_emb.inv_freq

    cr = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    cc = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    rr, cc2 = torch.meshgrid(cr, cc, indexing="ij")
    c_rot = (torch.stack((rr.flatten(), cc2.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
    c_rot = torch.cat((c_rot, c_rot), -1)
    coarse, q1, p1 = m.multi_patch_pointer_head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin())
    coarse_f = coarse.float()

    sel = E.select_parents_focus_top1(coarse, mh, mw, max_parents=64)
    fr = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
    fr = fr.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    fc = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
    fc = fc.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    pre_g = pre.view(mh * mw, merge * merge, -1)
    coords = torch.stack((fr[sel].flatten(), fc[sel].flatten()), -1)
    f_rot = (coords.unsqueeze(-1) * inv).flatten(1)
    f_rot = torch.cat((f_rot, f_rot), -1)
    fine_sub = m.multi_patch_pointer_head.forward_loop2(pre_g[sel], q1, p1[sel], f_rot.cos(), f_rot.sin())
    fine_sub_f = fine_sub.view(-1, merge * merge).float()

    item = dict(
        gh=gh,
        gw=gw,
        mh=mh,
        mw=mw,
        merge=merge,
        coarse_logits=coarse_f.cpu(),
        sel_focus=sel.cpu(),
        fine_focus=fine_sub_f.cpu(),
    )
    scores, g_h, g_w = E.reconstruct_fine_scores(item, parent_mode="focus", coarse_weight=0.0)
    regs = E.decode_regions_custom(scores, g_h, g_w, activation_threshold=0.3, rank_by="sum")
    pred_pt = list(regs[0]["point"]) if regs else [0.5, 0.5]
    return pred_pt[0] * 1000.0, pred_pt[1] * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bl-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--sspro-root", default="/scratch/gui_grounding/data/screenspot_pro")
    ap.add_argument("--hit-indices", required=True)
    ap.add_argument("--x-min", type=int, default=181)
    ap.add_argument("--x-max", type=int, default=320)
    ap.add_argument("--n-samples", type=int, default=300)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=8)
    ap.add_argument("--pool-shards", default="", help="Comma-separated 8-way shard ids to pool and re-shard across --nshards")
    ap.add_argument("--fl-protocol", default="native_5.7m", choices=["native_5.7m", "official_resize"])
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.bl_dir)
    import bl_adapters as A  # noqa: E402

    sspro_root = Path(args.sspro_root)
    rows = load_sspro_rows(sspro_root)
    hit_indices = json.loads(Path(args.hit_indices).read_text(encoding="utf-8"))
    samples = select_clean_samples_300(rows, hit_indices, args.x_min, args.x_max, args.n_samples)
    if args.pool_shards:
        pids_list = [int(x) for x in args.pool_shards.split(",") if x.strip() != ""]
        pool = []
        for sh_id in pids_list:
            pool.extend(samples[sh_id :: 8])
        pool.sort(key=lambda d: d["index"])
        my_samples = pool[args.shard :: args.nshards]
    else:
        my_samples = samples[args.shard :: args.nshards]
    xs = list(range(args.x_max, args.x_min - 1, -1))  # exact 140 steps: 320 -> 181

    print(
        f"[{args.tag} shard {args.shard}/{args.nshards}] {len(my_samples)}/{len(samples)} samples, "
        f"{len(xs)} steps ({args.x_max} -> {args.x_min})",
        flush=True,
    )

    ad = A.REGISTRY[args.adapter](args.ckpt)
    t0 = time.time()

    n_s, n_x = len(my_samples), len(xs)
    sample_idx_arr = np.array([s["index"] for s in my_samples], dtype=np.int32)
    xs_arr = np.array(xs, dtype=np.int32)

    if args.adapter != "focusloop":
        tok = ad.processor.tokenizer
        pref_str = get_coord_prefix(args.adapter)
        digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
        dig_t = torch.tensor(digit_ids, dtype=torch.long, device="cuda")
        pred_x = np.zeros((n_s, n_x), dtype=np.int32)

        verified = False
        for si, s in enumerate(my_samples):
            with Image.open(sspro_root / "images" / s["img_filename"]) as im:
                full_img = im.convert("RGB")
            for xi, x_star in enumerate(xs):
                crop = make_crop(full_img, s, x_star)
                pred_x[si, xi] = eval_coord_greedy_100_399(
                    ad, crop, s["instruction"], pref_str, digit_ids, dig_t, verify_once=(not verified)
                )
                verified = True
            if (si + 1) % 5 == 0 or (si + 1) == n_s:
                print(
                    f"[{args.tag} s{args.shard}] sample {si + 1}/{n_s} (idx={s['index']}) done in {time.time() - t0:.1f}s",
                    flush=True,
                )

        Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out_npz,
            tag=args.tag,
            sample_indices=sample_idx_arr,
            xs=xs_arr,
            pred_x=pred_x,
            samples_json=json.dumps(my_samples),
        )
    else:
        pred_x_1000 = np.zeros((n_s, n_x), dtype=np.float32)
        pred_y_1000 = np.zeros((n_s, n_x), dtype=np.float32)
        for si, s in enumerate(my_samples):
            with Image.open(sspro_root / "images" / s["img_filename"]) as im:
                full_img = im.convert("RGB")
            for xi, x_star in enumerate(xs):
                crop = make_crop(full_img, s, x_star)
                px, py = eval_focusloop_click(ad, crop, s["instruction"], args.fl_protocol)
                pred_x_1000[si, xi] = px
                pred_y_1000[si, xi] = py
            if (si + 1) % 5 == 0 or (si + 1) == n_s:
                print(
                    f"[{args.tag} s{args.shard}] sample {si + 1}/{n_s} (idx={s['index']}) done in {time.time() - t0:.1f}s",
                    flush=True,
                )

        Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out_npz,
            tag=args.tag,
            sample_indices=sample_idx_arr,
            xs=xs_arr,
            pred_x_1000=pred_x_1000,
            pred_y_1000=pred_y_1000,
            samples_json=json.dumps(my_samples),
        )

    print(f"[{args.tag} shard {args.shard}] SAVED {args.out_npz} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
