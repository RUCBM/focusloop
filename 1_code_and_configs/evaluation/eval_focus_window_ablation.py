#!/usr/bin/env python3
"""Ablation: Local Focused Refinement vs. Global Unfocused 14x14 ("Pure Fine") & Halo Size.

Evaluates on all 1,581 ScreenSpot-Pro examples across 8 GPUs and measures single-GPU per-stage
latency (prefill, Loop-1, and each Loop-2 / pure-14x14 variant).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "source"))


def select_parents_variant(
    coarse_scores: torch.Tensor,
    mh: int,
    mw: int,
    variant: str,
) -> torch.Tensor:
    import eval_decode_tricks as E

    device = coarse_scores.device
    total_parents = mh * mw

    if variant in ("all_14x14", "all_14x14_pure_q0", "all_14x14_pure_q0_nofqn"):
        return torch.arange(total_parents, device=device, dtype=torch.long)

    if variant.startswith("topk_"):
        k = min(int(variant.split("_")[1]), total_parents)
        return coarse_scores.detach().topk(k).indices.sort().values

    regions_sum = E.decode_regions_custom(coarse_scores.detach(), mh, mw, activation_threshold=0.3, rank_by="sum")
    mask_flat = torch.zeros(total_parents, dtype=torch.float32, device=device)

    if variant.startswith("focus_h"):
        halo = int(variant.split("focus_h")[1])
        max_parents = 64 if halo <= 1 else 160
        if regions_sum and regions_sum[0]["patches"]:
            idx_t = torch.tensor(regions_sum[0]["patches"], dtype=torch.long, device=device)
            mask_flat[idx_t] = 1.0
        else:
            mask_flat[coarse_scores.detach().argmax()] = 1.0
    elif variant == "top3_h1":
        halo = 1
        max_parents = 128
        for reg in regions_sum[:3]:
            if reg["patches"]:
                idx_t = torch.tensor(reg["patches"], dtype=torch.long, device=device)
                mask_flat[idx_t] = 1.0
        mask_flat[coarse_scores.detach().topk(min(8, total_parents)).indices] = 1.0
    else:
        raise ValueError(f"Unknown variant: {variant}")

    if halo > 0:
        ksize = 2 * halo + 1
        mask_2d = mask_flat.view(1, 1, mh, mw)
        dilated = F.max_pool2d(mask_2d, kernel_size=ksize, stride=1, padding=halo).view(-1) > 0.5
    else:
        dilated = mask_flat > 0.5

    if int(dilated.sum().item()) > max_parents:
        cand = dilated.nonzero(as_tuple=False).flatten()
        keep = coarse_scores.detach()[cand].topk(max_parents).indices
        capped = torch.zeros_like(dilated)
        capped[cand[keep]] = True
        dilated = capped

    return dilated.nonzero(as_tuple=False).flatten()


VARIANTS = [
    "coarse_only",
    "focus_h0",
    "focus_h1",
    "focus_h2",
    "top3_h1",
    "topk_128",
    "topk_512",
    "all_14x14",
    "all_14x14_pure_q0",
    "all_14x14_pure_q0_nofqn",
]


def forward_pure_q0_nofqn(head, sub_pre_patches, q0_proj, cos_fine_sub, sin_fine_sub):
    """Single-loop pure 14x14 without Loop-1: feeds raw q0_proj (just like forward_loop1) + fine_proj(fine_norm(f))."""
    fine_vis = head.fine_proj(head.fine_norm(sub_pre_patches)).reshape(-1, sub_pre_patches.shape[-1])
    hidden2 = torch.cat((q0_proj, fine_vis), 0)
    for block in head.decoder:
        hidden2 = block(hidden2, cos_fine_sub, sin_fine_sub)
    normed_f = head.fine_scoring_head(hidden2)
    normed_c = head.scoring_head(hidden2)
    with torch.autocast(device_type=normed_f.device.type, enabled=False):
        s_fine_head = (normed_f[head.latent_tokens :].float() @ normed_f[: head.latent_tokens].float().T).mean(-1) / (normed_f.shape[-1] ** 0.5)
        s_coarse_head = (normed_c[head.latent_tokens :].float() @ normed_c[: head.latent_tokens].float().T).mean(-1) / (normed_c.shape[-1] ** 0.5)
    return s_fine_head, s_coarse_head


@torch.inference_mode()
def run_sample_all_variants(model, batch: dict, device: str) -> dict:
    import eval_decode_tricks as E

    b = {k: v.to(device=device, dtype=model.dtype) if k == "pixel_values" else v.to(device) for k, v in batch.items()}
    model._actor_visual_features.clear()
    model._actor_pre_merger_features.clear()
    ids = b["input_ids"]
    pos = (ids == model.config.action_token_id)[0].nonzero(as_tuple=False).flatten()

    out = model.model(
        input_ids=ids,
        attention_mask=b["attention_mask"],
        pixel_values=b["pixel_values"],
        image_grid_thw=b["image_grid_thw"],
        mm_token_type_ids=b["mm_token_type_ids"],
        use_cache=False,
        return_dict=True,
    )
    patches = model._actor_visual_features.pop()
    pre_patches = model._actor_pre_merger_features.pop()
    query = out.last_hidden_state[0, pos]

    _, gh, gw = b["image_grid_thw"][0].tolist()
    merge = model.config.vision_config.spatial_merge_size
    mh, mw = gh // merge, gw // merge
    head = model.multi_patch_pointer_head

    inv = model.model.visual.rotary_pos_emb.inv_freq
    c_rows = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_cols = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_rr, c_cc = torch.meshgrid(c_rows, c_cols, indexing="ij")
    c_rot = (torch.stack((c_rr.flatten(), c_cc.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
    c_rot = torch.cat((c_rot, c_rot), -1)

    coarse_logits, q1, p1 = head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin())

    f_rows = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
    f_rows = f_rows.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    f_cols = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
    f_cols = f_cols.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    pre_grouped = pre_patches.view(mh * mw, merge * merge, -1)

    actor_normed = getattr(head, "actor_norm", lambda x: x)(query)
    q0_proj = head.condition_proj(actor_normed.reshape(1, -1)).reshape(head.latent_tokens, -1)

    preds = {}
    coarse_cpu = coarse_logits.float().cpu()

    # Precompute full-grid fine RoPE once per sample (reused across all_14x14* variants)
    all_coords = torch.stack((f_rows.flatten(), f_cols.flatten()), -1)
    all_rot = (all_coords.unsqueeze(-1) * inv).flatten(1)
    all_rot = torch.cat((all_rot, all_rot), -1)
    all_cos, all_sin = all_rot.cos(), all_rot.sin()

    for var in VARIANTS:
        if var == "coarse_only":
            regs = E.decode_regions_custom(coarse_logits, mh, mw, activation_threshold=0.3, rank_by="sum")
            preds[var] = {"point": regs[0]["point"], "n_fine_tokens": 0}
            continue

        sel = select_parents_variant(coarse_logits, mh, mw, var)
        sub_pre = pre_grouped[sel]
        if sel.numel() == mh * mw:
            f_cos, f_sin = all_cos, all_sin
        else:
            sub_coords = torch.stack((f_rows[sel].flatten(), f_cols[sel].flatten()), -1)
            f_rot = (sub_coords.unsqueeze(-1) * inv).flatten(1)
            f_rot = torch.cat((f_rot, f_rot), -1)
            f_cos, f_sin = f_rot.cos(), f_rot.sin()

        if var == "all_14x14_pure_q0":
            zero_p1 = torch.zeros_like(p1[sel])
            fine_sub = head.forward_loop2(sub_pre, q0_proj, zero_p1, f_cos, f_sin)
            fine_sub = fine_sub.view(-1, merge * merge).float().cpu()
            canvas = fine_sub.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw)
            regs = E.decode_regions_custom(canvas, gh, gw, activation_threshold=0.3, rank_by="sum")
            preds["all_14x14_pure_q0_cw0.0"] = {
                "point": regs[0]["point"],
                "n_fine_tokens": int(sel.numel() * merge * merge),
            }
            continue

        if var == "all_14x14_pure_q0_nofqn":
            sf, sc = forward_pure_q0_nofqn(head, sub_pre, q0_proj, f_cos, f_sin)
            for tag, s_vec in [("all_14x14_pure_q0_nofqn_finehead", sf), ("all_14x14_pure_q0_nofqn_coarsehead", sc)]:
                c_flat = s_vec.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw).float().cpu()
                regs = E.decode_regions_custom(c_flat, gh, gw, activation_threshold=0.3, rank_by="sum")
                preds[tag] = {
                    "point": regs[0]["point"],
                    "n_fine_tokens": int(sel.numel() * merge * merge),
                }
            continue

        fine_sub = head.forward_loop2(sub_pre, q1, p1[sel], f_cos, f_sin)
        fine_sub = fine_sub.view(-1, merge * merge).float().cpu()
        sel_cpu = sel.cpu()

        for cw_tag, cw in [("cw0.0", 0.0), ("cw0.5", 0.5)]:
            canvas = torch.full((mh * mw, merge * merge), -1e4, dtype=torch.float32)
            canvas[sel_cpu] = fine_sub + cw * coarse_cpu[sel_cpu].unsqueeze(1)
            fine_flat = canvas.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw)
            regs = E.decode_regions_custom(fine_flat, gh, gw, activation_threshold=0.3, rank_by="sum")
            preds[f"{var}_{cw_tag}"] = {
                "point": regs[0]["point"],
                "n_fine_tokens": int(sel.numel() * merge * merge),
            }
    return preds


def cmd_eval(args) -> None:
    from transformers import AutoProcessor
    from modeling_joint_query import Qwen3VLJointQuery
    import eval_decode_tricks as E

    rows = json.loads((args.data_root / "annotations/all.json").read_text(encoding="utf-8-sig"))
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    device = "cuda:0"
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = Qwen3VLJointQuery.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    lt = getattr(model.config, "latent_tokens", 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with args.out.open("w", encoding="utf-8") as fh:
        for step_i, idx in enumerate(range(args.shard, len(rows), args.nshards), 1):
            row = rows[idx]
            with Image.open(args.data_root / "images" / row["img_filename"]) as src:
                image = src.convert("RGB")
            batch, _ = E.prepare_image_input(processor, image, row["instruction"], args.protocol, lt)
            preds = run_sample_all_variants(model, batch, device)
            w, h = row["img_size"]
            x1, y1, x2, y2 = row["bbox"]
            rec = {"index": idx, "ui_type": row["ui_type"], "group": row["group"], "variants": {}}
            for k, v in preds.items():
                px, py = v["point"][0] * w, v["point"][1] * h
                hit = int(x1 <= px <= x2 and y1 <= py <= y2)
                rec["variants"][k] = {"hit": hit, "point": v["point"], "n_fine": v["n_fine_tokens"]}
            fh.write(json.dumps(rec) + "\n")
            if step_i % 25 == 0:
                fh.flush()
                print(f"[shard {args.shard}] {step_i} done ({time.monotonic()-t0:.1f}s)", flush=True)
    print(f"[shard {args.shard}] ALL DONE in {time.monotonic()-t0:.1f}s", flush=True)


def cmd_latency(args) -> None:
    import random
    from transformers import AutoProcessor
    from modeling_joint_query import Qwen3VLJointQuery
    import eval_decode_tricks as E

    rows = json.loads((args.data_root / "annotations/all.json").read_text(encoding="utf-8-sig"))
    sample_idx = sorted(random.Random(0).sample(range(len(rows)), args.n_samples))
    device = "cuda:0"
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = Qwen3VLJointQuery.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    lt = getattr(model.config, "latent_tokens", 1)
    head = model.multi_patch_pointer_head

    w_row = rows[sample_idx[0]]
    with Image.open(args.data_root / "images" / w_row["img_filename"]) as src:
        w_batch, _ = E.prepare_image_input(processor, src.convert("RGB"), w_row["instruction"], args.protocol, lt)
    for _ in range(2):
        _ = run_sample_all_variants(model, w_batch, device)
    torch.cuda.synchronize()

    lat_vars = [v for v in VARIANTS if v != "all_14x14_pure_q0_nofqn"]
    timings: dict[str, list[float]] = {v: [] for v in lat_vars}
    token_counts: dict[str, list[int]] = {v: [] for v in lat_vars}
    prefill_ms_list: list[float] = []
    loop1_ms_list: list[float] = []
    coarse_tok_list: list[int] = []

    with torch.inference_mode():
        for idx in sample_idx:
            row = rows[idx]
            with Image.open(args.data_root / "images" / row["img_filename"]) as src:
                batch, _ = E.prepare_image_input(processor, src.convert("RGB"), row["instruction"], args.protocol, lt)
            b = {k: v.to(device=device, dtype=model.dtype) if k == "pixel_values" else v.to(device) for k, v in batch.items()}
            ids = b["input_ids"]
            pos = (ids == model.config.action_token_id)[0].nonzero(as_tuple=False).flatten()

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model._actor_visual_features.clear()
            model._actor_pre_merger_features.clear()
            out = model.model(
                input_ids=ids,
                attention_mask=b["attention_mask"],
                pixel_values=b["pixel_values"],
                image_grid_thw=b["image_grid_thw"],
                mm_token_type_ids=b["mm_token_type_ids"],
                use_cache=False,
                return_dict=True,
            )
            patches = model._actor_visual_features.pop()
            pre_patches = model._actor_pre_merger_features.pop()
            query = out.last_hidden_state[0, pos]
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            prefill_ms_list.append((t1 - t0) * 1000.0)

            _, gh, gw = b["image_grid_thw"][0].tolist()
            merge = model.config.vision_config.spatial_merge_size
            mh, mw = gh // merge, gw // merge
            coarse_tok_list.append(mh * mw)
            inv = model.model.visual.rotary_pos_emb.inv_freq
            c_rows = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
            c_cols = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
            c_rr, c_cc = torch.meshgrid(c_rows, c_cols, indexing="ij")
            c_rot = (torch.stack((c_rr.flatten(), c_cc.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
            c_rot = torch.cat((c_rot, c_rot), -1)

            torch.cuda.synchronize()
            t_l1_0 = time.perf_counter()
            coarse_logits, q1, p1 = head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin())
            torch.cuda.synchronize()
            t_l1_1 = time.perf_counter()
            loop1_ms_list.append((t_l1_1 - t_l1_0) * 1000.0)

            f_rows = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
            f_rows = f_rows.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
            f_cols = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
            f_cols = f_cols.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
            pre_grouped = pre_patches.view(mh * mw, merge * merge, -1)
            actor_normed = getattr(head, "actor_norm", lambda x: x)(query)
            q0_proj = head.condition_proj(actor_normed.reshape(1, -1)).reshape(head.latent_tokens, -1)

            for var in lat_vars:
                if var == "coarse_only":
                    timings[var].append(0.0)
                    token_counts[var].append(0)
                    continue
                torch.cuda.synchronize()
                tv0 = time.perf_counter()
                if var == "all_14x14_pure_q0":
                    # Standalone pure 14x14 pass (no Loop-1 needed)
                    sel = torch.arange(mh * mw, device=device, dtype=torch.long)
                    sub_pre = pre_grouped[sel]
                    sub_coords = torch.stack((f_rows.flatten(), f_cols.flatten()), -1)
                    f_rot = (sub_coords.unsqueeze(-1) * inv).flatten(1)
                    f_rot = torch.cat((f_rot, f_rot), -1)
                    zero_p1 = torch.zeros_like(p1[sel])
                    _ = head.forward_loop2(sub_pre, q0_proj, zero_p1, f_rot.cos(), f_rot.sin())
                else:
                    sel = select_parents_variant(coarse_logits, mh, mw, var)
                    sub_pre = pre_grouped[sel]
                    sub_coords = torch.stack((f_rows[sel].flatten(), f_cols[sel].flatten()), -1)
                    f_rot = (sub_coords.unsqueeze(-1) * inv).flatten(1)
                    f_rot = torch.cat((f_rot, f_rot), -1)
                    _ = head.forward_loop2(sub_pre, q1, p1[sel], f_rot.cos(), f_rot.sin())
                torch.cuda.synchronize()
                tv1 = time.perf_counter()
                timings[var].append((tv1 - tv0) * 1000.0)
                token_counts[var].append(int(sel.numel() * merge * merge))

    prefill_mean = statistics.mean(prefill_ms_list)
    loop1_mean = statistics.mean(loop1_ms_list)
    report = {
        "protocol": args.protocol,
        "n_samples": args.n_samples,
        "mean_coarse_tokens": round(statistics.mean(coarse_tok_list), 1),
        "prefill_mean_ms": round(prefill_mean, 2),
        "loop1_mean_ms": round(loop1_mean, 2),
        "variants": {},
    }
    for v in lat_vars:
        l2_mean = statistics.mean(timings[v])
        e2e = (prefill_mean + l2_mean) if v == "all_14x14_pure_q0" else (prefill_mean + loop1_mean + l2_mean)
        report["variants"][v] = {
            "decoder_stage_mean_ms": round(l2_mean, 2),
            "decoder_stage_median_ms": round(statistics.median(timings[v]), 2),
            "total_decoder_ms": round(l2_mean if v == "all_14x14_pure_q0" else (loop1_mean + l2_mean), 2),
            "end_to_end_ms": round(e2e, 2),
            "mean_fine_tokens": round(statistics.mean(token_counts[v]), 1),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def cmd_summarize(args) -> None:
    recs = []
    for p in sorted(glob.glob(str(args.out / "shard_*.jsonl"))):
        for ln in open(p, encoding="utf-8"):
            recs.append(json.loads(ln))
    recs.sort(key=lambda r: r["index"])
    assert len(recs) == 1581, f"Expected 1581 records, got {len(recs)}"
    keys = list(recs[0]["variants"].keys())
    summary = {"total_examples": len(recs), "variants": {}}
    for k in keys:
        hits = sum(r["variants"][k]["hit"] for r in recs)
        txt_r = [r for r in recs if r["ui_type"] == "text"]
        ico_r = [r for r in recs if r["ui_type"] == "icon"]
        txt_acc = sum(r["variants"][k]["hit"] for r in txt_r) / len(txt_r) * 100.0
        ico_acc = sum(r["variants"][k]["hit"] for r in ico_r) / len(ico_r) * 100.0
        avg_acc = hits / len(recs) * 100.0
        mean_tok = statistics.mean(r["variants"][k]["n_fine"] for r in recs)
        med_tok = statistics.median(r["variants"][k]["n_fine"] for r in recs)
        summary["variants"][k] = {
            "avg": round(avg_acc, 2),
            "text": round(txt_acc, 2),
            "icon": round(ico_acc, 2),
            "hits": hits,
            "mean_fine_tokens": round(mean_tok, 1),
            "median_fine_tokens": round(med_tok, 1),
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"=== SUMMARY ({args.out.name}, N={len(recs)}) ===")
    for k, v in summary["variants"].items():
        print(f"  {k:36s} | Text={v['text']:5.2f} | Icon={v['icon']:5.2f} | Avg={v['avg']:5.2f} ({v['hits']}/1581) | fine_tok={v['mean_fine_tokens']:.1f} (med {v['median_fine_tokens']:.0f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "latency", "summarize"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=Path("/tmp/bl/fl/ckpt8b"))
    ap.add_argument("--data-root", type=Path, default=Path("/tmp/bl/sspro"))
    ap.add_argument("--protocol", default="official_resize")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=8)
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--max-samples", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "eval":
        cmd_eval(args)
    elif args.mode == "latency":
        cmd_latency(args)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
