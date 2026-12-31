#!/usr/bin/env python3
"""Unified Figure 4 Ablation Benchmark (Strictly Aligned Settings, lambda = 0.0).

Evaluates all three Figure 4 variants on all 1,581 ScreenSpot-Pro samples under identical
settings (official_resize 5.76 MP, lambda = 0.0 i.e. NO coarse+fine score fusion, tau = 0.3,
rank_by = "sum", plus diagnostic argmax / max / mean point-extraction rules) and measures
per-sample CUDA-synchronized end-to-end latency (including full point extraction) on the
exact same samples:
  1. loop1          : Loop-1 only (coarse 28x28 tokens)
  2. global_loop2   : Loop-1 + Global Loop-2 over ALL 14x14 fine patches (lambda = 0.0)
  3. focused_loop2  : Loop-1 + Focused Loop-2 over Top-1 coarse region + 1-ring halo (lambda = 0.0)
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "source"))


def argmax_point(scores: torch.Tensor, gh: int, gw: int) -> list[float]:
    idx = int(scores.detach().float().argmax().item())
    r, c = divmod(idx, gw)
    return [(c + 0.5) / gw, (r + 0.5) / gh]


@torch.inference_mode()
def eval_and_time_sample(model, batch: dict, device: str, collect_diag: bool = False) -> dict:
    import eval_decode_tricks as E

    b = {
        k: v.to(device=device, dtype=model.dtype) if k == "pixel_values" else v.to(device)
        for k, v in batch.items()
    }
    ids = b["input_ids"]
    head = model.multi_patch_pointer_head
    merge = model.config.vision_config.spatial_merge_size
    inv = model.model.visual.rotary_pos_emb.inv_freq

    # --- 1. Shared VLM Backbone Prefill (identical for all 3 variants) ---
    torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    model._actor_visual_features.clear()
    model._actor_pre_merger_features.clear()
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
    mh, mw = gh // merge, gw // merge
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

    # --- 2. Variant A: Loop-1 Only (forward_loop1 + full region point extraction) ---
    torch.cuda.synchronize()
    t_l1_0 = time.perf_counter()
    c_rows = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_cols = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_rr, c_cc = torch.meshgrid(c_rows, c_cols, indexing="ij")
    c_rot = (torch.stack((c_rr.flatten(), c_cc.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
    c_rot = torch.cat((c_rot, c_rot), -1)
    coarse_logits, q1, p1 = head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin())
    coarse_cpu = coarse_logits.float().cpu()
    regs_l1 = E.decode_regions_custom(coarse_cpu, mh, mw, activation_threshold=0.3, rank_by="sum")
    pt_l1_sum = regs_l1[0]["point"]
    torch.cuda.synchronize()
    l1_post_ms = (time.perf_counter() - t_l1_0) * 1000.0

    # Shared Loop-1 forward timing alone (without Loop-1 terminal point extraction, since Loop-2 variants run Loop-1 -> Loop-2 -> extract)
    torch.cuda.synchronize()
    t_l1_core0 = time.perf_counter()
    c_rows = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_cols = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_rr, c_cc = torch.meshgrid(c_rows, c_cols, indexing="ij")
    c_rot = (torch.stack((c_rr.flatten(), c_cc.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
    c_rot = torch.cat((c_rot, c_rot), -1)
    coarse_logits, q1, p1 = head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin())
    torch.cuda.synchronize()
    l1_core_ms = (time.perf_counter() - t_l1_core0) * 1000.0

    # --- 3. Variant B: Global Loop-2 (ALL 14x14 patches, strictly lambda = 0.0 + full point extraction) ---
    torch.cuda.synchronize()
    t_gl_0 = time.perf_counter()
    f_rows = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
    f_rows = f_rows.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    f_cols = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
    f_cols = f_cols.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    pre_grouped = pre_patches.view(mh * mw, merge * merge, -1)
    all_sel = torch.arange(mh * mw, device=inv.device, dtype=torch.long)
    all_coords = torch.stack((f_rows.flatten(), f_cols.flatten()), -1)
    all_rot = (all_coords.unsqueeze(-1) * inv).flatten(1)
    all_rot = torch.cat((all_rot, all_rot), -1)
    fine_all = head.forward_loop2(pre_grouped[all_sel], q1, p1[all_sel], all_rot.cos(), all_rot.sin())
    # Strictly lambda = 0.0: pure Loop-2 scores s^(2)_j, zero coarse_logits fusion!
    fine_all_flat = fine_all.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw).float().cpu()
    regs_gl = E.decode_regions_custom(fine_all_flat, gh, gw, activation_threshold=0.3, rank_by="sum")
    pt_gl_sum = regs_gl[0]["point"]
    torch.cuda.synchronize()
    gl_l2_and_extract_ms = (time.perf_counter() - t_gl_0) * 1000.0

    # --- 4. Variant C: Focused Loop-2 (Top-1 region + 1-ring halo, strictly lambda = 0.0 + full point extraction) ---
    torch.cuda.synchronize()
    t_fc_0 = time.perf_counter()
    sel_fc = E.select_parents_focus_top1(coarse_logits, mh, mw, max_parents=64)
    f_rows2 = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
    f_rows2 = f_rows2.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    f_cols2 = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
    f_cols2 = f_cols2.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    pre_g2 = pre_patches.view(mh * mw, merge * merge, -1)
    fc_coords = torch.stack((f_rows2[sel_fc].flatten(), f_cols2[sel_fc].flatten()), -1)
    fc_rot = (fc_coords.unsqueeze(-1) * inv).flatten(1)
    fc_rot = torch.cat((fc_rot, fc_rot), -1)
    fine_fc = head.forward_loop2(pre_g2[sel_fc], q1, p1[sel_fc], fc_rot.cos(), fc_rot.sin())
    fine_fc_cpu = fine_fc.view(-1, merge * merge).float().cpu()
    # Strictly lambda = 0.0: pure Loop-2 scores s^(2)_j inside R, -1e4 outside R
    canvas_fc = torch.full((mh * mw, merge * merge), -1e4, dtype=torch.float32)
    canvas_fc[sel_fc.cpu()] = fine_fc_cpu
    fine_fc_flat = canvas_fc.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw)
    regs_fc = E.decode_regions_custom(fine_fc_flat, gh, gw, activation_threshold=0.3, rank_by="sum")
    pt_fc_sum = regs_fc[0]["point"]
    torch.cuda.synchronize()
    fc_l2_and_extract_ms = (time.perf_counter() - t_fc_0) * 1000.0

    # Extra diagnostic decoding rules (not included in timed blocks above)
    pt_l1_argmax = argmax_point(coarse_cpu, mh, mw)
    pt_gl_argmax = argmax_point(fine_all_flat, gh, gw)
    pt_fc_argmax = argmax_point(fine_fc_flat, gh, gw)
    regs_gl_max = E.decode_regions_custom(fine_all_flat, gh, gw, activation_threshold=0.3, rank_by="max")
    regs_gl_mean = E.decode_regions_custom(fine_all_flat, gh, gw, activation_threshold=0.3, rank_by="mean")

    out_rec = {
        "n_coarse_tokens": int(mh * mw),
        "n_fine_global": int(gh * gw),
        "n_fine_focused": int(sel_fc.numel() * merge * merge),
        "prefill_ms": round(prefill_ms, 3),
        "loop1_post_ms": round(l1_post_ms, 3),
        "loop1_core_ms": round(l1_core_ms, 3),
        "global_l2_ms": round(gl_l2_and_extract_ms, 3),
        "focused_l2_ms": round(fc_l2_and_extract_ms, 3),
        "e2e_loop1_ms": round(prefill_ms + l1_post_ms, 3),
        "e2e_global_loop2_ms": round(prefill_ms + l1_core_ms + gl_l2_and_extract_ms, 3),
        "e2e_focused_loop2_ms": round(prefill_ms + l1_core_ms + fc_l2_and_extract_ms, 3),
        "points": {
            "loop1_sum": pt_l1_sum,
            "loop1_argmax": pt_l1_argmax,
            "global_loop2_lambda0_sum": pt_gl_sum,
            "global_loop2_lambda0_argmax": pt_gl_argmax,
            "global_loop2_lambda0_max": regs_gl_max[0]["point"],
            "global_loop2_lambda0_mean": regs_gl_mean[0]["point"],
            "focused_loop2_lambda0_sum": pt_fc_sum,
            "focused_loop2_lambda0_argmax": pt_fc_argmax,
        },
    }
    if collect_diag:
        probs_gl = fine_all_flat.softmax(-1)
        p_max_gl = float(probs_gl.max().item())
        n_active_gl = int((probs_gl > 0.3 * p_max_gl).sum().item())
        probs_fc = fine_fc_flat.softmax(-1)
        p_max_fc = float(probs_fc.max().item())
        n_active_fc = int((probs_fc > 0.3 * p_max_fc).sum().item())
        out_rec["diag"] = {
            "global_logit_min": round(float(fine_all_flat.min().item()), 3),
            "global_logit_mean": round(float(fine_all_flat.mean().item()), 3),
            "global_logit_max": round(float(fine_all_flat.max().item()), 3),
            "global_p_max": round(p_max_gl, 6),
            "global_n_active_tau03": n_active_gl,
            "global_top_region_size": len(regs_gl[0]["patches"]),
            "focused_logit_max": round(float(fine_fc_cpu.max().item()), 3),
            "focused_p_max": round(p_max_fc, 6),
            "focused_n_active_tau03": n_active_fc,
            "focused_top_region_size": len(regs_fc[0]["patches"]),
        }
    return out_rec


def cmd_eval(args) -> None:
    from transformers import AutoProcessor
    from modeling_joint_query import Qwen3VLJointQuery
    import eval_decode_tricks as E

    rows = json.loads((args.data_root / "annotations/all.json").read_text(encoding="utf-8-sig"))
    device = "cuda:0"
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = Qwen3VLJointQuery.from_pretrained(
        args.checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()
    lt = getattr(model.config, "latent_tokens", 1)

    indices = list(range(args.shard, len(rows), args.nshards))
    # Warmup GPU kernels on 2 samples before recording latency!
    for w_idx in indices[:2]:
        with Image.open(args.data_root / "images" / rows[w_idx]["img_filename"]) as src:
            wb, _ = E.prepare_image_input(processor, src.convert("RGB"), rows[w_idx]["instruction"], args.protocol, lt)
        _ = eval_and_time_sample(model, wb, device, collect_diag=False)
    torch.cuda.synchronize()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with args.out.open("w", encoding="utf-8") as fh:
        for step_i, idx in enumerate(indices, 1):
            row = rows[idx]
            with Image.open(args.data_root / "images" / row["img_filename"]) as src:
                batch, _ = E.prepare_image_input(processor, src.convert("RGB"), row["instruction"], args.protocol, lt)
            res = eval_and_time_sample(model, batch, device, collect_diag=(step_i <= 10))
            w, h = row["img_size"]
            x1, y1, x2, y2 = row["bbox"]
            hits = {}
            for k, pt in res["points"].items():
                px, py = pt[0] * w, pt[1] * h
                hits[k] = int(x1 <= px <= x2 and y1 <= py <= y2)
            rec = {
                "index": idx,
                "ui_type": row["ui_type"],
                "group": row["group"],
                **{k: v for k, v in res.items() if k != "points"},
                "points": res["points"],
                "hits": hits,
            }
            fh.write(json.dumps(rec) + "\n")
            if step_i % 25 == 0:
                fh.flush()
                print(f"[shard {args.shard}] {step_i}/{len(indices)} ({time.monotonic()-t0:.1f}s)", flush=True)
    print(f"[shard {args.shard}] DONE {len(indices)} samples in {time.monotonic()-t0:.1f}s", flush=True)


def cmd_summarize(args) -> None:
    recs = []
    for p in sorted(glob.glob(str(args.out / "shard_*.jsonl"))):
        for ln in open(p, encoding="utf-8"):
            if ln.strip():
                recs.append(json.loads(ln))
    recs.sort(key=lambda r: r["index"])
    assert len(recs) == 1581, f"Expected 1581 records, got {len(recs)}"

    pt_keys = list(recs[0]["hits"].keys())
    acc_summary = {}
    for k in pt_keys:
        hits = sum(r["hits"][k] for r in recs)
        txt = [r for r in recs if r["ui_type"] == "text"]
        ico = [r for r in recs if r["ui_type"] == "icon"]
        acc_summary[k] = {
            "avg": round(hits / len(recs) * 100.0, 2),
            "text": round(sum(r["hits"][k] for r in txt) / len(txt) * 100.0, 2),
            "icon": round(sum(r["hits"][k] for r in ico) / len(ico) * 100.0, 2),
            "hits": hits,
        }

    lat_summary = {
        "n_samples": len(recs),
        "lambda_coarse_weight": 0.0,
        "protocol": args.protocol,
        "mean_coarse_tokens": round(statistics.mean(r["n_coarse_tokens"] for r in recs), 1),
        "mean_fine_tokens_global": round(statistics.mean(r["n_fine_global"] for r in recs), 1),
        "mean_fine_tokens_focused": round(statistics.mean(r["n_fine_focused"] for r in recs), 1),
        "prefill_mean_ms": round(statistics.mean(r["prefill_ms"] for r in recs), 2),
        "loop1_e2e_mean_ms": round(statistics.mean(r["e2e_loop1_ms"] for r in recs), 2),
        "global_loop2_e2e_mean_ms": round(statistics.mean(r["e2e_global_loop2_ms"] for r in recs), 2),
        "focused_loop2_e2e_mean_ms": round(statistics.mean(r["e2e_focused_loop2_ms"] for r in recs), 2),
        "delta_global_vs_loop1_ms": round(
            statistics.mean(r["e2e_global_loop2_ms"] - r["e2e_loop1_ms"] for r in recs), 2
        ),
        "delta_focused_vs_loop1_ms": round(
            statistics.mean(r["e2e_focused_loop2_ms"] - r["e2e_loop1_ms"] for r in recs), 2
        ),
    }

    diags = [r["diag"] for r in recs if "diag" in r]
    diag_summary = {}
    if diags:
        for dk in diags[0]:
            diag_summary[dk] = round(statistics.mean(d[dk] for d in diags), 4)

    out_obj = {
        "summary_latency_ms": lat_summary,
        "summary_accuracy": acc_summary,
        "diagnostic_logit_stats_sample80": diag_summary,
    }
    (args.out / "summary_unified_lambda0.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out_obj, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "summarize"], required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path("/tmp/bl/sspro"))
    ap.add_argument("--protocol", default="official_resize")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=8)
    args = ap.parse_args()
    if args.mode == "eval":
        cmd_eval(args)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
