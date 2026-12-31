#!/usr/bin/env python3
"""Single-model decoding-side trick benchmark for GUI-8B (Qwen3VL-8B Loop2) on ScreenSpot-Pro.

Strictly single-checkpoint (no model soup / no multi-checkpoint ensembling).
Tests lightweight test-time decoding tricks:
  1. Connected-region ranking criterion: mean (baseline) vs sum (probability mass) vs max (peak) vs power_sum
  2. Softmax temperature T & activation_threshold tau & power-weighted centroid & parabolic sub-patch peak
  3. 4-connectivity vs 8-connectivity & 2D spatial Gaussian smoothing on fine logits/probs
  4. Loop-1 / Loop-2 logit fusion weight alpha (fine + alpha * coarse, or log_prob fusion)
  5. Loop-1 -> Loop-2 candidate selection fix (sum-ranked Top-5 + 5x5 halo + max_parents=256/512 vs baseline 128)
  6. Single-pass resolution scaling (native_5.7m, native_9.6m, resize_8.3m vs official_resize 5.76m)
  7. Lightweight 2-step local crop-zoom refinement (with optional Stage-1 Gaussian/prior gating)
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

SOURCE_DIR = Path(__file__).resolve().parents[1] / "training" / "source"
sys.path.insert(0, str(SOURCE_DIR))


def decode_regions_custom(
    scores: torch.Tensor,
    grid_h: int,
    grid_w: int,
    *,
    temperature: float = 1.0,
    activation_threshold: float = 0.3,
    rank_by: str = "mean",          # "mean" | "sum" | "max" | "sum_sqrt"
    centroid_power: float = 1.0,    # weight = probs ** centroid_power
    conn8: bool = False,
    smooth_sigma: float = 0.0,      # 2D Gaussian blur on 2D logit map before softmax (or prob map if <0)
    prob_smooth_sigma: float = 0.0,
) -> list[dict]:
    assert scores.numel() == grid_h * grid_w
    s = scores.detach().float().cpu()
    if smooth_sigma > 0:
        s2d = s.view(1, 1, grid_h, grid_w)
        k = _gaussian_kernel_2d(smooth_sigma)
        pad = k.shape[-1] // 2
        # Only smooth valid (> -1e3) regions without bleeding -1e4 mask!
        valid = (s2d > -1e3).float()
        s2d_clean = torch.where(s2d > -1e3, s2d, torch.zeros_like(s2d))
        num = F.conv2d(s2d_clean * valid, k, padding=pad)
        den = F.conv2d(valid, k, padding=pad).clamp_min(1e-6)
        s = torch.where(valid > 0.5, num / den, s2d).view(-1)

    probs = (s / temperature).softmax(-1)
    if prob_smooth_sigma > 0:
        p2d = probs.view(1, 1, grid_h, grid_w)
        k = _gaussian_kernel_2d(prob_smooth_sigma)
        pad = k.shape[-1] // 2
        probs = F.conv2d(p2d, k, padding=pad).view(-1)
        probs = probs / probs.sum().clamp_min(1e-12)

    p_max = probs.max()
    active = set(torch.where(probs > p_max * activation_threshold)[0].tolist())
    if not active:
        active = {int(probs.argmax().item())}

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if conn8:
        neighbors += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    regions = []
    while active:
        first = min(active)
        active.remove(first)
        queue, members = [first], []
        while queue:
            index = queue.pop(0)
            members.append(index)
            row, col = divmod(index, grid_w)
            for dr, dc in neighbors:
                nr, nc = row + dr, col + dc
                neighbor = nr * grid_w + nc
                if 0 <= nr < grid_h and 0 <= nc < grid_w and neighbor in active:
                    active.remove(neighbor)
                    queue.append(neighbor)
        indices = torch.tensor(members, dtype=torch.long)
        p_mem = probs[indices]
        w = p_mem.pow(centroid_power) if centroid_power != 1.0 else p_mem
        x = ((indices % grid_w + 0.5) / grid_w * w).sum() / w.sum()
        y = ((indices // grid_w + 0.5) / grid_h * w).sum() / w.sum()
        if rank_by == "mean":
            sc = p_mem.mean().item()
        elif rank_by == "sum":
            sc = p_mem.sum().item()
        elif rank_by == "max":
            sc = p_mem.max().item()
        elif rank_by == "sum_sqrt":
            sc = (p_mem.sum() / (len(members) ** 0.5)).item()
        elif rank_by == "max_plus_sum":
            sc = (p_mem.max() + 0.25 * p_mem.sum()).item()
        else:
            raise ValueError(f"Unknown rank_by={rank_by}")
        regions.append(
            dict(
                point=[x.item(), y.item()],
                score=sc,
                mass=p_mem.sum().item(),
                peak=p_mem.max().item(),
                patches=members,
            )
        )
    return sorted(regions, key=lambda r: r["score"], reverse=True)


_KERNEL_CACHE: dict[float, torch.Tensor] = {}


def _gaussian_kernel_2d(sigma: float) -> torch.Tensor:
    if sigma not in _KERNEL_CACHE:
        radius = max(1, int(math.ceil(2.0 * sigma)))
        coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
        g1 = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g2 = torch.outer(g1, g1)
        g2 = g2 / g2.sum()
        _KERNEL_CACHE[sigma] = g2.view(1, 1, 2 * radius + 1, 2 * radius + 1)
    return _KERNEL_CACHE[sigma]


def select_parents_sum128(
    coarse_scores: torch.Tensor,
    mh: int,
    mw: int,
    *,
    max_parents: int = 128,
) -> torch.Tensor:
    """Same ~33-parent scale & 3x3 halo as training, fixing only mean->sum region ranking."""
    device = coarse_scores.device
    regions_sum = decode_regions_custom(coarse_scores.detach(), mh, mw, activation_threshold=0.3, rank_by="sum")
    regions_max = decode_regions_custom(coarse_scores.detach(), mh, mw, activation_threshold=0.3, rank_by="max")
    mask_flat = torch.zeros(mh * mw, dtype=torch.float32, device=device)
    for reg in regions_sum[:3] + regions_max[:2]:
        if reg["patches"]:
            idx_t = torch.tensor(reg["patches"], dtype=torch.long, device=device)
            mask_flat[idx_t] = 1.0
    topk = min(8, mh * mw)
    mask_flat[coarse_scores.detach().topk(topk).indices] = 1.0
    mask_2d = mask_flat.view(1, 1, mh, mw)
    dilated = F.max_pool2d(mask_2d, kernel_size=3, stride=1, padding=1).view(-1) > 0.5
    if int(dilated.sum().item()) > max_parents:
        top_idx = coarse_scores.detach().topk(max_parents).indices
        capped = torch.zeros_like(dilated)
        capped[top_idx] = True
        dilated = capped
    return dilated.nonzero(as_tuple=False).flatten()


def select_parents_focus_top1(
    coarse_scores: torch.Tensor,
    mh: int,
    mw: int,
    *,
    max_parents: int = 64,
) -> torch.Tensor:
    """Focus Loop-2 exclusively on the Top-1 sum-ranked coarse region + 3x3 halo (zero cross-region interference)."""
    device = coarse_scores.device
    regions_sum = decode_regions_custom(coarse_scores.detach(), mh, mw, activation_threshold=0.3, rank_by="sum")
    mask_flat = torch.zeros(mh * mw, dtype=torch.float32, device=device)
    if regions_sum and regions_sum[0]["patches"]:
        idx_t = torch.tensor(regions_sum[0]["patches"], dtype=torch.long, device=device)
        mask_flat[idx_t] = 1.0
    else:
        mask_flat[coarse_scores.detach().argmax()] = 1.0
    mask_2d = mask_flat.view(1, 1, mh, mw)
    dilated = F.max_pool2d(mask_2d, kernel_size=3, stride=1, padding=1).view(-1) > 0.5
    if int(dilated.sum().item()) > max_parents:
        cand = dilated.nonzero(as_tuple=False).flatten()
        keep = coarse_scores.detach()[cand].topk(max_parents).indices
        capped = torch.zeros_like(dilated)
        capped[cand[keep]] = True
        dilated = capped
    return dilated.nonzero(as_tuple=False).flatten()


def prepare_image_input(processor, image: Image.Image, instruction: str, protocol: str, latent_tokens: int):
    from official_conversation_data import OfficialConversationCollator
    from experiment_policy import official_resize_image

    if protocol == "official_resize":
        processor.image_processor.size = {"shortest_edge": 3136, "longest_edge": 5720064}
        img_proc = official_resize_image(image)
    elif protocol == "native_5.7m":
        processor.image_processor.size = {"shortest_edge": 3136, "longest_edge": 5720064}
        img_proc = image
    elif protocol == "native_9.6m":
        processor.image_processor.size = {"shortest_edge": 3136, "longest_edge": 9600000}
        img_proc = image
    elif protocol == "resize_8.3m":
        # Like official_resize, but at 4K 8.2944 MP (3840x2160) instead of 5.76 MP
        area = 8294400
        processor.image_processor.size = {"shortest_edge": 3136, "longest_edge": 8294400}
        img_proc = image
        if img_proc.width * img_proc.height != area:
            ratio = (area / (img_proc.width * img_proc.height)) ** 0.5
            img_proc = img_proc.resize((int(img_proc.width * ratio), int(img_proc.height * ratio)))
    elif protocol == "caponly_8.8m":
        # Only downscale if > 8.85 MP, never artificially upscale 1080p/1440p/4K!
        processor.image_processor.size = {"shortest_edge": 3136, "longest_edge": 8847360}
        img_proc = image
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    stream = io.BytesIO()
    img_proc.save(stream, format="PNG")
    payload = dict(image_bytes=stream.getvalue())
    resized_size = list(img_proc.size)

    conversations = [
        {"from": "human", "value": "<image> " + instruction},
        {"from": "gpt", "value": "pyautogui.click(x=0.5, y=0.5)", "bbox_gt": [0.0, 0.0, 1.0, 1.0], "recipient": "os", "end_turn": True},
    ]
    row_in = dict(**payload, conversations=conversations, actions=1)
    batch = OfficialConversationCollator(processor, latent_tokens=latent_tokens)([row_in])["batch"]
    batch.pop("labels", None)
    batch.pop("multi_patch_labels", None)
    batch.pop("fine_multi_patch_labels", None)
    return batch, resized_size


@torch.inference_mode()
def forward_dump_single(model, batch, device: str):
    """Run backbone + Loop-1 once, then extract both exact-128 Loop-2 and improved-384 Loop-2 logits."""
    from modeling_joint_query import select_top3_dilated_parents

    batch_gpu = {
        k: v.to(device=device, dtype=model.dtype) if k == "pixel_values" else v.to(device)
        for k, v in batch.items()
    }
    input_ids = batch_gpu["input_ids"]
    attention_mask = batch_gpu["attention_mask"]
    pixel_values = batch_gpu["pixel_values"]
    image_grid_thw = batch_gpu["image_grid_thw"]
    mm_token_type_ids = batch_gpu["mm_token_type_ids"]

    model._actor_visual_features.clear()
    model._actor_pre_merger_features.clear()
    actor_mask = input_ids == model.config.action_token_id
    lt = getattr(model.config, "latent_tokens", 1)
    pos = actor_mask[0].nonzero(as_tuple=False).flatten()
    assert len(pos) == lt

    outputs = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        mm_token_type_ids=mm_token_type_ids,
        use_cache=False,
        return_dict=True,
    )
    patches = model._actor_visual_features.pop()
    pre_patches = model._actor_pre_merger_features.pop()
    query = outputs.last_hidden_state[0, pos]  # [lt, d_lm]

    _, gh, gw = image_grid_thw[0].tolist()
    merge = model.config.vision_config.spatial_merge_size
    mh, mw = gh // merge, gw // merge

    inv = model.model.visual.rotary_pos_emb.inv_freq
    c_rows = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_cols = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_rr, c_cc = torch.meshgrid(c_rows, c_cols, indexing="ij")
    c_rot = (torch.stack((c_rr.flatten(), c_cc.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
    c_rot = torch.cat((c_rot, c_rot), -1)

    coarse_logits, q1, p1 = model.multi_patch_pointer_head.forward_loop1(
        patches, query, c_rot.cos(), c_rot.sin()
    )

    f_rows = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
    f_rows = f_rows.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    f_cols = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
    f_cols = f_cols.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    pre_grouped = pre_patches.view(mh * mw, merge * merge, -1)

    def run_l2(sel_parents: torch.Tensor) -> torch.Tensor:
        sub_pre = pre_grouped[sel_parents]
        sub_p1 = p1[sel_parents]
        sub_coords = torch.stack((f_rows[sel_parents].flatten(), f_cols[sel_parents].flatten()), -1)
        f_rot = (sub_coords.unsqueeze(-1) * inv).flatten(1)
        f_rot = torch.cat((f_rot, f_rot), -1)
        fine_sub = model.multi_patch_pointer_head.forward_loop2(
            sub_pre, q1, sub_p1, f_rot.cos(), f_rot.sin()
        )
        return fine_sub.view(-1, merge * merge).float().cpu()

    sel_128 = select_top3_dilated_parents(coarse_logits, mh, mw, gt_coarse_mask=None, max_parents=128)
    fine_128 = run_l2(sel_128)

    sel_sum128 = select_parents_sum128(coarse_logits, mh, mw, max_parents=128)
    fine_sum128 = run_l2(sel_sum128)

    sel_focus = select_parents_focus_top1(coarse_logits, mh, mw, max_parents=64)
    fine_focus = run_l2(sel_focus)

    return dict(
        gh=gh,
        gw=gw,
        mh=mh,
        mw=mw,
        merge=merge,
        coarse_logits=coarse_logits.float().cpu(),
        sel_128=sel_128.cpu().to(torch.int32),
        fine_128=fine_128,
        sel_sum128=sel_sum128.cpu().to(torch.int32),
        fine_sum128=fine_sum128,
        sel_focus=sel_focus.cpu().to(torch.int32),
        fine_focus=fine_focus,
    )


def reconstruct_fine_scores(
    item: dict,
    *,
    parent_mode: str = "128",      # "128" | "384" | "coarse_only"
    coarse_weight: float = 0.5,
    logprob_fusion: bool = False,
) -> tuple[torch.Tensor, int, int]:
    gh, gw, mh, mw, merge = item["gh"], item["gw"], item["mh"], item["mw"], item["merge"]
    coarse = item["coarse_logits"].float()
    if parent_mode == "coarse_only":
        return coarse, mh, mw

    sel = item[f"sel_{parent_mode}"].long()
    fine_sub = item[f"fine_{parent_mode}"].float()  # [M, 4]

    if logprob_fusion:
        # Principled log-probability decomposition: log P(parent) + fine residual log P(sub | selected)
        c_lp = coarse.log_softmax(-1)[sel].unsqueeze(1)
        f_lp = fine_sub.flatten().log_softmax(-1).view(-1, merge * merge)
        combined = f_lp + coarse_weight * c_lp
    else:
        combined = fine_sub + coarse_weight * coarse[sel].unsqueeze(1)

    canvas = torch.full((mh * mw, merge * merge), -1e4, dtype=torch.float32)
    canvas[sel] = combined
    fine_flat = canvas.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw)
    return fine_flat, gh, gw


def cmd_dump(args):
    from transformers import AutoProcessor
    from modeling_joint_query import Qwen3VLJointQuery

    rows = json.loads((args.data_root / "annotations/all.json").read_text(encoding="utf-8-sig"))
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(42)

    args.output.mkdir(parents=True, exist_ok=True)
    shard_path = args.output / f"dump_rank_{rank}.pt"
    if shard_path.exists():
        print(f"[rank {rank}] {shard_path} already exists, skipping.", flush=True)
        return

    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = Qwen3VLJointQuery.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device).eval()
    lt = getattr(model.config, "latent_tokens", 1)

    out_items = []
    t0 = time.monotonic()
    for step_i, idx in enumerate(range(rank, len(rows), world), 1):
        row = rows[idx]
        with Image.open(args.data_root / "images" / row["img_filename"]) as src:
            image = src.convert("RGB")
        batch, resized = prepare_image_input(processor, image, row["instruction"], args.protocol, lt)
        dumped = forward_dump_single(model, batch, device)
        dumped["index"] = idx
        dumped["resized"] = resized
        out_items.append(dumped)
        if step_i % 25 == 0 or idx + world >= len(rows):
            print(
                json.dumps(
                    dict(rank=rank, protocol=args.protocol, done=step_i, sec=round(time.monotonic() - t0, 1))
                ),
                flush=True,
            )

    tmp = args.output / f"dump_rank_{rank}.pt.tmp"
    torch.save(out_items, tmp)
    tmp.rename(shard_path)


def load_all_shards(dump_dir: Path, shards: int = 8) -> list[dict]:
    all_items = []
    for r in range(shards):
        all_items.extend(torch.load(dump_dir / f"dump_rank_{r}.pt", map_location="cpu", weights_only=False))
    all_items.sort(key=lambda x: x["index"])
    assert [x["index"] for x in all_items] == list(range(len(all_items)))
    return all_items


def eval_config(rows: list[dict], items: list[dict], cfg: dict) -> dict:
    hits = 0
    icon_hits = icon_n = 0
    text_hits = text_n = 0
    group_hits: dict[str, list[int]] = {}
    pts_out = []

    for row, item in zip(rows, items):
        scores, gh, gw = reconstruct_fine_scores(
            item,
            parent_mode=cfg.get("parent_mode", "128"),
            coarse_weight=cfg.get("coarse_weight", 0.5),
            logprob_fusion=cfg.get("logprob_fusion", False),
        )
        if cfg.get("argmax_only", False):
            k = int(scores.argmax().item())
            pt = [(k % gw + 0.5) / gw, (k // gw + 0.5) / gh]
        else:
            regs = decode_regions_custom(
                scores,
                gh,
                gw,
                temperature=cfg.get("temperature", 1.0),
                activation_threshold=cfg.get("threshold", 0.3),
                rank_by=cfg.get("rank_by", "mean"),
                centroid_power=cfg.get("centroid_power", 1.0),
                conn8=cfg.get("conn8", False),
                smooth_sigma=cfg.get("smooth_sigma", 0.0),
                prob_smooth_sigma=cfg.get("prob_smooth_sigma", 0.0),
            )
            pt = regs[0]["point"]
        w, h = row["img_size"]
        px, py = pt[0] * w, pt[1] * h
        x1, y1, x2, y2 = row["bbox"]
        hit = int(x1 <= px <= x2 and y1 <= py <= y2)
        hits += hit
        if row["ui_type"] == "icon":
            icon_hits += hit
            icon_n += 1
        else:
            text_hits += hit
            text_n += 1
        group_hits.setdefault(row["group"], [0, 0])
        group_hits[row["group"]][0] += hit
        group_hits[row["group"]][1] += 1
        pts_out.append(dict(index=row["index"] if "index" in row else len(pts_out), point=pt, hit=hit))

    n = len(rows)
    return dict(
        name=cfg["name"],
        hits=hits,
        total=n,
        acc=round(100.0 * hits / n, 2),
        icon_acc=round(100.0 * icon_hits / icon_n, 2),
        text_acc=round(100.0 * text_hits / text_n, 2),
        groups={g: round(100.0 * v[0] / v[1], 2) for g, v in sorted(group_hits.items())},
        pts=pts_out,
    )


def cmd_sweep(args):
    rows = json.loads((args.data_root / "annotations/all.json").read_text(encoding="utf-8-sig"))
    items = load_all_shards(args.dump_dir, args.shards)

    configs = [
        # 0. Exact baseline check
        dict(name="00_baseline_exact (mean, T=1.0, th=0.3, cw=0.5, M=128)", parent_mode="128", rank_by="mean", temperature=1.0, threshold=0.3, coarse_weight=0.5),
        dict(name="01_coarse_loop1_only (28x28->32x32 grid)", parent_mode="coarse_only", rank_by="mean", temperature=1.0, threshold=0.3),
        dict(name="02_argmax_patch_center", parent_mode="128", argmax_only=True, coarse_weight=0.5),

        # 1. Region ranking criterion alone
        dict(name="10_rank_sum (total prob mass)", parent_mode="128", rank_by="sum", temperature=1.0, threshold=0.3, coarse_weight=0.5),
        dict(name="11_rank_max (peak / argmax region)", parent_mode="128", rank_by="max", temperature=1.0, threshold=0.3, coarse_weight=0.5),
        dict(name="12_rank_sum_sqrt", parent_mode="128", rank_by="sum_sqrt", temperature=1.0, threshold=0.3, coarse_weight=0.5),
        dict(name="13_rank_max_plus_sum", parent_mode="128", rank_by="max_plus_sum", temperature=1.0, threshold=0.3, coarse_weight=0.5),
        dict(name="14_rank_sum_conn8", parent_mode="128", rank_by="sum", conn8=True, temperature=1.0, threshold=0.3, coarse_weight=0.5),

        # 2. Activation threshold & Softmax temperature
        dict(name="20_th=0.5_mean", parent_mode="128", rank_by="mean", temperature=1.0, threshold=0.5, coarse_weight=0.5),
        dict(name="21_th=0.5_sum", parent_mode="128", rank_by="sum", temperature=1.0, threshold=0.5, coarse_weight=0.5),
        dict(name="22_th=0.2_sum", parent_mode="128", rank_by="sum", temperature=1.0, threshold=0.2, coarse_weight=0.5),
        dict(name="23_T=0.5_sum", parent_mode="128", rank_by="sum", temperature=0.5, threshold=0.3, coarse_weight=0.5),
        dict(name="24_T=0.7_sum", parent_mode="128", rank_by="sum", temperature=0.7, threshold=0.3, coarse_weight=0.5),
        dict(name="25_T=1.3_sum", parent_mode="128", rank_by="sum", temperature=1.3, threshold=0.3, coarse_weight=0.5),
        dict(name="26_T=1.5_sum", parent_mode="128", rank_by="sum", temperature=1.5, threshold=0.3, coarse_weight=0.5),
        dict(name="27_centroid_pow2_sum", parent_mode="128", rank_by="sum", temperature=1.0, threshold=0.3, centroid_power=2.0, coarse_weight=0.5),

        # 3. Loop-1 / Loop-2 fusion weight
        dict(name="30_cw=0.0_fine_only_mean", parent_mode="128", rank_by="mean", coarse_weight=0.0),
        dict(name="31_cw=0.0_fine_only_sum", parent_mode="128", rank_by="sum", coarse_weight=0.0),
        dict(name="32_cw=0.25_sum", parent_mode="128", rank_by="sum", coarse_weight=0.25),
        dict(name="33_cw=0.75_sum", parent_mode="128", rank_by="sum", coarse_weight=0.75),
        dict(name="34_cw=1.0_sum", parent_mode="128", rank_by="sum", coarse_weight=1.0),
        dict(name="35_cw=1.25_sum", parent_mode="128", rank_by="sum", coarse_weight=1.25),
        dict(name="36_logprob_cw=0.5_sum", parent_mode="128", rank_by="sum", coarse_weight=0.5, logprob_fusion=True),
        dict(name="37_logprob_cw=1.0_sum", parent_mode="128", rank_by="sum", coarse_weight=1.0, logprob_fusion=True),

        # 4. Improved Loop-1 -> Loop-2 parent candidate selection (sum128 & focus_top1)
        dict(name="40_sum128_mean_cw0.5", parent_mode="sum128", rank_by="mean", coarse_weight=0.5),
        dict(name="41_sum128_sum_cw0.5", parent_mode="sum128", rank_by="sum", coarse_weight=0.5),
        dict(name="42_sum128_sum_th0.2_cw0.75", parent_mode="sum128", rank_by="sum", threshold=0.2, coarse_weight=0.75),
        dict(name="43_sum128_sum_th0.15_cw0.75", parent_mode="sum128", rank_by="sum", threshold=0.15, coarse_weight=0.75),
        dict(name="44_focusTop1_mean_cw0.5", parent_mode="focus", rank_by="mean", coarse_weight=0.5),
        dict(name="45_focusTop1_sum_cw0.5", parent_mode="focus", rank_by="sum", coarse_weight=0.5),
        dict(name="46_focusTop1_sum_th0.2_cw0.75", parent_mode="focus", rank_by="sum", threshold=0.2, coarse_weight=0.75),
        dict(name="47_focusTop1_sum_cw0.0_fineOnly", parent_mode="focus", rank_by="sum", threshold=0.25, coarse_weight=0.0),

        # 5. Spatial 2D Gaussian smoothing on fine grid (M=128)
        dict(name="50_M128_sum_probblur0.5_th0.2_cw0.75", parent_mode="128", rank_by="sum", threshold=0.2, prob_smooth_sigma=0.5, coarse_weight=0.75),
        dict(name="51_sum128_sum_probblur0.5_th0.2_cw0.75", parent_mode="sum128", rank_by="sum", threshold=0.2, prob_smooth_sigma=0.5, coarse_weight=0.75),
    ]

    summary_rows = []
    for cfg in configs:
        res = eval_config(rows, items, cfg)
        res_clean = {k: v for k, v in res.items() if k != "pts"}
        summary_rows.append(res_clean)
        print(
            f"{res['acc']:6.2f}% ({res['hits']:4d}/{res['total']}) | Icon {res['icon_acc']:5.2f}% | Text {res['text_acc']:5.2f}% | {res['name']}",
            flush=True,
        )

    if args.save_json:
        args.save_json.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False))
    if args.export_stage1_points:
        best_cfg = dict(name="stage1_for_zoom", parent_mode="sum128", rank_by="sum", threshold=0.2, coarse_weight=0.75)
        res = eval_config(rows, items, best_cfg)
        args.export_stage1_points.write_text(json.dumps(res["pts"], indent=2))


@torch.inference_mode()
def cmd_zoom(args):
    """Single-model 2-step local zoom-in decode around Stage-1 predicted point."""
    from transformers import AutoProcessor
    from modeling_joint_query import Qwen3VLJointQuery

    rows = json.loads((args.data_root / "annotations/all.json").read_text(encoding="utf-8-sig"))
    stage1_pts = json.loads(args.stage1_points.read_text())
    assert len(stage1_pts) == len(rows)

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = f"cuda:{local_rank}"
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.manual_seed(42)

    args.output.mkdir(parents=True, exist_ok=True)
    shard_path = args.output / f"zoom_rank_{rank}.pt"
    if shard_path.exists():
        print(f"[rank {rank}] {shard_path} already exists, skipping.", flush=True)
        return

    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = Qwen3VLJointQuery.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device).eval()
    lt = getattr(model.config, "latent_tokens", 1)

    out_items = []
    t0 = time.monotonic()
    for step_i, idx in enumerate(range(rank, len(rows), world), 1):
        row = rows[idx]
        s1_pt = stage1_pts[idx]["point"]  # normalized [x, y]
        with Image.open(args.data_root / "images" / row["img_filename"]) as src:
            image = src.convert("RGB")
        w, h = image.size

        # Crop a square/aspect-preserving local window around s1_pt in native pixels
        crop_frac = args.crop_frac
        cw = max(640, min(w, int(round(w * crop_frac))))
        ch = max(640, min(h, int(round(h * crop_frac))))
        cx = s1_pt[0] * w
        cy = s1_pt[1] * h
        x0 = int(round(cx - cw / 2.0))
        y0 = int(round(cy - ch / 2.0))
        x0 = max(0, min(w - cw, x0))
        y0 = max(0, min(h - ch, y0))
        x1_crop = x0 + cw
        y1_crop = y0 + ch

        cropped = image.crop((x0, y0, x1_crop, y1_crop))
        batch, resized = prepare_image_input(processor, cropped, row["instruction"], args.protocol, lt)
        dumped = forward_dump_single(model, batch, device)
        dumped["index"] = idx
        dumped["crop_box"] = [x0, y0, x1_crop, y1_crop]
        dumped["orig_size"] = [w, h]
        dumped["s1_point"] = s1_pt
        out_items.append(dumped)
        if step_i % 25 == 0 or idx + world >= len(rows):
            print(
                json.dumps(
                    dict(rank=rank, mode="zoom", frac=crop_frac, done=step_i, sec=round(time.monotonic() - t0, 1))
                ),
                flush=True,
            )

    tmp = args.output / f"zoom_rank_{rank}.pt.tmp"
    torch.save(out_items, tmp)
    tmp.rename(shard_path)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dump = sub.add_parser("dump")
    p_dump.add_argument("--checkpoint", required=True, type=Path)
    p_dump.add_argument("--data-root", required=True, type=Path)
    p_dump.add_argument("--output", required=True, type=Path)
    p_dump.add_argument("--protocol", default="official_resize")

    p_sweep = sub.add_parser("sweep")
    p_sweep.add_argument("--data-root", required=True, type=Path)
    p_sweep.add_argument("--dump-dir", required=True, type=Path)
    p_sweep.add_argument("--shards", type=int, default=8)
    p_sweep.add_argument("--save-json", type=Path, default=None)
    p_sweep.add_argument("--export-stage1-points", type=Path, default=None)

    p_zoom = sub.add_parser("zoom")
    p_zoom.add_argument("--checkpoint", required=True, type=Path)
    p_zoom.add_argument("--data-root", required=True, type=Path)
    p_zoom.add_argument("--stage1-points", required=True, type=Path)
    p_zoom.add_argument("--output", required=True, type=Path)
    p_zoom.add_argument("--crop-frac", type=float, default=0.5)
    p_zoom.add_argument("--protocol", default="official_resize")

    args = p.parse_args()
    if args.cmd == "dump":
        cmd_dump(args)
    elif args.cmd == "sweep":
        cmd_sweep(args)
    elif args.cmd == "zoom":
        cmd_zoom(args)


if __name__ == "__main__":
    main()
