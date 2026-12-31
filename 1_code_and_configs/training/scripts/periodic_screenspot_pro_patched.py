"""Synchronous ScreenSpot-Pro inference with the live training model (original top-3+mean + headline top-1+sum)."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from PIL import Image

from eval_screenspot_pro_gui_actor import aggregate, point_hit, prepare_input, summarize
from gui_actor_decode import decode_regions


def checkpoint_hashes(checkpoint):
    hashes = {}
    for path in sorted(checkpoint.glob('*.safetensors')):
        with path.open('rb') as handle:
            hashes[path.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
    assert hashes
    return hashes


def decode_regions_sum(scores, grid_h, grid_w, activation_threshold=0.3):
    """Same connected-region decoder as decode_regions, ranking regions by total probability mass (sum)."""
    assert scores.numel() == grid_h * grid_w
    assert 0 < activation_threshold < 1
    probs = scores.detach().float().cpu().softmax(-1)
    assert torch.isfinite(probs).all()
    p_max = probs.max()
    active = set(torch.where(probs > p_max * activation_threshold)[0].tolist())
    if not active:
        active = {int(probs.argmax().item())}
    regions = []
    while active:
        first = min(active)
        active.remove(first)
        queue, members = [first], []
        while queue:
            index = queue.pop(0)
            members.append(index)
            row, col = divmod(index, grid_w)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = row + dr, col + dc
                neighbor = nr * grid_w + nc
                if 0 <= nr < grid_h and 0 <= nc < grid_w and neighbor in active:
                    active.remove(neighbor)
                    queue.append(neighbor)
        indices = torch.tensor(members, dtype=torch.long)
        weights = probs[indices]
        x = ((indices % grid_w + .5) / grid_w * weights).sum() / weights.sum()
        y = ((indices // grid_w + .5) / grid_h * weights).sum() / weights.sum()
        regions.append(dict(point=[x.item(), y.item()], score=weights.sum().item(), patches=members))
    return sorted(regions, key=lambda r: r['score'], reverse=True)


def select_parents_focus_top1(coarse_scores, mh, mw, max_parents=64):
    """Focus Loop-2 on the Top-1 sum-ranked coarse region + 3x3 halo (exact FocusLoop inference rule)."""
    device = coarse_scores.device
    regions_sum = decode_regions_sum(coarse_scores.detach(), mh, mw, activation_threshold=0.3)
    mask_flat = torch.zeros(mh * mw, dtype=torch.float32, device=device)
    if regions_sum and regions_sum[0]['patches']:
        idx_t = torch.tensor(regions_sum[0]['patches'], dtype=torch.long, device=device)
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


def forward_dual_pointer_scores(unwrapped, batch):
    """Single backbone + Loop-1 pass returning (scores_orig, scores_top1_cw0, scores_top1_cw05).

    Supports all actor_source modes ('hidden', 'v_attn', 'v_proj', 'q', 'k') and optional use_llm_visual.
    scores_orig is bit-identical to unwrapped(**batch, compute_pointer=True, loss_only=True).pointer_logits[0].
    """
    from modeling_joint_query import select_top3_dilated_parents

    input_ids = batch['input_ids']
    image_grid_thw = batch['image_grid_thw']
    actor_mask = input_ids == unwrapped.config.action_token_id
    lt = getattr(unwrapped.config, 'latent_tokens', 1)
    pos = actor_mask[0].nonzero(as_tuple=False).flatten()
    assert len(pos) == lt

    unwrapped._actor_visual_features.clear()
    unwrapped._actor_pre_merger_features.clear()
    if hasattr(unwrapped, '_actor_src_features'):
        unwrapped._actor_src_features.clear()
        unwrapped._actor_src_capture = getattr(unwrapped.config, 'actor_source', 'hidden') != 'hidden'
    try:
        outputs = unwrapped.model(
            input_ids=input_ids,
            attention_mask=batch.get('attention_mask'),
            pixel_values=batch['pixel_values'],
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=batch.get('mm_token_type_ids'),
            use_cache=False,
            return_dict=True,
        )
    finally:
        if hasattr(unwrapped, '_actor_src_capture'):
            unwrapped._actor_src_capture = False

    assert len(unwrapped._actor_visual_features) == 1
    patches = unwrapped._actor_visual_features.pop()
    pre_patches = unwrapped._actor_pre_merger_features.pop()
    hidden = outputs.last_hidden_state
    if getattr(unwrapped.config, 'actor_source', 'hidden') == 'hidden':
        actor_states = hidden
    else:
        assert len(unwrapped._actor_src_features) == 1
        actor_states = unwrapped._actor_src_features.pop()
        assert actor_states.shape == hidden.shape, (actor_states.shape, hidden.shape)
    query = actor_states[0, pos]

    _, gh, gw = image_grid_thw[0].tolist()
    merge = unwrapped.config.vision_config.spatial_merge_size
    mh, mw = gh // merge, gw // merge
    inv = unwrapped.model.visual.rotary_pos_emb.inv_freq

    c_rows = torch.arange(mh, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_cols = torch.arange(mw, device=inv.device, dtype=inv.dtype) * merge + (merge - 1) / 2.0
    c_rr, c_cc = torch.meshgrid(c_rows, c_cols, indexing='ij')
    c_rot = (torch.stack((c_rr.flatten(), c_cc.flatten()), -1).unsqueeze(-1) * inv).flatten(1)
    c_rot = torch.cat((c_rot, c_rot), -1)

    head = unwrapped.multi_patch_pointer_head
    if getattr(unwrapped.config, 'use_llm_visual', False):
        img_mask = input_ids[0] == unwrapped.config.image_token_id
        llm_vis = hidden[0, img_mask]
        coarse_logits, q1, p1 = head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin(), llm_vis=llm_vis)
    else:
        coarse_logits, q1, p1 = head.forward_loop1(patches, query, c_rot.cos(), c_rot.sin())

    f_rows = torch.arange(gh, device=inv.device, dtype=inv.dtype).unsqueeze(1).expand(gh, gw)
    f_rows = f_rows.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    f_cols = torch.arange(gw, device=inv.device, dtype=inv.dtype).unsqueeze(0).expand(gh, gw)
    f_cols = f_cols.reshape(mh, merge, mw, merge).transpose(1, 2).reshape(mh * mw, merge * merge)
    pre_grouped = pre_patches.view(mh * mw, merge * merge, -1)

    # 1. Exact original decoding (Top-3 mean + top-8 + 3x3 halo, max_parents=128, cw=0.5)
    sel_orig = select_top3_dilated_parents(coarse_logits, mh, mw, gt_coarse_mask=None)
    coords_orig = torch.stack((f_rows[sel_orig].flatten(), f_cols[sel_orig].flatten()), -1)
    f_rot_orig = (coords_orig.unsqueeze(-1) * inv).flatten(1)
    f_rot_orig = torch.cat((f_rot_orig, f_rot_orig), -1)
    fine_orig = head.forward_loop2(pre_grouped[sel_orig], q1, p1[sel_orig], f_rot_orig.cos(), f_rot_orig.sin())
    comb_orig = fine_orig.view(-1, merge * merge) + 0.5 * coarse_logits[sel_orig].unsqueeze(1).to(fine_orig.dtype)
    canvas_orig = fine_orig.new_full((mh * mw, merge * merge), -1e4)
    canvas_orig[sel_orig] = comb_orig
    scores_orig = canvas_orig.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw)

    # 2. FocusLoop headline Top-1 + sum decoding (Top-1 sum + 3x3 halo, max_parents=64, cw=0.0 & cw=0.5)
    sel_top1 = select_parents_focus_top1(coarse_logits, mh, mw, max_parents=64)
    coords_top1 = torch.stack((f_rows[sel_top1].flatten(), f_cols[sel_top1].flatten()), -1)
    f_rot_top1 = (coords_top1.unsqueeze(-1) * inv).flatten(1)
    f_rot_top1 = torch.cat((f_rot_top1, f_rot_top1), -1)
    fine_top1 = head.forward_loop2(pre_grouped[sel_top1], q1, p1[sel_top1], f_rot_top1.cos(), f_rot_top1.sin())

    fine_t1_cpu = fine_top1.view(-1, merge * merge).float().cpu()
    coarse_cpu = coarse_logits.float().cpu()
    sel_t1_cpu = sel_top1.cpu()

    canvas_t1_cw0 = torch.full((mh * mw, merge * merge), -1e4, dtype=torch.float32)
    canvas_t1_cw0[sel_t1_cpu] = fine_t1_cpu
    scores_t1_cw0 = canvas_t1_cw0.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw)

    canvas_t1_cw05 = torch.full((mh * mw, merge * merge), -1e4, dtype=torch.float32)
    canvas_t1_cw05[sel_t1_cpu] = fine_t1_cpu + 0.5 * coarse_cpu[sel_t1_cpu].unsqueeze(1)
    scores_t1_cw05 = canvas_t1_cw05.view(mh, mw, merge, merge).transpose(1, 2).reshape(gh * gw)

    return scores_orig, scores_t1_cw0, scores_t1_cw05


@torch.no_grad()
def evaluate_screenspot_pro(accelerator, model, processor, data_root, output, checkpoint, step,
                           protocol='native_capped'):
    data_root, output, checkpoint = map(Path, (data_root, output, checkpoint))
    assert (data_root / 'READY').is_file()
    rows = json.loads((data_root / 'annotations/all.json').read_text(encoding='utf-8-sig'))
    assert len(rows) == 1581 and len({row['id'] for row in rows}) == 1581
    if accelerator.is_local_main_process:
        output.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.eval()
    original_size = dict(processor.image_processor.size)
    merge = processor.image_processor.merge_size
    if accelerator.device.type == 'cuda':
        torch.cuda.empty_cache()
    rank, world = accelerator.process_index, accelerator.num_processes
    local_preds = []
    local_preds_t1 = []
    local_preds_t1_cw05 = []
    for completed, index in enumerate(range(rank, len(rows), world), 1):
        row = rows[index]
        with Image.open(data_root / 'images' / row['img_filename']) as source:
            image = source.convert('RGB')
        assert list(image.size) == row['img_size']
        width, height = image.size
        batch, resized = prepare_input(processor, image, row['instruction'], protocol, latent_tokens=getattr(unwrapped.config, 'latent_tokens', 3))
        batch = {key: value.to(accelerator.device) for key, value in batch.items()}
        with accelerator.autocast():
            scores_orig, scores_t1_cw0, scores_t1_cw05 = forward_dual_pointer_scores(unwrapped, batch)
        _, gh, gw = batch['image_grid_thw'][0].tolist()
        stride = getattr(unwrapped.config, 'pointer_grid_stride', merge)
        fg_h, fg_w = gh // stride, gw // stride

        regions = decode_regions(scores_orig, fg_h, fg_w)
        point = regions[0]['point']
        pixel_point = [point[0] * width, point[1] * height]
        record = dict(row, index=index, point_normalized=point, point_pixels=pixel_point,
                      point_in_bbox=point_hit(pixel_point, row['bbox']), resized_image_size=resized,
                      processed_image_size=[gw * processor.image_processor.patch_size, gh * processor.image_processor.patch_size],
                      image_grid_thw=[1, gh, gw], post_merge_grid=[fg_h, fg_w],
                      candidates=[dict(point=r['point'], score=r['score'], patch_count=len(r['patches']))
                                  for r in regions[:3]])
        local_preds.append(record)

        regs_t1 = decode_regions_sum(scores_t1_cw0, fg_h, fg_w)
        pt_t1 = regs_t1[0]['point']
        px_t1 = [pt_t1[0] * width, pt_t1[1] * height]
        local_preds_t1.append(dict(
            row, index=index, point_normalized=pt_t1, point_pixels=px_t1,
            point_in_bbox=point_hit(px_t1, row['bbox']), resized_image_size=resized,
            candidates=[dict(point=r['point'], score=r['score'], patch_count=len(r['patches']))
                        for r in regs_t1[:3]],
        ))

        regs_t1_cw05 = decode_regions_sum(scores_t1_cw05, fg_h, fg_w)
        pt_t1_cw05 = regs_t1_cw05[0]['point']
        px_t1_cw05 = [pt_t1_cw05[0] * width, pt_t1_cw05[1] * height]
        local_preds_t1_cw05.append(dict(
            index=index, id=row['id'], ui_type=row['ui_type'], group=row['group'],
            platform=row['platform'], application=row['application'],
            point_in_bbox=point_hit(px_t1_cw05, row['bbox']),
        ))

        if completed % 25 == 0:
            print(f'SCREENSPOT_PRO_PROGRESS step={step} rank={rank} completed={completed}', flush=True)
        del scores_orig, scores_t1_cw0, scores_t1_cw05, batch
    processor.image_processor.size = original_size
    import torch.distributed as dist
    gathered = [None for _ in range(world)] if accelerator.is_main_process else None
    gathered_t1 = [None for _ in range(world)] if accelerator.is_main_process else None
    gathered_t1_cw05 = [None for _ in range(world)] if accelerator.is_main_process else None
    dist.gather_object(local_preds, gathered, dst=0)
    dist.gather_object(local_preds_t1, gathered_t1, dst=0)
    dist.gather_object(local_preds_t1_cw05, gathered_t1_cw05, dst=0)
    values = {}
    if accelerator.is_main_process:
        for r_idx, r_list in enumerate(gathered):
            (output / f'predictions_rank_{r_idx}.jsonl').write_text(
                ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in r_list), encoding='utf-8'
            )
            (output / f'rank_{r_idx}.COMPLETE').write_text(str(len(r_list)))
        aggregate(SimpleNamespace(output=output, shards=world, data_root=data_root,
                                  checkpoint=checkpoint, protocol=protocol), rows, defer_complete=True)
        summary_path = output / 'summary.json'
        summary = json.loads(summary_path.read_text())
        latent_tokens = getattr(accelerator.unwrap_model(model).config, 'latent_tokens', 3)
        query_interface = getattr(accelerator.unwrap_model(model).config, 'query_interface', 'concatenate_three_hidden_states_then_project_to_three_queries')
        summary.update(training_step=step, dtype='float32 training weights; bfloat16 autocast',
                       checkpoint_weights_sha256=checkpoint_hashes(checkpoint),
                       architecture='joint_query_v1', latent_tokens=latent_tokens, action_tokens=['<action_query>'], latent_token_sequence=['<action_query>']*latent_tokens, query_interface=query_interface, query_aggregation='mean_patch_logits', feature='post-merger patches', patch_grid='post-merger row-major', selection='Best ScreenSpot-Pro checkpoint retained alongside last')

        # Aggregate Top-1 + sum (cw=0.0 headline & cw=0.5 reference)
        recs_t1 = sorted([x for sub in gathered_t1 for x in sub], key=lambda r: r['index'])
        recs_t1_cw05 = sorted([x for sub in gathered_t1_cw05 for x in sub], key=lambda r: r['index'])
        assert [r['index'] for r in recs_t1] == list(range(len(rows)))
        assert [r['index'] for r in recs_t1_cw05] == list(range(len(rows)))
        metrics_t1 = summarize(recs_t1)
        metrics_t1_cw05 = summarize(recs_t1_cw05)
        (output / 'predictions_top1_sum.jsonl').write_text(
            ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in recs_t1), encoding='utf-8'
        )
        (output / 'summary_top1_sum.json').write_text(
            json.dumps(dict(
                training_step=step,
                protocol=protocol,
                decoding='focus_top1_halo3x3_max64_cw0.0_tau0.3_rank_sum',
                metrics=metrics_t1,
                metrics_cw05=metrics_t1_cw05,
            ), ensure_ascii=False, indent=2),
            encoding='utf-8',
        )
        summary['metrics_top1_sum'] = metrics_t1
        summary['metrics_top1_sum_cw05'] = metrics_t1_cw05
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        (output / 'COMPLETE').write_text('All 1581 clicks aggregated (orig + top1_sum); checkpoint hashes and training step recorded.\n')
        metrics = summary['metrics']
        values = {'screenspot_pro/click_accuracy': metrics['overall']['point_in_bbox'],
                  'screenspot_pro/hits': metrics['overall']['hits'],
                  'screenspot_pro/examples': metrics['overall']['count']}
        for ui, result in metrics['ui_type'].items():
            values[f'screenspot_pro/{ui}_click_accuracy'] = result['point_in_bbox']
        for field in ['group', 'platform', 'application', 'group_ui_type']:
            for name, result in metrics[field].items():
                values[f'screenspot_pro/{field}/{name}/click_accuracy'] = result['point_in_bbox']
                values[f'screenspot_pro/{field}/{name}/examples'] = result['count']

        # Emit headline top-1 + sum metrics alongside original metrics
        values['screenspot_pro_top1_sum/click_accuracy'] = metrics_t1['overall']['point_in_bbox']
        values['screenspot_pro_top1_sum/hits'] = metrics_t1['overall']['hits']
        values['screenspot_pro_top1_sum/examples'] = metrics_t1['overall']['count']
        for ui, result in metrics_t1['ui_type'].items():
            values[f'screenspot_pro_top1_sum/{ui}_click_accuracy'] = result['point_in_bbox']
        for name, result in metrics_t1['group'].items():
            values[f'screenspot_pro_top1_sum/group/{name}/click_accuracy'] = result['point_in_bbox']

        values['screenspot_pro_top1_sum_cw05/click_accuracy'] = metrics_t1_cw05['overall']['point_in_bbox']
        values['screenspot_pro_top1_sum_cw05/hits'] = metrics_t1_cw05['overall']['hits']
    accelerator.wait_for_everyone()
    if accelerator.device.type == 'cuda':
        torch.cuda.empty_cache()
    return values
