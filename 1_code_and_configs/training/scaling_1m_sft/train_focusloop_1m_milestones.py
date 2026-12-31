"""16-GPU (2-node DDP) B32 High-Res Desktop Trainer (Warmup / Full) with SwanLab & ScreenSpot-Pro.

- Starts from an initialized Query1/Query3 checkpoint (`from_pretrained` preserving pre-warmed
  `JointQueryHead` + `<action_query>` special token embeddings).
- Supports `effective_batch=32` across 16 GPUs (`world_size=16`, `gradient_accumulation_steps=2`).
- Evaluates full 1,581-sample ScreenSpot-Pro (`official_resize`) across all 16 ranks (~2.5 min!)
  every `--eval-every` steps + at epoch end, preserving `<output>/best` automatically.
- Reports live `train/loss`, `train/pointer_kl`, `train/lm_ce`, `train/learning_rate`, `train/grad_norm`,
  and all `screenspot_pro/*` metrics to SwanLab from global rank 0.
"""
import argparse
import json
import math
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from accelerate import Accelerator, DataLoaderConfiguration, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from transformers import AutoProcessor, get_constant_schedule, get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup
from transformers.trainer_pt_utils import LengthGroupedSampler

from modeling_joint_query import Qwen3VLJointQuery
from official_conversation_data import OfficialConversations, OfficialConversationCollator
from training_policy import configure_stage, frozen_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["warmup", "full"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--effective-batch", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0, help="Override peak LR (0 uses default: 5e-5 warmup, 5e-6 full)")
    parser.add_argument("--head-lr", type=float, default=0.0, help="Optional separate higher LR for JointQueryHead during Full stage (e.g. 2e-5)")
    parser.add_argument("--lr-scheduler", choices=["cosine", "constant_with_warmup", "constant"], default="cosine")
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--eval-on-resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--screenspot-pro-root", default="")
    parser.add_argument("--swanlab-project", default="GUI-Grounding")
    parser.add_argument("--swanlab-exp-name", required=True)
    parser.add_argument("--actor-source", choices=["hidden", "v_attn", "v_proj", "q", "k"], default=None,
                        help="<action_query> feature source; default = keep the checkpoint's config (hidden if absent)")
    parser.add_argument("--lm-loss-weight", type=float, default=0.0,
                        help="Weight on auxiliary action-text LM cross-entropy (0.0 = pure pointer localization loss)")
    parser.add_argument("--eval-steps", default="",
                        help="Comma-separated exact optimizer steps at which to save & run ScreenSpot-Pro eval")
    parser.add_argument("--segment-bounds", default="",
                        help="Comma-separated dataset index boundaries for nested prefix milestones")
    args = parser.parse_args()
    eval_steps_set = {int(x) for x in args.eval_steps.split(",") if x.strip()}

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert args.effective_batch % world_size == 0, (args.effective_batch, world_size)
    grad_accum = args.effective_batch // world_size

    a = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=grad_accum,
        dataloader_config=DataLoaderConfiguration(even_batches=True),
        # Memory only (same math): gradients live directly in the DDP all-reduce buckets instead of a second
        # fp32 copy (~35 GB for 8B), needed for 8B full fine-tuning on a single 8 x MI300X node.
        kwargs_handlers=[DistributedDataParallelKwargs(gradient_as_bucket_view=os.environ.get("DDP_BUCKET_VIEW", "0") == "1")],
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(42)

    out = Path(args.output)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.size = dict(shortest_edge=3136, longest_edge=5720064)
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if args.actor_source is not None:
        prev = getattr(cfg, "actor_source", "hidden")
        assert args.stage == "warmup" or args.smoke_updates or prev == args.actor_source, (
            f"full stage must keep the warmup actor_source ({prev}), got {args.actor_source}")
        cfg.actor_source = args.actor_source
    model = Qwen3VLJointQuery.from_pretrained(
        args.model, config=cfg, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
    # If initializing from a 1-Loop checkpoint (where fine_scoring_head wasn't saved yet),
    # copy scoring_head weights into fine_scoring_head so step-0 starts cleanly calibrated!
    ckpt_index = Path(args.model) / "model.safetensors.index.json"
    if ckpt_index.exists():
        idx_text = ckpt_index.read_text()
        if "fine_scoring_head" not in idx_text:
            with torch.no_grad():
                model.multi_patch_pointer_head.fine_scoring_head.load_state_dict(
                    model.multi_patch_pointer_head.scoring_head.state_dict()
                )
    processor.tokenizer.eos_token = "<|fim_suffix|>"
    model.config.eos_token_id = [processor.tokenizer.eos_token_id]
    model.generation_config.eos_token_id = [processor.tokenizer.eos_token_id]

    params = configure_stage(model, args.stage)
    if args.stage == "full":
        model.config.lm_loss_weight = float(args.lm_loss_weight)
        if args.lm_loss_weight <= 0.0:
            emb_w = model.get_input_embeddings().weight
            for p in model.lm_head.parameters():
                if p is not emb_w:
                    p.requires_grad_(False)
            params = [p for p in model.parameters() if p.requires_grad]
    dataset = OfficialConversations(args.data)
    total_examples = len(dataset)
    steps_per_epoch = math.ceil(total_examples / args.effective_batch)
    formal_updates = steps_per_epoch * args.epochs
    warmup_steps = math.ceil(formal_updates * 0.03)
    if args.lr > 0:
        peak = args.lr
    else:
        peak = 5e-5 if args.stage == "warmup" else 5e-6
    lengths = dataset.lengths

    if args.smoke_updates:
        indices = list(range(args.smoke_updates * args.effective_batch))
        dataset = Subset(dataset, indices)
        lengths = [lengths[i] for i in indices]

    collator = OfficialConversationCollator(processor, latent_tokens=model.config.latent_tokens)

    if args.stage == "full" and args.head_lr > 0:
        head_param_ids = {id(p) for p in model.multi_patch_pointer_head.parameters()}
        head_params = [p for p in params if id(p) in head_param_ids]
        backbone_params = [p for p in params if id(p) not in head_param_ids]
        param_groups = [
            {"params": backbone_params, "lr": peak},
            {"params": head_params, "lr": args.head_lr},
        ]
    else:
        param_groups = params

    if os.environ.get("ZERO_OPT", "0") == "1":
        # Memory only (same AdamW math): shard optimizer states across ranks (ZeRO-1), needed for 8B full
        # fine-tuning on a single 8 x MI300X node with fp32 master weights.
        from torch.distributed.optim import ZeroRedundancyOptimizer

        groups = param_groups if isinstance(param_groups[0], dict) else [{"params": param_groups}]
        optimizer = ZeroRedundancyOptimizer(groups[0]["params"], optimizer_class=torch.optim.AdamW,
                                            lr=groups[0].get("lr", peak), betas=(0.9, 0.999), eps=1e-8,
                                            weight_decay=0.0, foreach=False)
        for g in groups[1:]:
            optimizer.add_param_group(dict(g))
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=peak, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False)
    if args.lr_scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, formal_updates)
    elif args.lr_scheduler == "constant_with_warmup":
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)
    else:
        warmup_steps = 0
        scheduler = get_constant_schedule(optimizer)

    # Build deterministic index stream (segmented by prefix milestones when --segment-bounds is given)
    all_epoch_indices = []
    if args.segment_bounds and not args.smoke_updates:
        cuts = [0] + [int(x) for x in args.segment_bounds.split(",") if x.strip()] + [len(lengths)]
        for ep in range(args.epochs):
            for s_i in range(len(cuts) - 1):
                lo, hi = cuts[s_i], min(cuts[s_i + 1], len(lengths))
                if hi <= lo:
                    continue
                seg_perm = list(LengthGroupedSampler(batch_size=1, lengths=lengths[lo:hi], generator=torch.Generator().manual_seed(42 + ep * 100 + s_i)))
                all_epoch_indices.extend(lo + idx for idx in seg_perm)
    else:
        for ep in range(args.epochs):
            ep_sampler = LengthGroupedSampler(batch_size=1, lengths=lengths, generator=torch.Generator().manual_seed(42 + ep))
            all_epoch_indices.extend(list(ep_sampler))

    if args.resume_step > 0 and not args.smoke_updates:
        skip_n = args.resume_step * args.effective_batch
        all_epoch_indices = all_epoch_indices[skip_n:]

    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=all_epoch_indices,
        collate_fn=collator,
        num_workers=2 if args.smoke_updates else 6,
        pin_memory=True,
    )

    if os.environ.get("ZERO_OPT", "0") == "1":
        # AcceleratedOptimizer's device placement round-trips state_dict(), which ZeRO cannot do unconsolidated;
        # optimizer state is created lazily on the right device anyway.
        model, optimizer, loader = a.prepare(model, optimizer, loader, device_placement=[True, False, True])
    else:
        model, optimizer, loader = a.prepare(model, optimizer, loader)
    raw = a.unwrap_model(model)
    frozen_versions = {name: p._version for name, p in raw.named_parameters() if not p.requires_grad}
    initial_frozen_sha = frozen_sha256(raw) if args.stage == "warmup" and args.smoke_updates else None

    step = 0
    if args.resume_step > 0 and not args.smoke_updates:
        for _ in range(args.resume_step):
            scheduler.step()
        step = args.resume_step

    config = dict(
        stage=args.stage,
        initialization=args.model,
        data=args.data,
        original_conversation_examples=total_examples,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        full_epoch_optimizer_steps=formal_updates,
        resume_step=step,
        world_size=a.num_processes,
        batch_per_gpu=1,
        gradient_accumulation_steps=grad_accum,
        effective_batch=args.effective_batch,
        learning_rate=peak,
        head_learning_rate=args.head_lr if (args.stage == "full" and args.head_lr > 0) else peak,
        lr_scheduler=args.lr_scheduler,
        warmup_steps=warmup_steps,
        latent_tokens=raw.config.latent_tokens,
        actor_implementation=raw.config.actor_implementation,
        actor_source=raw.config.actor_source,
    )

    swanlab_run = None
    if a.is_main_process and not (args.smoke_updates or args.max_updates):
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_config.json").write_text(json.dumps(config, indent=2))
        if args.swanlab_project:
            import swanlab

            swanlab_run = swanlab.init(
                project=args.swanlab_project,
                experiment_name=args.swanlab_exp_name,
                config=config,
                logdir=str(out / "swanlab"),
            )
    a.wait_for_everyone()

    best_acc = -1.0
    if (out / "best/best_score.json").is_file():
        try:
            best_acc = float(json.loads((out / "best/best_score.json").read_text()).get("click_accuracy", -1.0))
        except Exception:
            best_acc = -1.0

    best_top1_acc = -1.0
    if (out / "best_top1_sum/best_score.json").is_file():
        try:
            best_top1_acc = float(json.loads((out / "best_top1_sum/best_score.json").read_text()).get("click_accuracy", -1.0))
        except Exception:
            best_top1_acc = -1.0

    def update_best_top1(metrics_dict, ckpt_src):
        nonlocal best_top1_acc
        cur_t1 = metrics_dict.get("screenspot_pro_top1_sum/click_accuracy", -1.0)
        if cur_t1 >= 0.0 and cur_t1 >= best_top1_acc:
            best_top1_acc = cur_t1
            if a.is_main_process:
                bt1_dir = out / "best_top1_sum"
                if bt1_dir.exists():
                    shutil.rmtree(bt1_dir)
                shutil.copytree(ckpt_src, bt1_dir)
                (bt1_dir / "best_score.json").write_text(
                    json.dumps({"step": step, "click_accuracy": best_top1_acc}, indent=2)
                )

    def log(values):
        if a.is_main_process:
            record = dict(step=step, **values)
            print(json.dumps(record), flush=True)
            if not (args.smoke_updates or args.max_updates):
                with (out / "metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                if swanlab_run is not None:
                    import swanlab

                    swanlab.log(values, step=step)

    def save():
        a.wait_for_everyone()
        if a.is_main_process:
            ckpt_dir = out / "last"
            raw.save_pretrained(ckpt_dir)
            processor.save_pretrained(ckpt_dir)
            (ckpt_dir / "checkpoint_metadata.json").write_text(
                json.dumps(dict(training_step=step, stage=args.stage, highres_desktop_mix=True))
            )
        a.wait_for_everyone()

    # Run Step-0 baseline ScreenSpot-Pro eval before any updates so SwanLab shows the exact starting point!
    if (
        step == 0
        and not (args.smoke_updates or args.max_updates)
        and args.screenspot_pro_root
        and (Path(args.screenspot_pro_root) / "READY").is_file()
        and not (out / "screenspot_pro" / "step_000000_init" / "COMPLETE").is_file()
    ):
        save()
        from periodic_screenspot_pro import evaluate_screenspot_pro

        m0 = evaluate_screenspot_pro(
            a,
            model,
            processor,
            args.screenspot_pro_root,
            out / "screenspot_pro" / "step_000000_init",
            out / "last",
            0,
            protocol="official_resize",
        )
        log(m0)
        best_acc = m0.get("screenspot_pro/click_accuracy", -1.0)
        if a.is_main_process:
            best_dir = out / "best"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(out / "last", best_dir)
        update_best_top1(m0, out / "last")
        a.wait_for_everyone()

    need_resume_eval = (
        step > 0
        and getattr(args, "eval_on_resume", False)
        and not (args.smoke_updates or args.max_updates)
        and bool(args.screenspot_pro_root)
        and (Path(args.screenspot_pro_root) / "READY").is_file()
        and not (out / "screenspot_pro" / f"step_{step:06d}" / "COMPLETE").is_file()
    )
    if a.num_processes > 1:
        re_flag = torch.tensor([1 if need_resume_eval else 0], device=a.device, dtype=torch.int32)
        dist.broadcast(re_flag, src=0)
        need_resume_eval = bool(re_flag.item())
    if need_resume_eval:
        from periodic_screenspot_pro import evaluate_screenspot_pro

        res_ckpt = out / "last" if (out / "last" / "config.json").is_file() else Path(args.model)
        m_res = evaluate_screenspot_pro(
            a,
            model,
            processor,
            args.screenspot_pro_root,
            out / "screenspot_pro" / f"step_{step:06d}",
            res_ckpt,
            step,
            protocol="official_resize",
        )
        log(m_res)
        cur_acc = m_res.get("screenspot_pro/click_accuracy", -1.0)
        if cur_acc >= best_acc:
            best_acc = cur_acc
            if a.is_main_process:
                best_dir = out / "best"
                if best_dir.exists():
                    shutil.rmtree(best_dir)
                shutil.copytree(res_ckpt, best_dir)
                (best_dir / "best_score.json").write_text(
                    json.dumps({"step": step, "click_accuracy": best_acc}, indent=2)
                )
        update_best_top1(m_res, res_ckpt)
        a.wait_for_everyone()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    acc_loss, acc_ptr, acc_lm = [], [], []

    for item in loader:
        with a.accumulate(model):
            with a.autocast():
                result = model(**item["batch"], loss_only=True, use_cache=False)
            assert torch.isfinite(result.loss), f"Non-finite loss at step {step}"
            loss = result.loss.detach()
            pointer = result.pointer_loss.detach()
            lm = result.lm_loss.detach() if result.lm_loss is not None else loss.new_zeros(())
            acc_loss.append(loss)
            acc_ptr.append(pointer)
            acc_lm.append(lm)
            a.backward(result.loss)
            del result
            norm = None
            if a.sync_gradients:
                if args.stage == "warmup":
                    assert all(
                        p.grad is None and p._version == frozen_versions[n]
                        for n, p in raw.named_parameters()
                        if not p.requires_grad
                    )
                norm = a.clip_grad_norm_(params, 1.0)
                assert torch.isfinite(norm), f"Non-finite grad norm at step {step}"
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if a.sync_gradients:
                scheduler.step()
                step += 1
                mean_loss = torch.stack(acc_loss).mean()
                mean_ptr = torch.stack(acc_ptr).mean()
                mean_lm = torch.stack(acc_lm).mean()
                acc_loss.clear()
                acc_ptr.clear()
                acc_lm.clear()
                values = a.reduce(torch.stack([mean_loss, mean_ptr, mean_lm]), reduction="mean")
                log(
                    {
                        "train/loss": values[0].item(),
                        "train/pointer_kl": values[1].item(),
                        "train/lm_ce": values[2].item(),
                        "train/learning_rate": lr,
                        "train/grad_norm": norm.item(),
                    }
                )
                if args.smoke_updates and step >= args.smoke_updates:
                    if initial_frozen_sha is not None:
                        assert frozen_sha256(raw) == initial_frozen_sha
                    break
                if args.max_updates and step >= args.max_updates:
                    break
                hit_milestone = step in eval_steps_set
                need_periodic_save = not (args.smoke_updates or args.max_updates) and (
                    hit_milestone
                    or (args.save_every > 0 and step % args.save_every == 0)
                    or (args.eval_every > 0 and step % args.eval_every == 0)
                )
                if need_periodic_save:
                    save()
                    if hit_milestone and a.is_main_process:
                        ms_dir = out / "milestones" / f"step_{step:06d}"
                        ms_dir.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(out / "last", ms_dir, dirs_exist_ok=True)
                    a.wait_for_everyone()
                    if (
                        (hit_milestone or (args.eval_every > 0 and step % args.eval_every == 0))
                        and args.screenspot_pro_root
                        and (Path(args.screenspot_pro_root) / "READY").is_file()
                    ):
                        from periodic_screenspot_pro import evaluate_screenspot_pro

                        metrics = evaluate_screenspot_pro(
                            a,
                            model,
                            processor,
                            args.screenspot_pro_root,
                            out / "screenspot_pro" / f"step_{step:06d}",
                            out / "last",
                            step,
                            protocol="official_resize",
                        )
                        log(metrics)
                        cur_acc = metrics.get("screenspot_pro/click_accuracy", -1.0)
                        if cur_acc >= best_acc:
                            best_acc = cur_acc
                            if a.is_main_process:
                                best_dir = out / "best"
                                if best_dir.exists():
                                    shutil.rmtree(best_dir)
                                shutil.copytree(out / "last", best_dir)
                                (best_dir / "best_score.json").write_text(
                                    json.dumps({"step": step, "click_accuracy": best_acc}, indent=2)
                                )
                        update_best_top1(metrics, out / "last")
                        a.wait_for_everyone()
                        model.train()

    if args.smoke_updates or args.max_updates:
        if a.is_main_process:
            print(f"SMOKE_16GPU_PASSED {args.smoke_updates or args.max_updates} updates!", flush=True)
    else:
        save()
        if args.screenspot_pro_root and (Path(args.screenspot_pro_root) / "READY").is_file():
            eval_dir = out / "screenspot_pro" / f"step_{step:06d}_final"
            if not eval_dir.exists():
                from periodic_screenspot_pro import evaluate_screenspot_pro

                metrics = evaluate_screenspot_pro(
                    a, model, processor, args.screenspot_pro_root, eval_dir, out / "last", step, protocol="official_resize"
                )
                log(metrics)
                cur_acc = metrics.get("screenspot_pro/click_accuracy", -1.0)
                if cur_acc >= best_acc and a.is_main_process:
                    best_dir = out / "best"
                    if best_dir.exists():
                        shutil.rmtree(best_dir)
                    shutil.copytree(out / "last", best_dir)
                    (best_dir / "best_score.json").write_text(
                        json.dumps({"step": step, "click_accuracy": best_acc}, indent=2)
                    )
                update_best_top1(metrics, out / "last")
                a.wait_for_everyone()
        if a.is_main_process:
            (out / "COMPLETE").write_text(f"{args.stage} stage complete at step {step}, best_acc={best_acc:.4f}\n")
            if swanlab_run is not None:
                import swanlab

                swanlab.finish()
    a.wait_for_everyone()
    a.end_training()


if __name__ == "__main__":
    main()
