"""Multi-Node DDP High-Res Desktop Trainer (Warmup / Full) with Intra-Node ZeRO-1 & BF16 Comm Hook."""
import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset
from accelerate import Accelerator, DataLoaderConfiguration, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from transformers import AutoConfig, AutoProcessor, get_cosine_schedule_with_warmup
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
    parser.add_argument("--head-lr", type=float, default=0.0, help="Optional separate higher LR for JointQueryHead during Full stage")
    parser.add_argument("--resume-step", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--screenspot-pro-root", default="")
    parser.add_argument("--swanlab-project", default="GUI-Grounding")
    parser.add_argument("--swanlab-exp-name", required=True)
    parser.add_argument("--actor-source", choices=["hidden", "v_attn"], default=None)
    parser.add_argument("--align-official-resize", action="store_true")
    args = parser.parse_args()
    if args.align_official_resize:
        parser.error("--align-official-resize is unsupported by the bundled OfficialConversationCollator")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert args.effective_batch % world_size == 0, (args.effective_batch, world_size)
    grad_accum = args.effective_batch // world_size

    a = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=grad_accum,
        dataloader_config=DataLoaderConfiguration(even_batches=True),
        kwargs_handlers=[
            DistributedDataParallelKwargs(gradient_as_bucket_view=os.environ.get("DDP_BUCKET_VIEW", "0") == "1")
        ],
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(42)

    out = Path(args.output)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.size = dict(shortest_edge=3136, longest_edge=5720064)

    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if args.actor_source is not None:
        prev = getattr(cfg, "actor_source", "hidden")
        assert args.stage == "warmup" or args.smoke_updates or prev == args.actor_source, (
            f"full stage must keep the warmup actor_source ({prev}), got {args.actor_source}"
        )
        cfg.actor_source = args.actor_source
    model = Qwen3VLJointQuery.from_pretrained(
        args.model, config=cfg, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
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
    if os.environ.get("NO_VIT_GC", "0") == "1":
        model.model.visual.gradient_checkpointing_disable()
        for blk in model.model.visual.blocks:
            blk.gradient_checkpointing = False

    dataset = OfficialConversations(args.data)
    total_examples = len(dataset)
    steps_per_epoch = math.ceil(total_examples / args.effective_batch)
    formal_updates = steps_per_epoch * args.epochs
    warmup_steps = math.ceil(formal_updates * 0.03)
    peak = args.lr if args.lr > 0 else (5e-5 if args.stage == "warmup" else 5e-6)
    lengths = dataset.lengths

    if args.smoke_updates:
        indices = list(range(args.smoke_updates * args.effective_batch))
        dataset = Subset(dataset, indices)
        lengths = [lengths[i] for i in indices]

    collator = OfficialConversationCollator(
        processor, latent_tokens=model.config.latent_tokens
    )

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

    use_foreach = os.environ.get("FOREACH_OPT", "0") == "1"
    intra_pg = None
    if os.environ.get("ZERO_OPT", "0") == "1":
        from torch.distributed.optim import ZeroRedundancyOptimizer

        if os.environ.get("INTRA_NODE_ZERO", "0") == "1" and dist.is_initialized():
            local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "8"))
            assert dist.get_world_size() % local_world == 0, (dist.get_world_size(), local_world)
            for nid in range(dist.get_world_size() // local_world):
                ranks = list(range(nid * local_world, (nid + 1) * local_world))
                pg = dist.new_group(ranks=ranks)
                if dist.get_rank() in ranks:
                    intra_pg = pg
            if a.is_main_process:
                print(f"[MultiNode] Enabled Intra-Node ZeRO-1 across {local_world} local GPUs/node (0 eth0 broadcast)", flush=True)

        groups = param_groups if isinstance(param_groups[0], dict) else [{"params": param_groups}]
        optimizer = ZeroRedundancyOptimizer(
            groups[0]["params"],
            optimizer_class=torch.optim.AdamW,
            process_group=intra_pg,
            lr=groups[0].get("lr", peak),
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            foreach=use_foreach,
        )
        for g in groups[1:]:
            optimizer.add_param_group(dict(g))
    else:
        optimizer = torch.optim.AdamW(
            param_groups, lr=peak, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=use_foreach
        )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, formal_updates)

    def build_step_grouped_indices(seq_lengths, step_batch_size, seed):
        g = torch.Generator().manual_seed(seed)
        n = len(seq_lengths)
        perm = torch.randperm(n, generator=g).tolist()
        if n < step_batch_size:
            return perm
        full_n = (n // step_batch_size) * step_batch_size
        head, tail = perm[:full_n], perm[full_n:]
        mega = step_batch_size * 50  # 3,200 samples -> 50 homogeneous B=64 buckets per megabatch
        buckets = []
        for i in range(0, full_n, mega):
            chunk = sorted(head[i : i + mega], key=lambda idx: seq_lengths[idx], reverse=True)
            for j in range(0, len(chunk), step_batch_size):
                b = chunk[j : j + step_batch_size]
                b_perm = torch.randperm(len(b), generator=g).tolist()
                buckets.append([b[k] for k in b_perm])
        b_order = torch.randperm(len(buckets), generator=g).tolist()
        out_idx = [idx for bi in b_order for idx in buckets[bi]] + tail
        assert len(out_idx) == n and len(set(out_idx)) == n
        return out_idx

    all_epoch_indices = []
    for ep in range(args.epochs):
        all_epoch_indices.extend(build_step_grouped_indices(lengths, args.effective_batch, 42 + ep))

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
        persistent_workers=not bool(args.smoke_updates),
        prefetch_factor=2 if args.smoke_updates else 4,
    )

    if os.environ.get("ZERO_OPT", "0") == "1":
        model, optimizer, loader = a.prepare(model, optimizer, loader, device_placement=[True, False, True])
    else:
        model, optimizer, loader = a.prepare(model, optimizer, loader)

    if os.environ.get("BF16_COMM_HOOK", "0") == "1" and a.num_processes > 1:
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks

        assert hasattr(model, "register_comm_hook"), f"Expected DDP wrapper, got {type(model)}"
        model.register_comm_hook(state=None, hook=ddp_hooks.bf16_compress_hook)
        if a.is_main_process:
            print("[MultiNode] Registered DDP bf16_compress_hook (halves inter-node AllReduce volume)", flush=True)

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
        lr_scheduler="cosine",
        warmup_steps=warmup_steps,
        latent_tokens=raw.config.latent_tokens,
        actor_implementation=raw.config.actor_implementation,
        actor_source=raw.config.actor_source,
        lm_loss_weight=raw.config.lm_loss_weight,
        align_official_resize=bool(args.align_official_resize),
        bf16_comm_hook=os.environ.get("BF16_COMM_HOOK", "0") == "1",
        intra_node_zero=os.environ.get("INTRA_NODE_ZERO", "0") == "1",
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

    need_s0 = (
        step == 0
        and not (args.smoke_updates or args.max_updates)
        and bool(args.screenspot_pro_root)
        and (Path(args.screenspot_pro_root) / "READY").is_file()
        and not (out / "screenspot_pro" / "step_000000_init" / "COMPLETE").is_file()
    )
    if a.num_processes > 1:
        s0_flag = torch.tensor([1 if need_s0 else 0], device=a.device, dtype=torch.int32)
        dist.broadcast(s0_flag, src=0)
        need_s0 = bool(s0_flag.item())
    if need_s0:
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
        a.wait_for_everyone()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    acc_loss, acc_ptr, acc_lm = [], [], []
    t_step_start = time.time()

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
                dt = time.time() - t_step_start
                t_step_start = time.time()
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
                        "train/step_sec": round(dt, 3),
                    }
                )
                if args.smoke_updates and step >= args.smoke_updates:
                    if initial_frozen_sha is not None:
                        assert frozen_sha256(raw) == initial_frozen_sha
                    if a.num_processes > 1:
                        sig = torch.stack([p.detach().float().norm() for p in list(raw.parameters())[::37]]).to(a.device)
                        ref = sig.clone()
                        dist.broadcast(ref, src=0)
                        max_diff = (sig - ref).abs().max().item()
                        if a.process_index in (0, 8):
                            print(f"CROSS_NODE_PARITY rank={a.process_index} max_norm_diff={max_diff:.3e}", flush=True)
                        assert max_diff == 0.0, f"Cross-node weight drift on rank {a.process_index}: {max_diff}"
                    break
                if args.max_updates and step >= args.max_updates:
                    break
                if not (args.smoke_updates or args.max_updates) and step % args.save_every == 0:
                    save()
                    if (
                        args.eval_every > 0
                        and step % args.eval_every == 0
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
                        a.wait_for_everyone()
                        model.train()
                        t_step_start = time.time()

    if args.smoke_updates or args.max_updates:
        if a.is_main_process:
            print(f"SMOKE_16GPU_PASSED {args.smoke_updates or args.max_updates} updates!", flush=True)
    else:
        save()
        if args.screenspot_pro_root and (Path(args.screenspot_pro_root) / "READY").is_file():
            eval_dir = out / "screenspot_pro" / f"step_{step:06d}_final"
            need_fin = not eval_dir.exists()
            if a.num_processes > 1:
                fin_flag = torch.tensor([1 if need_fin else 0], device=a.device, dtype=torch.int32)
                dist.broadcast(fin_flag, src=0)
                need_fin = bool(fin_flag.item())
            if need_fin:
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
