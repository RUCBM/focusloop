#!/usr/bin/env python3
"""Controlled Data-Scaling SFT for Qwen3-VL Standard Coordinate Generation.

Matches train_highres_ddp16.py (FocusLoop Stage-2 Full) in EVERY training aspect:
  - Identical nested SQLite subsets & LengthGroupedSampler(seed=42 + ep) sample order
  - Identical 5.76 MP image processor budget (shortest_edge=3136, longest_edge=5720064)
  - Identical multi-turn conversation packing (~12 grounding turns sharing 1 image forward)
  - Identical fp32 master weights + bf16 autocast, ZeRO-1 AdamW (lr=3e-6, betas=(0.9,0.999), wd=0.0)
  - Identical 3% linear warmup + cosine decay, effective_batch=32, clip_grad_norm=1.0
  - Trains Qwen3-VL's native [0, 1000] <tool_call> coordinate format with standard LM cross-entropy
"""
from __future__ import annotations

import argparse
import functools
import io
import json
import math
import os
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    get_constant_schedule,
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
)
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.trainer_pt_utils import LengthGroupedSampler

from official_conversation_data import OfficialConversations
from periodic_screenspot_pro_coord import QWEN3_SYSTEM, evaluate_screenspot_pro_coord


class Qwen3VLMaskedCESFT(Qwen3VLForConditionalGeneration):
    """Identical next-token CE on valid label positions without allocating prompt/image vocabulary logits."""

    @functools.wraps(Qwen3VLForConditionalGeneration.forward)
    def forward(self, *args, loss_only: bool = False, **kwargs):
        if not loss_only or kwargs.get("labels") is None:
            return super().forward(*args, **kwargs)
        labels = kwargs.pop("labels")
        outputs = self.model(*args, **kwargs)
        hidden = outputs.last_hidden_state
        shifted = labels[:, 1:]
        valid = shifted != -100
        assert valid.any()
        supervised = hidden[:, :-1][valid]
        loss = F.cross_entropy(self.lm_head(supervised).float(), shifted[valid])
        return CausalLMOutputWithPast(loss=loss)


class CoordConversationCollator:
    """Packs multi-turn grounding conversations using Qwen3-VL's native [0, 1000] <tool_call> format."""

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.asst_prefix = self.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        sys_msgs = [{"role": "system", "content": [{"type": "text", "text": QWEN3_SYSTEM}]}]
        sys_str = self.processor.apply_chat_template(sys_msgs, tokenize=False, add_generation_prompt=False)
        self.sys_ids = self.tokenizer.encode(sys_str, add_special_tokens=False)

    def __call__(self, rows):
        all_ids, all_labels, all_pixels, all_grids, all_boxes = [], [], [], [], []
        for row in rows:
            source = io.BytesIO(row["image_bytes"]) if "image_bytes" in row else row["image"]
            with Image.open(source) as handle:
                image = handle.convert("RGB")
            conv = row["conversations"]
            assert conv[0]["from"] == "human" and conv[0]["value"].count("<image>") == 1
            assert sum(x["value"].count("<image>") for x in conv) == 1

            ids = list(self.sys_ids)
            labels = [-100] * len(ids)
            boxes = []
            pixels = grid = None

            for turn in conv:
                if turn["from"] == "human":
                    txt = turn["value"].replace("<image>", "").strip()
                    if "<image>" in turn["value"]:
                        # Encode with dummy system prefix so chat_template never injects default system prompt, then slice off dummy prefix
                        dummy_sys = [{"role": "system", "content": [{"type": "text", "text": "S"}]}]
                        dummy_ids = self.tokenizer.encode(
                            self.processor.apply_chat_template(dummy_sys, tokenize=False, add_generation_prompt=False),
                            add_special_tokens=False,
                        )
                        u_msgs = dummy_sys + [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}]
                        u_text = self.processor.apply_chat_template(u_msgs, tokenize=False, add_generation_prompt=False)
                        encoded = self.processor(text=[u_text], images=[image], return_tensors="pt")
                        full_u_ids = encoded["input_ids"][0].tolist()
                        assert full_u_ids[: len(dummy_ids)] == dummy_ids
                        piece = full_u_ids[len(dummy_ids) :]
                        pixels, grid = encoded["pixel_values"], encoded["image_grid_thw"]
                    else:
                        u_raw = f"<|im_start|>user\n{txt}<|im_end|>\n"
                        piece = self.tokenizer.encode(u_raw, add_special_tokens=False)
                    ids.extend(piece)
                    labels.extend([-100] * len(piece))
                else:
                    assert turn["from"] == "gpt"
                    bx = turn["bbox_gt"]
                    ix = max(0, min(1000, int(round((bx[0] + bx[2]) * 0.5 * 1000.0))))
                    iy = max(0, min(1000, int(round((bx[1] + bx[3]) * 0.5 * 1000.0))))
                    body = (
                        '<tool_call>\n'
                        f'{{"name": "computer_use", "arguments": {{"action": "left_click", "coordinate": [{ix}, {iy}]}}}}\n'
                        '</tool_call>'
                    )
                    header_ids = list(self.asst_prefix)
                    target_ids = self.tokenizer.encode(body + "<|im_end|>", add_special_tokens=False)
                    nl_ids = self.tokenizer.encode("\n", add_special_tokens=False)
                    assert target_ids[-1] == self.im_end_id
                    ids.extend(header_ids + target_ids + nl_ids)
                    labels.extend([-100] * len(header_ids) + target_ids + [-100] * len(nl_ids))
                    boxes.append(bx)

            assert pixels is not None and grid is not None
            assert len(boxes) == row["actions"]
            all_ids.append(torch.tensor(ids, dtype=torch.long))
            all_labels.append(torch.tensor(labels, dtype=torch.long))
            all_pixels.append(pixels)
            all_grids.append(grid)
            all_boxes.append(boxes)

        input_ids = pad_sequence(all_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = pad_sequence(all_labels, batch_first=True, padding_value=-100)
        attention_mask = torch.zeros_like(input_ids)
        for i, seq in enumerate(all_ids):
            attention_mask[i, : len(seq)] = 1
        batch = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=torch.cat(all_pixels, dim=0),
            image_grid_thw=torch.cat(all_grids, dim=0),
            mm_token_type_ids=(input_ids == 151655).long(),
            labels=labels,
        )
        return dict(batch=batch, boxes=all_boxes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--effective-batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--lr-scheduler", choices=["cosine", "constant_with_warmup", "constant"], default="cosine")
    ap.add_argument("--screenspot-pro-root", default="")
    ap.add_argument("--skip-step0-eval", action="store_true")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--resume-step", type=int, default=0)
    ap.add_argument("--eval-on-resume", action="store_true")
    ap.add_argument("--eval-steps", default="", help="Comma-separated exact optimizer steps for intermediate ScreenSpot-Pro eval")
    ap.add_argument("--segment-bounds", default="", help="Comma-separated dataset index boundaries for nested prefix milestones")
    ap.add_argument("--smoke-updates", type=int, default=0)
    args = ap.parse_args()
    eval_steps_set = {int(x) for x in args.eval_steps.split(",") if x.strip()}

    world_est = int(os.environ.get("WORLD_SIZE", "1"))
    assert args.effective_batch % world_est == 0
    grad_accum = args.effective_batch // world_est

    a = Accelerator(
        gradient_accumulation_steps=grad_accum,
        mixed_precision="bf16",
        dataloader_config=DataLoaderConfiguration(even_batches=True),
        kwargs_handlers=[DistributedDataParallelKwargs(gradient_as_bucket_view=os.environ.get("DDP_BUCKET_VIEW", "0") == "1")],
    )
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(42)

    out = Path(args.output)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    processor.image_processor.size = dict(shortest_edge=3136, longest_edge=5720064)

    model = Qwen3VLMaskedCESFT.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
    model.config.architectures = ["Qwen3VLForConditionalGeneration"]
    model.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]

    dataset = OfficialConversations(args.data)
    total_examples = len(dataset)
    steps_per_epoch = math.ceil(total_examples / args.effective_batch)
    formal_updates = steps_per_epoch * args.epochs
    warmup_steps = math.ceil(formal_updates * 0.03)
    lengths = dataset.lengths

    if args.smoke_updates:
        indices = list(range(args.smoke_updates * args.effective_batch))
        dataset = Subset(dataset, indices)
        lengths = [lengths[i] for i in indices]

    collator = CoordConversationCollator(processor)

    if os.environ.get("ZERO_OPT", "0") == "1":
        from torch.distributed.optim import ZeroRedundancyOptimizer

        optimizer = ZeroRedundancyOptimizer(
            params,
            optimizer_class=torch.optim.AdamW,
            lr=args.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            foreach=False,
        )
    else:
        optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False)
    if args.lr_scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, formal_updates)
    elif args.lr_scheduler == "constant_with_warmup":
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)
    else:
        warmup_steps = 0
        scheduler = get_constant_schedule(optimizer)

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
        all_epoch_indices = all_epoch_indices[args.resume_step * args.effective_batch :]

    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=all_epoch_indices,
        collate_fn=collator,
        num_workers=2 if args.smoke_updates else 6,
        pin_memory=True,
    )

    if os.environ.get("ZERO_OPT", "0") == "1":
        model, optimizer, loader = a.prepare(model, optimizer, loader, device_placement=[True, False, True])
    else:
        model, optimizer, loader = a.prepare(model, optimizer, loader)
    raw = a.unwrap_model(model)

    step = 0
    if args.resume_step > 0 and not args.smoke_updates:
        for _ in range(args.resume_step):
            scheduler.step()
        step = args.resume_step
    config = dict(
        method="qwen3vl_standard_coord_sft",
        initialization=args.model,
        data=args.data,
        original_conversation_examples=total_examples,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        full_epoch_optimizer_steps=formal_updates,
        world_size=a.num_processes,
        batch_per_gpu=1,
        gradient_accumulation_steps=grad_accum,
        effective_batch=args.effective_batch,
        learning_rate=args.lr,
        lr_scheduler=args.lr_scheduler,
        warmup_steps=warmup_steps,
    )
    if a.is_main_process and not args.smoke_updates:
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    a.wait_for_everyone()

    def log(values):
        if a.is_main_process:
            record = dict(step=step, **values)
            print(json.dumps(record), flush=True)
            if not args.smoke_updates:
                with (out / "metrics.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")

    def save():
        a.wait_for_everyone()
        if a.is_main_process:
            ckpt_dir = out / "last"
            raw.save_pretrained(ckpt_dir)
            processor.save_pretrained(ckpt_dir)
            (ckpt_dir / "checkpoint_metadata.json").write_text(json.dumps(dict(training_step=step)) + "\n")
        a.wait_for_everyone()

    if (
        not args.smoke_updates
        and not args.skip_step0_eval
        and args.screenspot_pro_root
        and (Path(args.screenspot_pro_root) / "READY").is_file()
        and not (out / "screenspot_pro" / "step_000000_init" / "COMPLETE").is_file()
    ):
        m0 = evaluate_screenspot_pro_coord(a, model, processor, args.screenspot_pro_root, out / "screenspot_pro" / "step_000000_init", 0)
        log(m0)

    a.wait_for_everyone()
    if (
        step > 0
        and args.eval_on_resume
        and not args.smoke_updates
        and args.screenspot_pro_root
        and (Path(args.screenspot_pro_root) / "READY").is_file()
        and not (out / "screenspot_pro" / f"step_{step:06d}" / "COMPLETE").is_file()
    ):
        m_res = evaluate_screenspot_pro_coord(
            a, model, processor, args.screenspot_pro_root, out / "screenspot_pro" / f"step_{step:06d}", step
        )
        log(m_res)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    acc_loss = []

    for item in loader:
        with a.accumulate(model):
            with a.autocast():
                result = model(**item["batch"], loss_only=True, use_cache=False)
            assert torch.isfinite(result.loss), f"Non-finite loss at step {step}"
            acc_loss.append(result.loss.detach())
            a.backward(result.loss)
            del result
            norm = None
            if a.sync_gradients:
                norm = a.clip_grad_norm_(params, 1.0)
                assert torch.isfinite(norm), f"Non-finite grad norm at step {step}"
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if a.sync_gradients:
                scheduler.step()
                step += 1
                mean_loss = a.reduce(torch.stack(acc_loss).mean(), reduction="mean")
                acc_loss.clear()
                log(
                    {
                        "train/loss": mean_loss.item(),
                        "train/learning_rate": lr,
                        "train/grad_norm": norm.item(),
                    }
                )
                if args.smoke_updates and step >= args.smoke_updates:
                    break
                hit_milestone = step in eval_steps_set
                if not args.smoke_updates and (hit_milestone or (args.save_every > 0 and step % args.save_every == 0)):
                    save()
                    if hit_milestone and a.is_main_process:
                        ms_dir = out / "milestones" / f"step_{step:06d}"
                        ms_dir.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(out / "last", ms_dir, dirs_exist_ok=True)
                    a.wait_for_everyone()
                if (
                    not args.smoke_updates
                    and hit_milestone
                    and args.screenspot_pro_root
                    and (Path(args.screenspot_pro_root) / "READY").is_file()
                ):
                    m_step = evaluate_screenspot_pro_coord(
                        a, model, processor, args.screenspot_pro_root, out / "screenspot_pro" / f"step_{step:06d}", step
                    )
                    log(m_step)
                    model.train()

    if args.smoke_updates:
        if a.is_main_process:
            print(f"SMOKE_COORD_SFT_PASSED {args.smoke_updates} updates!", flush=True)
    else:
        save()
        if args.screenspot_pro_root and (Path(args.screenspot_pro_root) / "READY").is_file():
            eval_dir = out / "screenspot_pro" / f"step_{step:06d}_final"
            if not (eval_dir / "COMPLETE").is_file():
                metrics = evaluate_screenspot_pro_coord(a, model, processor, args.screenspot_pro_root, eval_dir, step)
                log(metrics)
        if a.is_main_process:
            (out / "COMPLETE").write_text(f"coord_sft complete at step {step}\n")
    a.wait_for_everyone()
    a.end_training()


if __name__ == "__main__":
    main()
