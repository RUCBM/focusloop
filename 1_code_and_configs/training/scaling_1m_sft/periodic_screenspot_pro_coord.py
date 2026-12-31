#!/usr/bin/env python3
"""Synchronous ScreenSpot-Pro evaluation for Qwen3-VL Standard Coordinate SFT.

Evaluates all 1,581 ScreenSpot-Pro examples in parallel across all DDP ranks under:
  1. official_resize (5.76 MP, min_pixels=3136, max_pixels=5720064 — exact image match with FocusLoop)
  2. qwen_native     (smart_resize min=1024, max=99999999 — exact match with Qwen3-VL baseline table)
"""
from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

from eval_screenspot_pro_gui_actor import point_hit, summarize
from experiment_policy import official_resize_image


QWEN3_SYSTEM = """You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call. If you are not sure about where to click, guess a most likely one.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\\n* The screen's resolution is 1000x1000.\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. \\n* You can only use the left_click action to interact with the computer.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\\n* `left_click`: Click the left mouse button with coordinate (x, y).", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=left_click`.", "type": "array"}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


def smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 1024, max_pixels: int = 99999999):
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def parse_qwen3_coord(text: str):
    try:
        body = text.split("<tool_call>")[-1].split("</tool_call>")[0]
        c = json.loads(body.strip())["arguments"]["coordinate"]
        return [float(c[0]) / 1000.0, float(c[1]) / 1000.0], True
    except Exception:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text)
        if len(nums) >= 2:
            return [float(nums[-2]) / 1000.0, float(nums[-1]) / 1000.0], False
        return [0.0, 0.0], False


def load_sspro_rows(data_root: Path) -> list[dict]:
    ann_dir = Path(data_root) / "annotations"
    all_json = ann_dir / "all.json"
    if all_json.is_file():
        raw = json.loads(all_json.read_text(encoding="utf-8-sig"))
    else:
        raw = []
        for fn in sorted(ann_dir.glob("*.json")):
            stem = fn.stem
            items = json.loads(fn.read_text(encoding="utf-8"))
            for it in items:
                it.setdefault("group", stem.split("_")[0] if "_" in stem else stem)
            raw.extend(items)
    rows = []
    for idx, r in enumerate(raw):
        w, h = r["img_size"]
        x1, y1, x2, y2 = r["bbox"]
        rows.append(
            dict(
                index=idx,
                img_filename=r["img_filename"],
                instruction=r["instruction"],
                bbox_norm=[x1 / w, y1 / h, x2 / w, y2 / h],
                ui_type=r.get("ui_type", "unknown"),
                group=r.get("group", "unknown"),
                platform=r.get("platform", "unknown"),
                application=r.get("application", "unknown"),
            )
        )
    return rows


def _run_protocol(accelerator, unwrapped, processor, data_root: Path, rows: list[dict], protocol: str):
    rank = accelerator.process_index
    world = accelerator.num_processes
    orig_size = dict(processor.image_processor.size)
    if protocol == "official_resize":
        processor.image_processor.size = {"shortest_edge": 3136, "longest_edge": 5720064}
    else:
        processor.image_processor.size = {"shortest_edge": 1024, "longest_edge": 99999999}

    local_recs = []
    my_rows = rows[rank::world]
    with torch.inference_mode():
        for r in my_rows:
            img_path = data_root / "images" / r["img_filename"]
            with Image.open(img_path) as handle:
                img = handle.convert("RGB")
            if protocol == "official_resize":
                img = official_resize_image(img)
            else:
                rh, rw = smart_resize(img.height, img.width, 32, 1024, 99999999)
                img = img.resize((rw, rh))

            msgs = [
                {"role": "system", "content": [{"type": "text", "text": QWEN3_SYSTEM}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["instruction"]}]},
            ]
            prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[prompt], images=[img], return_tensors="pt")
            inputs = {k: (v.to(accelerator.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            with accelerator.autocast():
                out = unwrapped.generate(**inputs, do_sample=False, max_new_tokens=64, use_cache=True)
            gen_ids = out[0, inputs["input_ids"].shape[1] :]
            gen_text = processor.decode(gen_ids, skip_special_tokens=False)
            pt, strict_ok = parse_qwen3_coord(gen_text)
            hit = point_hit(pt, r["bbox_norm"])
            local_recs.append(
                dict(
                    index=r["index"],
                    point=pt,
                    bbox=r["bbox_norm"],
                    point_in_bbox=hit,
                    strict_json=strict_ok,
                    raw_output=gen_text,
                    ui_type=r["ui_type"],
                    group=r["group"],
                    platform=r["platform"],
                    application=r["application"],
                )
            )

    processor.image_processor.size = orig_size
    gathered = [None for _ in range(world)] if accelerator.is_main_process else None
    dist.gather_object(local_recs, gathered, dst=0)
    if accelerator.is_main_process:
        recs = sorted([x for sub in gathered for x in sub], key=lambda x: x["index"])
        assert [x["index"] for x in recs] == list(range(len(rows)))
        return recs, summarize(recs)
    return None, None


def evaluate_screenspot_pro_coord(accelerator, model, processor, data_root, output_dir, step: int):
    data_root = Path(data_root)
    output_dir = Path(output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    unwrapped = accelerator.unwrap_model(model)
    was_training = unwrapped.training
    unwrapped.eval()
    old_cache = unwrapped.config.use_cache
    unwrapped.config.use_cache = True

    rows = load_sspro_rows(data_root)
    recs_off, met_off = _run_protocol(accelerator, unwrapped, processor, data_root, rows, "official_resize")
    recs_nat, met_nat = _run_protocol(accelerator, unwrapped, processor, data_root, rows, "qwen_native")

    values = {}
    if accelerator.is_main_process:
        (output_dir / "predictions_official_resize.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs_off), encoding="utf-8"
        )
        (output_dir / "predictions_qwen_native.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs_nat), encoding="utf-8"
        )
        summary = dict(
            training_step=step,
            metrics_official_resize=met_off,
            metrics_qwen_native=met_nat,
        )
        (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (output_dir / "COMPLETE").write_text(f"All {len(rows)} clicks evaluated at step {step}.\n", encoding="utf-8")

        values["screenspot_pro_official_resize/click_accuracy"] = met_off["overall"]["point_in_bbox"]
        values["screenspot_pro_official_resize/hits"] = met_off["overall"]["hits"]
        for ui, res in met_off["ui_type"].items():
            values[f"screenspot_pro_official_resize/{ui}_click_accuracy"] = res["point_in_bbox"]

        values["screenspot_pro_qwen_native/click_accuracy"] = met_nat["overall"]["point_in_bbox"]
        values["screenspot_pro_qwen_native/hits"] = met_nat["overall"]["hits"]
        for ui, res in met_nat["ui_type"].items():
            values[f"screenspot_pro_qwen_native/{ui}_click_accuracy"] = res["point_in_bbox"]

    unwrapped.config.use_cache = old_cache
    if was_training:
        unwrapped.train()
    accelerator.wait_for_everyone()
    if accelerator.device.type == "cuda":
        torch.cuda.empty_cache()
    return values
