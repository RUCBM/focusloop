#!/usr/bin/env python3
"""Unified 8-GPU multimodal general capability evaluation (MMMU val + MMStar) at temperature=0.7.

Follows Qwen3-VL-8B-Instruct official generation_config.json:
  do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0,
  max_new_tokens=4096, eos_token_id=[151645, 151643].
"""
from __future__ import annotations

import argparse
import ast
import json
import multiprocessing as mp
import os
import queue
import re
import time
from pathlib import Path

PROC_PATH = os.environ.get("FOCUSLOOP_PROC_PATH", "/scratch/mm_eval_8b/models/qwen3_vl_8b")

MODEL_SPECS = [
    ("qwen3_vl_8b", "Qwen3-VL-8B-Instruct"),
    ("gui_owl_8b", "GUI-Owl-1.5-8B"),
    ("indeed_ui_8b", "Indeed-UI-8B"),
    ("fl8b_hidden", "FocusLoop-8B (Hidden)"),
    ("fl8b_vattn", "FocusLoop-8B (V_attn)"),
    ("fl8b_vproj", "FocusLoop-8B (V)"),
]

LETTERS = "ABCDEFGHIJ"
MAX_NEW_TOKENS = 4096


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed")
    if idx < 0:
        idx = text.rfind("\\fbox")
    if idx < 0:
        return None
    i = idx
    while i < len(text) and text[i] != "{":
        i += 1
    if i >= len(text):
        return None
    depth = 0
    start = i + 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start:j].strip()
    return text[start:].strip()


def extract_mc_choice(text: str, valid_letters: str = "ABCDEFGHIJ", truncated: bool = False) -> str:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        b = re.sub(r"\\text\{([^{}]*)\}", r"\1", boxed).strip()
        b = b.strip("()[]{}$*.").strip()
        if len(b) == 1 and b.upper() in valid_letters:
            return b.upper()
        m0 = re.match(rf"^\(?([{valid_letters}])\)?(?:[\s:.,)]|$)", b, flags=re.IGNORECASE)
        if m0:
            return m0.group(1).upper()

    patterns = [
        rf"(?:final answer|correct answer|the answer|best option|correct option)\s*(?:is|:)?\s*\**\(?\s*([{valid_letters}])\s*\)?\**(?![a-zA-Z])",
        rf"Answer:\s*\**\(?\s*([{valid_letters}])\s*\)?\**(?![a-zA-Z])",
        rf"\(([{valid_letters}])\)\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    if truncated:
        return ""

    stripped = text.strip()
    m_head = re.match(rf"^\(?([{valid_letters}])\)?(?:[:.\s]|$)", stripped)
    if m_head and len(stripped) <= 40:
        return m_head.group(1).upper()

    tail = text[-160:]
    m_last = re.findall(rf"\(([{valid_letters}])\)|\b([{valid_letters}])\b", tail)
    if m_last:
        pair = m_last[-1]
        return (pair[0] or pair[1]).upper()
    return ""


def normalize_open_str(s: str) -> str:
    x = s.strip()
    for delim in ("$$", "$", "\\[", "\\]", "\\(", "\\)"):
        if x.startswith(delim):
            x = x[len(delim) :].strip()
        if x.endswith(delim):
            x = x[: -len(delim)].strip()
    for cmd in ("\\text", "\\mathrm", "\\mbox", "\\textbf"):
        x = re.sub(re.escape(cmd) + r"\{([^{}]*)\}", r"\1", x)
    x = x.replace("\\left", "").replace("\\right", "")
    x = x.replace("\\%", "").replace("%", "").replace("\\$", "").replace("$", "")
    x = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", x)
    return x.strip().rstrip(".")


def parse_float_maybe(s: str) -> float | None:
    x = normalize_open_str(s).replace(" ", "")
    m_frac = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", x)
    if m_frac and float(m_frac.group(2)) != 0:
        return float(m_frac.group(1)) / float(m_frac.group(2))
    m_lfrac = re.fullmatch(r"-?\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", x)
    if m_lfrac and float(m_lfrac.group(2)) != 0:
        sign = -1.0 if x.startswith("-") else 1.0
        return sign * float(m_lfrac.group(1)) / float(m_lfrac.group(2))
    try:
        return float(x)
    except Exception:
        return None


def extract_open_answer(text: str) -> str:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed.strip()
    m = re.findall(r"(?:Final Answer|final answer|The answer is|Answer)[:\s]*([^\n]+)", text)
    if m:
        return m[-1].strip().rstrip(".")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def grade_mmmu_open(pred_raw: str, gt_raw: str) -> bool:
    if not pred_raw:
        return False
    targets = [gt_raw]
    if isinstance(gt_raw, str) and gt_raw.strip().startswith("[") and gt_raw.strip().endswith("]"):
        try:
            parsed = ast.literal_eval(gt_raw)
            if isinstance(parsed, list) and parsed:
                targets = [str(t) for t in parsed]
        except Exception:
            pass

    p_norm = normalize_open_str(pred_raw)
    p_val = parse_float_maybe(p_norm)

    for tgt in targets:
        t_norm = normalize_open_str(str(tgt))
        if p_norm.lower() == t_norm.lower():
            return True
        t_val = parse_float_maybe(t_norm)
        if p_val is not None and t_val is not None:
            if "." in t_norm:
                dec = len(t_norm.split(".")[-1])
                if round(p_val, dec) == round(t_val, dec):
                    return True
            if abs(p_val - t_val) <= max(1e-3, 0.01 * abs(t_val)):
                return True
        else:
            if len(t_norm) >= 3 and re.search(rf"\b{re.escape(t_norm.lower())}\b", p_norm.lower()):
                return True
    return False


def build_mmstar_message(row: dict) -> tuple[list[dict], list]:
    img = row["image"].convert("RGB")
    q_txt = (
        f"{row['question']}\n"
        f"Please think step by step and put the single final choice letter (A, B, C, or D) inside \\boxed{{}}."
    )
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q_txt}]}], [img]


def build_mmmu_message(row: dict) -> tuple[list[dict], list]:
    img_map = {}
    for k in range(1, 8):
        im = row.get(f"image_{k}")
        if im is not None:
            img_map[k] = im.convert("RGB")

    q = str(row["question"])
    qtype = row["question_type"]
    if qtype == "multiple-choice":
        opts = ast.literal_eval(row["options"]) if isinstance(row["options"], str) else list(row["options"])
        opt_lines = "\n".join(f"({LETTERS[j]}) {opt}" for j, opt in enumerate(opts))
        valid_hi = LETTERS[max(0, len(opts) - 1)]
        full_txt = (
            f"Question: {q}\nOptions:\n{opt_lines}\n"
            f"Please think step by step and put the single final choice letter (A-{valid_hi}) inside \\boxed{{}}."
        )
    else:
        full_txt = (
            f"Question: {q}\n"
            f"Please think step by step and put your concise final answer (a single number, expression, or term) inside \\boxed{{}}."
        )

    parts = re.split(r"(<image\s+[1-7]>)", full_txt)
    content = []
    used_imgs = []
    referenced = set()
    for part in parts:
        m = re.fullmatch(r"<image\s+([1-7])>", part)
        if m:
            k = int(m.group(1))
            if k in img_map:
                content.append({"type": "image"})
                used_imgs.append(img_map[k])
                referenced.add(k)
        elif part:
            content.append({"type": "text", "text": part})

    prepend_content, prepend_imgs = [], []
    for k in sorted(img_map.keys()):
        if k not in referenced:
            prepend_content.append({"type": "image"})
            prepend_imgs.append(img_map[k])

    return [{"role": "user", "content": prepend_content + content}], prepend_imgs + used_imgs


def gpu_worker(gpu_id: int, model_path: str, data_root: str, bench: str, task_q: mp.Queue, res_q: mp.Queue):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    from datasets import load_from_disk
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(PROC_PATH, local_files_only=True, padding_side="left")
    tok = processor.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda:0").eval()

    ds = load_from_disk(str(Path(data_root) / ("mmstar" if bench == "mmstar" else "mmmu_val")))

    while True:
        try:
            indices = task_q.get(timeout=2.0)
        except queue.Empty:
            continue
        if indices is None:
            break

        texts_prompt = []
        flat_images = []
        rows_batch = []
        for idx in indices:
            row = ds[idx]
            msg, imgs = build_mmstar_message(row) if bench == "mmstar" else build_mmmu_message(row)
            rows_batch.append(row)
            texts_prompt.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            flat_images.extend(imgs)

        inputs = processor(
            text=texts_prompt,
            images=flat_images if flat_images else None,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(device="cuda:0", dtype=model.dtype) if k == "pixel_values" else v.to("cuda:0") for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]

        seed = 20261224 + int(indices[0])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            gen = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                repetition_penalty=1.0,
                eos_token_id=[151645, 151643],
                pad_token_id=tok.pad_token_id,
            )

        new_ids = gen[:, in_len:]
        decoded = tok.batch_decode(new_ids, skip_special_tokens=True)
        act_hits = [int(((r_ids >= 151669) & (r_ids <= 151672)).sum().item()) for r_ids in new_ids]
        gen_lens = [int((r_ids != tok.pad_token_id).sum().item()) for r_ids in new_ids]
        has_eos = [bool(((r_ids == 151645) | (r_ids == 151643)).any().item()) for r_ids in new_ids]

        records = []
        for idx, row, txt, ah, gl, eos_ok in zip(indices, rows_batch, decoded, act_hits, gen_lens, has_eos):
            truncated = (not eos_ok) and (gl >= MAX_NEW_TOKENS)
            if bench == "mmstar":
                pred = extract_mc_choice(txt, valid_letters="ABCD", truncated=truncated)
                gt = str(row["answer"]).strip().upper()
                ok = pred == gt
                records.append(
                    {
                        "index": idx,
                        "category": row["category"],
                        "l2_category": row["l2_category"],
                        "gt": gt,
                        "pred": pred,
                        "correct": ok,
                        "gen_tokens": gl,
                        "truncated": truncated,
                        "special_act_hits": ah,
                        "response": txt,
                    }
                )
            else:
                qtype = row["question_type"]
                gt = str(row["answer"]).strip()
                if qtype == "multiple-choice":
                    opts = ast.literal_eval(row["options"]) if isinstance(row["options"], str) else list(row["options"])
                    valid_l = LETTERS[: max(4, len(opts))]
                    pred = extract_mc_choice(txt, valid_letters=valid_l, truncated=truncated)
                    ok = pred == gt.upper()
                else:
                    pred = extract_open_answer(txt) if not truncated else (extract_last_boxed(txt) or "")
                    ok = grade_mmmu_open(pred, gt)
                records.append(
                    {
                        "index": idx,
                        "id": row["id"],
                        "question_type": qtype,
                        "subfield": row["subfield"],
                        "gt": gt,
                        "pred": pred,
                        "correct": ok,
                        "gen_tokens": gl,
                        "truncated": truncated,
                        "special_act_hits": ah,
                        "response": txt,
                    }
                )
        res_q.put(records)


def run_single_mm_bench(bench: str, key: str, label: str, model_path: str, data_root: Path, out_dir: Path, num_gpus: int = 8) -> dict:
    from datasets import load_from_disk

    ds = load_from_disk(str(data_root / ("mmstar" if bench == "mmstar" else "mmmu_val")))
    total_n = len(ds)

    final_p = out_dir / f"{key}_{bench}.jsonl"
    ckpt_p = out_dir / f"{key}_{bench}_ckpt.jsonl"
    sum_p = out_dir / f"{key}_{bench}_summary.json"

    done_map: dict[int, dict] = {}
    for p in (final_p, ckpt_p):
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    done_map[int(r["index"])] = r

    todo = [i for i in range(total_n) if i not in done_map]
    if not todo and sum_p.is_file():
        print(f"[SKIP {bench}] {label} already complete -> {sum_p}", flush=True)
        return json.loads(sum_p.read_text(encoding="utf-8"))

    bs = 16 if bench == "mmstar" else 12
    batches = [todo[i : i + bs] for i in range(0, len(todo), bs)]
    t0 = time.monotonic()
    print(f"[START {bench} t=0.7] {label:24s} | reused={len(done_map)}/{total_n} | todo={len(todo)} ({len(batches)} batches)", flush=True)

    if batches:
        ctx = mp.get_context("spawn")
        tq, rq = ctx.Queue(), ctx.Queue()
        for b in batches:
            tq.put(b)
        for _ in range(num_gpus):
            tq.put(None)

        procs = [ctx.Process(target=gpu_worker, args=(g, model_path, str(data_root), bench, tq, rq)) for g in range(num_gpus)]
        for p in procs:
            p.start()

        got = 0
        with open(ckpt_p, "a", encoding="utf-8") as cf:
            while got < len(batches):
                try:
                    recs = rq.get(timeout=5.0)
                except queue.Empty:
                    bad = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                    if bad:
                        for p in procs:
                            p.terminate()
                        raise RuntimeError(f"Worker died with {bad} on {key} {bench}")
                    continue
                got += 1
                for r in recs:
                    done_map[int(r["index"])] = r
                    cf.write(json.dumps(r, ensure_ascii=False) + "\n")
                if got % 15 == 0 or got == len(batches):
                    cf.flush()
                    cur_acc = 100.0 * sum(r["correct"] for r in done_map.values()) / len(done_map)
                    print(
                        f"  [{bench} prog] {key}: {len(done_map)}/{total_n} ({cur_acc:.2f}%) | batch {got}/{len(batches)} | {time.monotonic()-t0:.1f}s",
                        flush=True,
                    )

        for p in procs:
            p.join()

    ordered = [done_map[i] for i in range(total_n)]
    final_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")
    hits = sum(r["correct"] for r in ordered)

    summary = {
        "key": key,
        "label": label,
        "bench": bench,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "acc": round(100.0 * hits / total_n, 2),
        "hits": hits,
        "total": total_n,
        "truncated": sum(1 for r in ordered if r["truncated"]),
        "unparsed": sum(1 for r in ordered if not r["pred"]),
        "mean_gen_tokens": round(sum(r["gen_tokens"] for r in ordered) / total_n, 1),
        "special_act_hits": sum(r["special_act_hits"] for r in ordered),
        "wall_sec": round(time.monotonic() - t0, 1),
    }
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[DONE {bench} t=0.7] {label:24s}: {summary['acc']:6.2f}% ({hits}/{total_n}, trunc={summary['truncated']}, "
        f"mean_tok={summary['mean_gen_tokens']}) in {summary['wall_sec']}s",
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", type=Path, default=Path("/scratch/mm_eval_8b/models"))
    ap.add_argument("--data-root", type=Path, default=Path("/scratch/mm_eval_8b/datasets"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/mm_eval_8b/results_t07"))
    ap.add_argument("--benchmarks", default="mmmu,mmstar")
    ap.add_argument("--models", default="all")
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    assert grade_mmmu_open("MgS", "['$MgS$', 'MgS']")
    assert grade_mmmu_open("3.4286", "['24/7', '3.429']")
    assert extract_mc_choice("Answer: \\boxed{C}", "ABCD") == "C"
    if args.self_test_only:
        print("SELF_TEST_MM_T07_OK", flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    sel_keys = None if args.models == "all" else {k.strip() for k in args.models.split(",") if k.strip()}
    selected_models = [(k, lbl) for k, lbl in MODEL_SPECS if sel_keys is None or k in sel_keys]

    for bench in benches:
        bench_all = {}
        agg_file = args.out_dir / f"{bench}_all_summary.json"
        if agg_file.is_file():
            try:
                bench_all = json.loads(agg_file.read_text(encoding="utf-8"))
            except Exception:
                bench_all = {}
        for key, label in selected_models:
            mpath = str(args.model_root / key)
            bench_all[key] = run_single_mm_bench(bench, key, label, mpath, args.data_root, args.out_dir, num_gpus=args.gpus)
            agg_file.write_text(json.dumps(bench_all, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
