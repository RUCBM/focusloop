#!/usr/bin/env python3
"""Sharded multi-worker 8-GPU multimodal general capability evaluation (MMMU val + MMStar) at temperature=0.7.

100% bit-for-bit identical batch formation, padding, prompts, generation config, RNG seeds, and grading
to run_mm_eval_8b_t07.py:
  do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0,
  max_new_tokens=4096, eos_token_id=[151645, 151643], seed = 20261224 + int(indices[0]).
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


def gpu_worker(
    worker_idx: int,
    gpu_id: int,
    model_path: str,
    proc_path: str,
    data_root: str,
    bench: str,
    task_q: mp.Queue,
    res_q: mp.Queue,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    if worker_idx >= 8:
        time.sleep(1.5 * (worker_idx // 8))
    import torch
    from datasets import load_from_disk
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(proc_path, local_files_only=True, padding_side="left")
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
        inputs = {
            k: v.to(device="cuda:0", dtype=model.dtype) if k == "pixel_values" else v.to("cuda:0")
            for k, v in inputs.items()
        }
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

        new_ids = gen[:, in_len:].cpu()
        decoded = tok.batch_decode(new_ids, skip_special_tokens=True)
        act_hits = [int(((r_ids >= 151669) & (r_ids <= 151672)).sum().item()) for r_ids in new_ids]
        gen_lens = [int((r_ids != tok.pad_token_id).sum().item()) for r_ids in new_ids]
        has_eos = [bool(((r_ids == 151645) | (r_ids == 151643)).any().item()) for r_ids in new_ids]
        del inputs, gen
        torch.cuda.empty_cache()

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


def build_canonical_mm_batches(total_n: int, bench: str) -> list[list[int]]:
    bs = 16 if bench == "mmstar" else 12
    all_idx = list(range(total_n))
    return [all_idx[i : i + bs] for i in range(0, total_n, bs)]


def summarize_mm_records(ordered: list[dict], key: str, label: str, bench: str, wall_sec: float) -> dict:
    total_n = len(ordered)
    hits = sum(int(r["correct"]) for r in ordered)
    return {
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
        "wall_sec": round(wall_sec, 1),
    }


def run_mm_shard(
    bench: str,
    key: str,
    label: str,
    model_path: str,
    proc_path: str,
    data_root: Path,
    out_dir: Path,
    shard_id: int,
    num_shards: int,
    num_gpus: int,
    workers_per_gpu: int,
):
    from datasets import load_from_disk

    ds = load_from_disk(str(data_root / ("mmstar" if bench == "mmstar" else "mmmu_val")))
    all_batches = build_canonical_mm_batches(len(ds), bench)
    shard_batches = all_batches[shard_id::num_shards]
    target_indices = {idx for b in shard_batches for idx in b}

    shard_p = out_dir / f"{key}_{bench}_shard{shard_id}of{num_shards}.jsonl"
    done_p = out_dir / f"{key}_{bench}_shard{shard_id}of{num_shards}.done.json"

    done_map: dict[int, dict] = {}
    if shard_p.is_file():
        for ln in shard_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_map[int(r["index"])] = r

    todo_batches = [b for b in shard_batches if not all(idx in done_map for idx in b)]
    t0 = time.monotonic()
    total_workers = num_gpus * workers_per_gpu
    print(
        f"[START {bench} shard {shard_id}/{num_shards}] {label} | "
        f"batches={len(todo_batches)}/{len(shard_batches)} | workers={total_workers} ({num_gpus}x{workers_per_gpu})",
        flush=True,
    )

    if todo_batches:
        ctx = mp.get_context("spawn")
        tq, rq = ctx.Queue(), ctx.Queue()
        for b in todo_batches:
            tq.put(b)
        for _ in range(total_workers):
            tq.put(None)

        procs = []
        for w in range(total_workers):
            gid = w % num_gpus
            p = ctx.Process(target=gpu_worker, args=(w, gid, model_path, proc_path, str(data_root), bench, tq, rq))
            procs.append(p)
            p.start()

        got = 0
        with open(shard_p, "a", encoding="utf-8") as cf:
            while got < len(todo_batches):
                try:
                    recs = rq.get(timeout=5.0)
                except queue.Empty:
                    bad = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
                    if bad:
                        for p in procs:
                            p.terminate()
                        raise RuntimeError(f"Worker died with {bad} on {key} {bench} shard {shard_id}")
                    continue
                got += 1
                for r in recs:
                    done_map[int(r["index"])] = r
                    cf.write(json.dumps(r, ensure_ascii=False) + "\n")
                cf.flush()
                if got % 5 == 0 or got == len(todo_batches):
                    sub = [done_map[i] for i in target_indices if i in done_map]
                    cur_acc = 100.0 * sum(r["correct"] for r in sub) / max(1, len(sub))
                    print(
                        f"  [{bench} s{shard_id}/{num_shards}] {key}: {len(sub)}/{len(target_indices)} "
                        f"({cur_acc:.2f}%) | batch {got}/{len(todo_batches)} | {time.monotonic()-t0:.1f}s",
                        flush=True,
                    )

        for p in procs:
            p.join()

    missing = sorted(target_indices - set(done_map.keys()))
    if missing:
        raise RuntimeError(f"Missing {len(missing)} indices on {key} {bench} shard {shard_id}: {missing[:5]}")

    wall = round(time.monotonic() - t0, 1)
    shard_recs = [done_map[i] for i in sorted(target_indices)]
    hits = sum(int(r["correct"]) for r in shard_recs)
    meta = {
        "key": key,
        "label": label,
        "bench": bench,
        "shard_id": shard_id,
        "num_shards": num_shards,
        "hits": hits,
        "count": len(shard_recs),
        "acc": round(100.0 * hits / len(shard_recs), 2),
        "wall_sec": wall,
    }
    done_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE {bench} shard {shard_id}/{num_shards}] {label}: {hits}/{len(shard_recs)} ({meta['acc']:.2f}%) in {wall}s", flush=True)


def merge_mm_shards(bench: str, key: str, label: str, data_root: Path, out_dir: Path, num_shards: int):
    from datasets import load_from_disk

    ds = load_from_disk(str(data_root / ("mmstar" if bench == "mmstar" else "mmmu_val")))
    total_n = len(ds)
    done_map: dict[int, dict] = {}
    max_wall = 0.0
    for s in range(num_shards):
        sp = out_dir / f"{key}_{bench}_shard{s}of{num_shards}.jsonl"
        dp = out_dir / f"{key}_{bench}_shard{s}of{num_shards}.done.json"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard file {sp}")
        if dp.is_file():
            max_wall = max(max_wall, float(json.loads(dp.read_text(encoding="utf-8")).get("wall_sec", 0.0)))
        for ln in sp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_map[int(r["index"])] = r
    if len(done_map) != total_n:
        raise RuntimeError(f"Expected {total_n} records for {key} {bench}, got {len(done_map)}")
    ordered = [done_map[i] for i in range(total_n)]
    final_p = out_dir / f"{key}_{bench}.jsonl"
    sum_p = out_dir / f"{key}_{bench}_summary.json"
    final_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")
    summary = summarize_mm_records(ordered, key, label, bench, max_wall)
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[MERGED {bench}] {label}: {summary['acc']:.2f}% ({summary['hits']}/{summary['total']})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=False, default="fl8b_q")
    ap.add_argument("--model-label", required=False, default="FocusLoop-8B (Q)")
    ap.add_argument("--model-path", required=False, default="")
    ap.add_argument("--proc-path", required=False, default="/scratch/qk_eval_8b/qwen3_vl_8b_proc")
    ap.add_argument("--data-root", type=Path, default=Path("/scratch/qk_eval_8b/datasets"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/qk_eval_8b/results_t07"))
    ap.add_argument("--benchmarks", default="mmmu,mmstar")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    assert grade_mmmu_open("MgS", "['$MgS$', 'MgS']")
    assert grade_mmmu_open("3.4286", "['24/7', '3.429']")
    assert extract_mc_choice("Answer: \\boxed{C}", "ABCD") == "C"
    if args.self_test_only:
        print("SELF_TEST_MM_SHARDED_OK", flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for bench in benches:
        if args.merge_only:
            merge_mm_shards(bench, args.model_key, args.model_label, args.data_root, args.out_dir, args.num_shards)
        else:
            run_mm_shard(
                bench,
                args.model_key,
                args.model_label,
                args.model_path,
                args.proc_path,
                args.data_root,
                args.out_dir,
                args.shard_id,
                args.num_shards,
                args.gpus,
                args.workers_per_gpu,
            )


if __name__ == "__main__":
    main()
