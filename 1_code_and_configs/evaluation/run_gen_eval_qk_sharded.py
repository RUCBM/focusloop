#!/usr/bin/env python3
"""Sharded multi-worker 8-GPU text general capability evaluation (MATH-500 + MMLU-Pro) at temperature=0.7.

100% bit-for-bit identical batch formation, padding, prompts, generation config, RNG seeds, and grading
to run_gen_eval_8b_t07.py:
  do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0,
  max_new_tokens=4096, eos_token_id=[151645, 151643], seed = 20261224 + int(indices[0]).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import re
import signal
import time
from pathlib import Path

LETTERS = "ABCDEFGHIJ"
STEM_HEAVY = {"math", "physics", "chemistry", "engineering"}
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


def extract_math_answer(text: str, truncated: bool = False) -> str:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    if truncated:
        return ""
    m = re.findall(r"(?:Final Answer|final answer|The answer is)[:\s]*([^\n]+)", text)
    if m:
        ans = m[-1].strip().rstrip(".")
        return ans.strip("$").strip()
    return ""


def normalize_math_str(expr: str) -> str:
    if expr is None:
        return ""
    s = expr.strip()
    for delim in ("$$", "$", "\\[", "\\]", "\\(", "\\)"):
        if s.startswith(delim):
            s = s[len(delim) :].strip()
        if s.endswith(delim):
            s = s[: -len(delim)].strip()

    if "=" in s and not any(op in s for op in ("\\le", "\\ge", "<", ">", "\\neq")):
        parts = s.split("=")
        if len(parts[-1].strip()) > 0 and len(parts[0].strip()) <= 12:
            s = parts[-1].strip()

    for cmd in ("\\text", "\\mathrm", "\\mbox", "\\textbf", "\\textit"):
        while cmd + "{" in s:
            pos = s.find(cmd + "{")
            brace_start = pos + len(cmd)
            depth = 0
            end_pos = -1
            for k in range(brace_start, len(s)):
                if s[k] == "{":
                    depth += 1
                elif s[k] == "}":
                    depth -= 1
                    if depth == 0:
                        end_pos = k
                        break
            if end_pos == -1:
                break
            inner = s[brace_start + 1 : end_pos].strip()
            s = s[:pos] + inner + s[end_pos + 1 :]

    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\sqrt\s+([A-Za-z0-9])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac\s*([0-9])\s*([0-9])", r"\\frac{\1}{\2}", s)

    if not (s.startswith("(") or s.startswith("[") or "\\pmatrix" in s or "\\begin" in s):
        s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)

    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def latex_to_sympy_str(s: str) -> str:
    x = s.replace("\\pi", "(pi)").replace("\\infty", "oo")
    x = x.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    for _ in range(12):
        m_nroot = re.search(r"\\sqrt\[([^\[\]]+)\]\{([^{}]+)\}", x)
        if m_nroot:
            x = x[: m_nroot.start()] + f"(({m_nroot.group(2)})**(1/({m_nroot.group(1)})))" + x[m_nroot.end() :]
            continue
        m_sqrt = re.search(r"\\sqrt\{([^{}]+)\}", x)
        if m_sqrt:
            x = x[: m_sqrt.start()] + f"sqrt({m_sqrt.group(1)})" + x[m_sqrt.end() :]
            continue
        m_frac = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", x)
        if m_frac:
            x = x[: m_frac.start()] + f"(({m_frac.group(1)})/({m_frac.group(2)}))" + x[m_frac.end() :]
            continue
        break
    x = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", x)
    x = re.sub(r"\^([0-9A-Za-z])", r"**\1", x)
    x = re.sub(r"(\d)(\()", r"\1*\2", x)
    x = re.sub(r"(\d)(sqrt|pi|[a-zA-Z])", r"\1*\2", x)
    x = re.sub(r"(\))(\(|sqrt|pi|[0-9a-zA-Z])", r"\1*\2", x)
    return x


def _alarm_handler(signum, frame):
    raise TimeoutError()


def grade_math_pair(pred_raw: str, gt_raw: str) -> bool:
    p = normalize_math_str(pred_raw)
    g = normalize_math_str(gt_raw)
    if not p:
        return False
    if p == g:
        return True
    if "," not in p and "," not in g and p.strip("()") == g.strip("()"):
        return True
    if p.startswith("(") and p.endswith(")") and g.startswith("(") and g.endswith(")"):
        p_elems = p[1:-1].split(",")
        g_elems = g[1:-1].split(",")
        if len(p_elems) == len(g_elems) and len(p_elems) > 1:
            return all(grade_math_pair(pe, ge) for pe, ge in zip(p_elems, g_elems))
    try:
        import sympy as sp

        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(2)
        try:
            sp_p = sp.sympify(latex_to_sympy_str(p))
            sp_g = sp.sympify(latex_to_sympy_str(g))
            if sp.simplify(sp_p - sp_g) == 0:
                return True
            val_p = complex(sp_p.evalf())
            val_g = complex(sp_g.evalf())
            if abs(val_p - val_g) <= 1e-6 * max(1.0, abs(val_g)):
                return True
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    except Exception:
        pass
    return False


def extract_mmlu_pro_choice(text: str, truncated: bool = False) -> str:
    boxed = extract_last_boxed(text)
    if boxed is not None:
        b = re.sub(r"\\text\{([^{}]*)\}", r"\1", boxed).strip()
        b = b.strip("()[]{}$*.").strip()
        if len(b) == 1 and b.upper() in LETTERS:
            return b.upper()
        m0 = re.match(r"^\(?([A-J])\)?(?:[\s:.)]|$)", b)
        if m0:
            return m0.group(1)

    patterns = [
        r"(?:final answer|correct answer|the answer)\s*(?:is|:)?\s*\*{0,2}\(?([A-J])\)?\*{0,2}(?![a-zA-Z])",
        r"answer is\s*\*{0,2}\(?([A-J])\)?\*{0,2}(?![a-zA-Z])",
        r"Answer:\s*\*{0,2}\(?([A-J])\)?\*{0,2}(?![a-zA-Z])",
        r"\(([A-J])\)\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].upper()

    if truncated:
        return ""

    tail = text[-160:]
    m_last = re.findall(r"\(([A-J])\)|\b([A-J])\b", tail)
    if m_last:
        pair = m_last[-1]
        return (pair[0] or pair[1]).upper()
    return ""


def gpu_worker(
    worker_idx: int,
    gpu_id: int,
    model_path: str,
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
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda:0").eval()

    ds = load_from_disk(str(Path(data_root) / ("math500" if bench == "math500" else "mmlu_pro")))

    while True:
        try:
            indices = task_q.get(timeout=2.0)
        except queue.Empty:
            continue
        if indices is None:
            break

        prompts = []
        for idx in indices:
            row = ds[idx]
            if bench == "math500":
                user_msg = f"{row['problem']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
            else:
                opts = "\n".join(f"({LETTERS[j]}) {opt}" for j, opt in enumerate(row["options"]))
                user_msg = (
                    f"Question: {row['question']}\nOptions:\n{opts}\n"
                    f"Please think step by step and put the single final choice letter (A-J) inside \\boxed{{}}."
                )
            prompts.append(
                tok.apply_chat_template(
                    [{"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
        in_len = enc["input_ids"].shape[1]

        seed = 20261224 + int(indices[0])
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            gen = model.generate(
                **enc,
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
        texts = tok.batch_decode(new_ids, skip_special_tokens=True)
        act_hits = [int(((r_ids >= 151669) & (r_ids <= 151672)).sum().item()) for r_ids in new_ids]
        gen_lens = [int((r_ids != tok.pad_token_id).sum().item()) for r_ids in new_ids]
        has_eos = [bool(((r_ids == 151645) | (r_ids == 151643)).any().item()) for r_ids in new_ids]
        del enc, gen
        torch.cuda.empty_cache()

        records = []
        for idx, txt, ah, gl, eos_ok in zip(indices, texts, act_hits, gen_lens, has_eos):
            row = ds[idx]
            truncated = (not eos_ok) and (gl >= MAX_NEW_TOKENS)
            if bench == "math500":
                pred = extract_math_answer(txt, truncated=truncated)
                ok = grade_math_pair(pred, row["answer"])
                records.append(
                    {
                        "index": idx,
                        "unique_id": row["unique_id"],
                        "subject": row["subject"],
                        "level": row["level"],
                        "gt": row["answer"],
                        "pred": pred,
                        "correct": ok,
                        "gen_tokens": gl,
                        "truncated": truncated,
                        "special_act_hits": ah,
                        "response": txt,
                    }
                )
            else:
                pred = extract_mmlu_pro_choice(txt, truncated=truncated)
                gt = row["answer"].strip().upper()
                records.append(
                    {
                        "index": idx,
                        "question_id": row["question_id"],
                        "category": row["category"],
                        "gt": gt,
                        "pred": pred,
                        "correct": pred == gt,
                        "gen_tokens": gl,
                        "truncated": truncated,
                        "special_act_hits": ah,
                        "response": txt,
                    }
                )
        res_q.put(records)


def build_canonical_batches(ds, bench: str) -> list[list[int]]:
    all_idx = list(range(len(ds)))
    if bench == "math500":
        ordered = sorted(all_idx, key=lambda i: (int(ds[i]["level"]), len(ds[i]["problem"])))
        bs = 12
    else:
        ordered = sorted(
            all_idx,
            key=lambda i: (
                1 if ds[i]["category"] in STEM_HEAVY else 0,
                ds[i]["category"],
                len(ds[i]["question"]) + sum(len(o) for o in ds[i]["options"]),
            ),
        )
        bs = 16
    return [ordered[i : i + bs] for i in range(0, len(ordered), bs)]


def summarize_records(ordered: list[dict], key: str, label: str, bench: str, wall_sec: float) -> dict:
    total_n = len(ordered)
    hits = sum(int(r["correct"]) for r in ordered)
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
        "wall_sec": round(wall_sec, 1),
    }
    if bench == "mmlu_pro":
        by_cat = {}
        for r in ordered:
            by_cat.setdefault(r["category"], [0, 0])
            by_cat[r["category"]][0] += int(r["correct"])
            by_cat[r["category"]][1] += 1
        cat_acc = {c: round(100.0 * h / n, 2) for c, (h, n) in sorted(by_cat.items())}
        summary["macro_acc"] = round(sum(cat_acc.values()) / len(cat_acc), 2)
        summary["by_category"] = cat_acc
    return summary


def run_shard(
    bench: str,
    key: str,
    label: str,
    model_path: str,
    data_root: Path,
    out_dir: Path,
    shard_id: int,
    num_shards: int,
    num_gpus: int,
    workers_per_gpu: int,
):
    from datasets import load_from_disk

    ds = load_from_disk(str(data_root / ("math500" if bench == "math500" else "mmlu_pro")))
    all_batches = build_canonical_batches(ds, bench)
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
            p = ctx.Process(target=gpu_worker, args=(w, gid, model_path, str(data_root), bench, tq, rq))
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
                            p.kill()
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


def merge_shards(bench: str, key: str, label: str, data_root: Path, out_dir: Path, num_shards: int):
    from datasets import load_from_disk

    ds = load_from_disk(str(data_root / ("math500" if bench == "math500" else "mmlu_pro")))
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
    summary = summarize_records(ordered, key, label, bench, max_wall)
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[MERGED {bench}] {label}: {summary['acc']:.2f}% ({summary['hits']}/{summary['total']})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-key", required=False, default="fl8b_q")
    ap.add_argument("--model-label", required=False, default="FocusLoop-8B (Q)")
    ap.add_argument("--model-path", required=False, default="")
    ap.add_argument("--data-root", type=Path, default=Path("/scratch/qk_eval_8b/datasets"))
    ap.add_argument("--out-dir", type=Path, default=Path("/scratch/qk_eval_8b/results_t07"))
    ap.add_argument("--benchmarks", default="math500,mmlu_pro")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--workers-per-gpu", type=int, default=2)
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    assert grade_math_pair("\\left(3, \\frac{\\pi}{2}\\right)", "(3, \\frac{\\pi}{2})")
    assert extract_mmlu_pro_choice("Answer: \\boxed{(G)}") == "G"
    if args.self_test_only:
        print("SELF_TEST_GEN_SHARDED_OK", flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for bench in benches:
        if args.merge_only:
            merge_shards(bench, args.model_key, args.model_label, args.data_root, args.out_dir, args.num_shards)
        else:
            run_shard(
                bench,
                args.model_key,
                args.model_label,
                args.model_path,
                args.data_root,
                args.out_dir,
                args.shard_id,
                args.num_shards,
                args.gpus,
                args.workers_per_gpu,
            )


if __name__ == "__main__":
    main()
