#!/usr/bin/env python3
"""Build strictly nested, domain-stratified SQLite subsets for 100k, 200k, 400k, 800k, 1M actions."""
import json
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path("/scratch/gui_grounding/data_highres/sqlite")
OUT_ROOT = Path("/scratch/gui_grounding/scaling_exp/subsets")
BUDGETS = [
    ("100k",  100_000),
    ("200k",  200_000),
    ("400k",  400_000),
    ("800k",  800_000),
    ("1000k", 1_000_000),
]
SEED = 2026


def main():
    conn = sqlite3.connect(f"file:{SRC_DIR / 'train.sqlite'}?mode=ro", uri=True)
    rows = conn.execute("SELECT id, domain, member, conversation, actions, length FROM samples ORDER BY id").fetchall()
    conn.close()
    print(f"Loaded {len(rows)} images, total actions = {sum(r[4] for r in rows)}")

    by_dom = defaultdict(list)
    for r in rows:
        by_dom[r[1]].append(r)

    rng = random.Random(SEED)
    domains = sorted(by_dom.keys())
    for d in domains:
        rng.shuffle(by_dom[d])

    # Interleave domains smoothly so every prefix [0:K] preserves the exact global domain mix
    keyed = []
    for d in domains:
        n_d = len(by_dom[d])
        for i, r in enumerate(by_dom[d]):
            keyed.append(((i + 0.5) / n_d, d, r))
    keyed.sort(key=lambda x: (x[0], x[1]))
    ordered_rows = [x[2] for x in keyed]
    assert len(ordered_rows) == len(rows)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "source_sqlite": str(SRC_DIR / "train.sqlite"), "subsets": {}}
    prev_orig_ids = []

    for tag, target_actions in BUDGETS:
        selected = []
        cum_actions = 0
        for r in ordered_rows:
            if cum_actions >= target_actions:
                break
            selected.append(r)
            cum_actions += r[4]

        orig_ids = [r[0] for r in selected]
        if prev_orig_ids:
            assert orig_ids[: len(prev_orig_ids)] == prev_orig_ids, f"Strict nesting violated at {tag}!"
        prev_orig_ids = orig_ids

        sub_dir = OUT_ROOT / f"sqlite_{tag}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        db_path = sub_dir / "train.sqlite"
        if db_path.exists():
            db_path.unlink()

        out_conn = sqlite3.connect(str(db_path))
        out_conn.execute(
            "CREATE TABLE samples ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "domain TEXT NOT NULL, "
            "member TEXT NOT NULL, "
            "conversation TEXT NOT NULL, "
            "actions INTEGER NOT NULL, "
            "length INTEGER NOT NULL)"
        )
        out_conn.executemany(
            "INSERT INTO samples (domain, member, conversation, actions, length) VALUES (?, ?, ?, ?, ?)",
            [(r[1], r[2], r[3], r[4], r[5]) for r in selected],
        )
        out_conn.commit()

        n_check, min_id, max_id, sum_act = out_conn.execute(
            "SELECT COUNT(*), MIN(id), MAX(id), SUM(actions) FROM samples"
        ).fetchone()
        out_conn.close()
        assert n_check == len(selected) and min_id == 1 and max_id == len(selected) and sum_act == cum_actions

        dom_img_counts = defaultdict(int)
        dom_act_counts = defaultdict(int)
        for r in selected:
            dom_img_counts[r[1]] += 1
            dom_act_counts[r[1]] += r[4]

        meta = {
            "images": len(selected),
            "source_root": "/scratch/gui_grounding/data_highres/packed_raw",
            "domain_counts": dict(sorted(dom_img_counts.items())),
            "action_totals": dict(sorted(dom_act_counts.items())),
            "total_box_actions": cum_actions,
            "target_budget": target_actions,
            "seed": SEED,
            "skipped": 0,
        }
        (sub_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        (sub_dir / "COMPLETE").write_text("ok\n")
        (sub_dir / "orig_sample_ids.json").write_text(json.dumps(orig_ids))

        steps_1ep = (len(selected) + 31) // 32
        shares = {k: round(v / cum_actions * 100, 2) for k, v in sorted(dom_act_counts.items())}
        manifest["subsets"][tag] = {
            "target_actions": target_actions,
            "actual_actions": cum_actions,
            "images": len(selected),
            "steps_1ep_b32": steps_1ep,
            "domain_action_shares": shares,
        }
        print(f"[{tag}] images={len(selected):6d}, actions={cum_actions:9d}, steps(B32,1ep)={steps_1ep:4d}, shares={shares}")

    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("ALL 5 NESTED SUBSETS BUILT AND VERIFIED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
