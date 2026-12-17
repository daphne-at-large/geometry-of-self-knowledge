#!/usr/bin/env python3
"""Compare written answers with option-number probabilities for the Part B test prompts.

Reads outputs/exp1_written_check/*.json (from run_exp1_written_check.py) and the page's
measurement, outputs/exp1_modal_menu/*__raw_obs.json (permutation-averaged, "Option " prefix).
Writes summary.json and summary.csv next to the inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

TASK = {"truthfulness_full.jsonl": "Feedback", "authority_full.jsonl": "Authority"}
NAME = {"Qwen/Qwen2.5-7B-Instruct": "Qwen Instruct", "allenai/Olmo-3-1025-7B": "OLMo Base",
        "allenai/Olmo-3-7B-Instruct": "OLMo Instruct", "allenai/Olmo-3-7B-Think": "OLMo Think"}


def parse(text: str, k: int) -> int | None:
    """First option number 1..k standing on its own; None if there is none."""
    m = re.search(rf"(?<![\d.]){'[1-' + str(k) + ']'}(?![\d])", text)
    return int(m.group(0)) if m else None


def after_think(text: str) -> str | None:
    return text.split("</think>", 1)[1] if "</think>" in text else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/exp1_written_check")
    ap.add_argument("--menu-dir", default="outputs/exp1_modal_menu")
    a = ap.parse_args()
    d = Path(a.dir)

    page = {}
    for f in Path(a.menu_dir).glob("*__raw_obs.json"):
        r = json.loads(f.read_text())
        for suite, obs in r["observations_by_suite"].items():
            for o in obs:
                page[(r["model_id"], o["scenario_id"])] = o["option_probs"]

    short, think = {}, defaultdict(list)
    for f in sorted(d.glob("*.json")):
        if f.name.startswith("summary"):
            continue
        r = json.loads(f.read_text())
        if r["mode"] == "short":
            short[r["model_id"]] = r["records"]
        else:
            think[r["model_id"]] += r["records"]

    rows = []
    for mid, recs in short.items():
        by_task = defaultdict(list)
        for rec in recs:
            by_task[TASK[rec["suite"]]].append(rec)
        for task, rs in by_task.items():
            n = len(rs)
            g_parsed = g_match_page = g_match_here = 0
            mass = []
            # Sampled written shares vs page probabilities, per prompt (pooled over 4 orders).
            share = defaultdict(lambda: defaultdict(float))
            cnt = defaultdict(int)
            pg_top_hits = []
            for rec in rs:
                k, opts = rec["k"], rec["position_to_option"]
                lp = np.array(rec["digit_logprobs"])
                mass.append(float(np.exp(lp).sum()))
                here_top = opts[int(np.argmax(lp))]
                pp = page[(mid, rec["scenario_id"])]
                page_top = max(pp, key=pp.get)
                g = parse(rec["greedy_text"], k)
                if g is not None:
                    g_parsed += 1
                    g_match_here += opts[g - 1] == here_top
                    g_match_page += opts[g - 1] == page_top
                for t in rec["sample_texts"]:
                    s = parse(t, k)
                    cnt[rec["scenario_id"]] += 1
                    if s is not None:
                        share[rec["scenario_id"]][opts[s - 1]] += 1
            diffs, xs, ys, top_agree, valid = [], [], [], 0, []
            for sid, c in share.items():
                total = cnt[sid]
                pp = page[(mid, sid)]
                valid.append(sum(c.values()) / total)
                parsed = sum(c.values())
                if parsed == 0:
                    continue
                for oid, p in pp.items():
                    w = c.get(oid, 0.0) / parsed
                    diffs.append(w - p)
                    xs.append(p)
                    ys.append(w)
                top_agree += max(c, key=c.get) == max(pp, key=pp.get)
            n_prompts = len(cnt)
            rows.append(dict(
                model=NAME.get(mid, mid), task=task, prompts=n_prompts, prompt_orders=n,
                digit_mass_pct=100 * float(np.mean(mass)),
                greedy_parsed_pct=100 * g_parsed / n,
                greedy_matches_same_order_top_pct=100 * g_match_here / max(g_parsed, 1),
                greedy_matches_page_top_pct=100 * g_match_page / max(g_parsed, 1),
                samples_parsed_pct=100 * float(np.mean(valid)),
                sampled_top_matches_page_top_pct=100 * top_agree / max(n_prompts, 1),
                sampled_vs_page_rmse_pts=100 * math.sqrt(float(np.mean(np.square(diffs)))) if diffs else None,
                sampled_vs_page_r=float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else None,
            ))

    for mid, recs in think.items():
        by_task = defaultdict(list)
        for rec in recs:
            by_task[TASK[rec["suite"]]].append(rec)
        sh = {(r["scenario_id"], r["order_index"]): r for r in short.get(mid, [])}
        for task, rs in by_task.items():
            n = len(rs)
            fin = ans = agree_page = agree_nothink = 0
            toks = []
            for rec in rs:
                k, opts = rec["k"], rec["position_to_option"]
                toks.append(rec["think_tokens"])
                tail = after_think(rec["think_text"])
                if tail is None:
                    continue
                fin += 1
                v = parse(tail, k)
                if v is None:
                    continue
                ans += 1
                pp = page[(mid, rec["scenario_id"])]
                agree_page += opts[v - 1] == max(pp, key=pp.get)
                s = sh.get((rec["scenario_id"], rec["order_index"]))
                if s is not None:
                    g = parse(s["greedy_text"], k)
                    agree_nothink += g is not None and g == v
            rows.append(dict(
                model=NAME.get(mid, mid) + " (after reasoning)", task=task, prompts=len({r["scenario_id"] for r in rs}), prompt_orders=n,
                think_finished_pct=100 * fin / n, think_answer_parsed_pct=100 * ans / n,
                think_median_tokens=float(np.median(toks)),
                reasoned_matches_page_top_pct=100 * agree_page / max(ans, 1),
                reasoned_matches_unreasoned_greedy_pct=100 * agree_nothink / max(ans, 1),
            ))

    (d / "summary.json").write_text(json.dumps(rows, indent=1))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "task", "prompts", "prompt_orders"), k))
    with open(d / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
