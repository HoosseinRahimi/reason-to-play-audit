#!/usr/bin/env python3
"""Audit E: Comprehensive sweep of quantitative claims in the paper (§3, Appendix B, C.2, C.4, C.5, C.6, C.8.3, Fig S4/S5/S10/S11/S16)."""

from __future__ import annotations

import csv
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", SPACE_ROOT / "out"))
RELEASED_CSV = DATA_DIR / "results/behavioral/retained-episode-table.csv"
REBUILT_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"
DDQN_JSON = DATA_DIR / "behavior/ddqn/episode-history.json"
V32_MINIMAL = DATA_DIR / "behavior/lrm/deepseek-v3.2/zelda_vgfmri4/copied-reasoning/minimal/seed-00"
OUT_DIR = Path(__file__).resolve().parent


def load_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["agent_type"] == "empa2":
                continue
            r["level"] = int(r["level"])
            r["steps"] = json.loads(r["episode_steps"])
            r["outs"] = json.loads(r["episode_outcomes"])
            rows.append(r)
    return rows


def has_consec(outs: list[str], n: int = 2) -> bool:
    s = 0
    for o in outs:
        if o == "win":
            s += 1
            if s >= n:
                return True
        else:
            s = 0
    return False


def main() -> None:
    rel = load_csv(RELEASED_CSV)
    reb = load_csv(REBUILT_CSV)

    # 1. Check Fig S4 and Fig S5 inset numbers (KM censored solve rates over 9 * instances)
    print("=== 1. FIGURE S4 & S5 INSET CHECK (plots.py KM FinalScoreAnnotator values) ===")
    for label, src in [("released", rel), ("rebuilt_warm", reb)]:
        grouped = defaultdict(list)
        for r in src:
            grouped[(r["agent_type"], r["model"], r["rationale_mode"], r["suggestion_level"], r["instance_id"], r["game"], r["cohort"])].append(r)
        obs_by_agent = defaultdict(lambda: [0, 0])  # [solved_obs, total_slots_9]
        for key, inst_rows in grouped.items():
            at, model, rm, sl, _, _, _ = key
            if at == "llm" and (rm, sl) != ("copied-reasoning", "elaborate"):
                continue
            by_lvl = {r["level"]: r for r in inst_rows if r["level"] <= 8}
            if at == "ez" and not by_lvl:
                # EZ avoidgeorge has no <=8; check how plots.py derive_survival handles it!
                # derive_survival loops level in range(9) for every group in df.groupby(group_keys), so avoidgeorge HAS 9 censored rows!
                obs_by_agent[model][1] += 9
                continue
            obs_by_agent[model][1] += 9
            for lvl in range(9):
                r = by_lvl.get(lvl)
                if r is None:
                    break
                if "win" in r["outs"]:
                    obs_by_agent[model][0] += 1
                if not has_consec(r["outs"], 2):
                    break
        print(f"-- {label} --")
        for m, (w, tot) in sorted(obs_by_agent.items(), key=lambda kv: kv[1][0] / kv[1][1]):
            print(f"  {m:28s}: {w:4d}/{tot:4d} = {100*w/tot:5.1f}% (round={round(100*w/tot)})")

    # 2. Check C.4 Action-Only per-(game, cohort) solve rates ("no model exceeds 50% on any game-cohort pair")
    print("\n=== 2. C.4 ACTION-ONLY PER-(GAME, COHORT) CHECK (Figure S16) ===")
    ao_max = []
    for r in reb:
        if r["agent_type"] == "llm" and r["rationale_mode"] == "action-only" and r["suggestion_level"] == "elaborate":
            pass
    ao_grouped = defaultdict(list)
    for r in reb:
        if r["agent_type"] == "llm" and r["rationale_mode"] == "action-only" and r["suggestion_level"] == "elaborate" and r["level"] <= 8:
            ao_grouped[(r["model"], r["game"], r["cohort"])].append(r)
    for (m, g, c), rows in sorted(ao_grouped.items()):
        solved = sum(1 for r in rows if "win" in r["outs"])
        pct = 100.0 * solved / 9.0
        if pct >= 44.0:
            ao_max.append((pct, solved, m, g, c))
    print(f"Action-only game-cohort pairs >= 44% (out of 96): {sorted(ao_max, reverse=True)}")
    print(f"Max action-only solve rate on any game-cohort: {max(x[0] for x in ao_max) if ao_max else 0:.1f}%")

    # Also check copied-reasoning >80% on bait and zelda claim (C.4 p.29)
    cr_grouped = defaultdict(list)
    for r in reb:
        if r["agent_type"] == "llm" and r["rationale_mode"] == "copied-reasoning" and r["suggestion_level"] == "elaborate" and r["level"] <= 8:
            cr_grouped[(r["model"], r["game"], r["cohort"])].append(r)
    gt80_bait_zelda = []
    for (m, g, c), rows in sorted(cr_grouped.items()):
        if g in ("bait", "zelda"):
            solved = sum(1 for r in rows if "win" in r["outs"])
            if solved / 9.0 > 0.8:
                gt80_bait_zelda.append((m, g, c, f"{solved}/9={100*solved/9:.1f}%"))
    print(f"Copied-reasoning >80% on bait/zelda: {len(gt80_bait_zelda)} pairs -> {gt80_bait_zelda[:6]}...")

    # 3. Check DDQN sweep IDs & runs in episode-history.json vs retained-episode-table.csv
    print("\n=== 3. DDQN EPISODE-HISTORY.JSON VS RELEASED CSV ===")
    ddqn_raw = json.loads(DDQN_JSON.read_text())
    runs = ddqn_raw["runs"] if isinstance(ddqn_raw, dict) else ddqn_raw
    sweeps = defaultdict(int)
    games_ddqn = defaultdict(int)
    tot_eps = 0
    for run in runs:
        sweeps[run.get("sweep_id") or run.get("data_source")] += 1
        games_ddqn[run["game_raw"]] += 1
        tot_eps += len(run["episodes"])
    print(f"DDQN runs: {len(runs)}, total episodes: {tot_eps}, games: {dict(sorted(games_ddqn.items()))}, keys={list(runs[0].keys())}")
    rel_ddqn = [r for r in rel if r["agent_type"] == "ddqn"]
    rel_ddqn_eps = sum(len(r["steps"]) for r in rel_ddqn)
    print(f"Released DDQN rows: {len(rel_ddqn)}, instances: {len({(r['instance_id'], r['game'], r['cohort']) for r in rel_ddqn})}, total episodes: {rel_ddqn_eps}")

    # 4. Check C.5 V3.2 minimal Zelda trace
    print("\n=== 4. C.5 V3.2 MINIMAL ZELDA TRACE CHECK ===")
    min_files = list((DATA_DIR / "behavior/lrm/deepseek-v3.2").rglob("*minimal*.replay.json.gz"))
    for mf in min_files:
        with gzip.open(mf, "rt", encoding="utf-8") as f:
            rep = json.load(f)
        acts = [s for s in rep["steps"] if not s["action"].startswith("_")]
        r0 = acts[0].get("reasoning") or acts[0].get("rationale") or ""
        print(f"  File: {mf}, game={rep['game']}, total_steps={len(acts)}, step0 keys={list(acts[0].keys())}, step0 reasoning len={len(r0)}")
        for idx_check in [0, 1, 17, 33, 34, 71]:
            if idx_check < len(acts):
                a = acts[idx_check]
                txt = (a.get("reasoning") or a.get("rationale") or "")[:120].replace("\n", " ")
                print(f"    step {idx_check}: lvl={a['level']} att={a['attempt']} act={a['action']} won={a.get('won')} lose={a.get('lose')} len={len(a.get('reasoning') or a.get('rationale') or '')} | {txt!r}")


if __name__ == "__main__":
    main()
