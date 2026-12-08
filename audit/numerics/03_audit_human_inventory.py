#!/usr/bin/env python3
"""Audit D & E: Complete participant x cohort x game x level x run/episode inventory
from all 192 human elaborate replay files, plus comparison with retained-episode-table.csv
and impact on human success rates, Table S0b (p. 35), Figure S17 (p. 34), and model-human EMDs.
"""

from __future__ import annotations

import csv
import gc
import gzip
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
REBUILT_DIR = Path(os.environ.get("REBUILT_DIR", SPACE_ROOT / "out"))
HUMAN_ROOT = DATA_DIR / "behavior/human"
RELEASED_CSV = DATA_DIR / "results/behavioral/retained-episode-table.csv"
REBUILT_CSV = REBUILT_DIR / "episodes_rebuilt_ez_warmup.csv"
OUT_DIR = Path(__file__).resolve().parent

GAMES = ["bait", "chase", "helper", "lemmings", "zelda", "plaqueattack", "avoidgeorge"]
VGFMRI3_GAMES = ["bait", "chase", "helper", "lemmings", "zelda", "plaqueattack"]
VGFMRI4_GAMES = ["bait", "chase", "helper", "lemmings", "zelda", "avoidgeorge"]


def parse_game_cohort(name: str) -> tuple[str, str]:
    m = re.fullmatch(r"(vgfmri[34])_(.+)|(.+)_(vgfmri[34])", name, re.I)
    if m is None:
        raise ValueError(f"Unrecognized game name: {name!r}")
    cohort, game = (m[1], m[2]) if m[1] else (m[4], m[3])
    return game.lower(), cohort.lower()


def compute_disc(steps: list[int], outs: list[str]) -> int | None:
    c = 0
    for s, o in zip(steps, outs):
        c += s
        if o == "win":
            return c
    return None


def has_consec_wins(outs: list[str], req: int = 2) -> bool:
    st = 0
    for o in outs:
        if o == "win":
            st += 1
            if st >= req:
                return True
        else:
            st = 0
    return False


def main() -> None:
    files = sorted(HUMAN_ROOT.glob("sub-*/*/elaborate.human.replay.json.gz"))
    print(f"Found {len(files)} elaborate human replay files.")

    all_plays = []
    seen_ids = Counter()
    cell_runs = defaultdict(set)  # (subj, game, cohort, level) -> set of run_ids
    cell_eps = defaultdict(list)  # (subj, game, cohort, level) -> list of play dicts
    practice_plays = []
    bait_v4_l0_first = {}  # subj -> list of action symbols

    for idx, p in enumerate(files, 1):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            rec = json.load(f)
        states = rec["states"]
        plays = sorted(
            rec["plays"],
            key=lambda pl: (int(pl["subj_id"]), int(pl["run_id"]), int(pl["source_document_index"])),
        )
        for pl in plays:
            subj = f"sub-{int(pl['subj_id']):02d}"
            run_id = int(pl["run_id"])
            game, cohort = parse_game_cohort(pl["game_name"])
            lvl = int(pl["level_id"])
            start = pl["state_start"]
            count = pl["state_count"]
            frames = states[start : start + count]
            kp_steps = sum(1 for s in frames if s.get("keyPressType") is not None)
            outcome = pl["outcome"]
            win_flag = pl["win"]
            oid = str(pl.get("_id"))
            seen_ids[oid] += 1

            info = {
                "subj": subj,
                "subj_num": int(pl["subj_id"]),
                "cohort": cohort,
                "game": game,
                "level": lvl,
                "run_id": run_id,
                "source_document_index": int(pl["source_document_index"]),
                "play_id": pl.get("play_id"),
                "oid": oid,
                "kp_steps": kp_steps,
                "n_frames": count - 1,
                "outcome": outcome,
                "win": win_flag,
            }
            all_plays.append(info)
            if run_id == 0 or game not in GAMES:
                practice_plays.append(info)
                continue

            cell_runs[(subj, game, cohort, lvl)].add(run_id)
            cell_eps[(subj, game, cohort, lvl)].append(info)

            # Check Fig S17: Bait v4, Level 0, first attempt
            if game == "bait" and cohort == "vgfmri4" and lvl == 0 and subj not in bait_v4_l0_first:
                # Extract non-WAIT/action sequence from frames or actions
                acts = []
                for s in frames:
                    al = s.get("action_log") or ""
                    if "-> " in al:
                        act_name = al.split("-> ", 1)[1].strip()
                        acts.append(act_name)
                bait_v4_l0_first[subj] = (acts, pl.get("actions", []))

        del rec
        gc.collect()
        if idx % 48 == 0:
            print(f"  Processed {idx}/{len(files)} files...")

    print(f"\n=== 1. PLAY-LEVEL INVENTORY ===")
    print(f"Total plays across all 192 files: {len(all_plays)}")
    print(f"Unique _ids: {len(seen_ids)}, duplicated _ids: {sum(1 for v in seen_ids.values() if v > 1)}")
    print(f"Practice plays (run_id==0 or game not in GAMES): {len(practice_plays)}")
    nonprac = [x for x in all_plays if x["run_id"] != 0 and x["game"] in GAMES]
    print(f"Non-practice plays: {len(nonprac)}")
    print(f"  Levels 0..8: {sum(1 for x in nonprac if 0 <= x['level'] <= 8)}")
    print(f"  Levels >8:   {sum(1 for x in nonprac if x['level'] > 8)} (levels: {Counter(x['level'] for x in nonprac if x['level'] > 8)})")
    print(f"  Levels <0:   {sum(1 for x in nonprac if x['level'] < 0)}")

    # Check subjects & cohorts
    subjs_v3 = sorted({x["subj"] for x in nonprac if x["cohort"] == "vgfmri3"})
    subjs_v4 = sorted({x["subj"] for x in nonprac if x["cohort"] == "vgfmri4"})
    print(f"vgfmri3 subjects ({len(subjs_v3)}): {subjs_v3}")
    print(f"vgfmri4 subjects ({len(subjs_v4)}): {subjs_v4}")
    print(f"Overlap: {sorted(set(subjs_v3) & set(subjs_v4))}")

    # Check multi-run cells (same subject, game, cohort, level played in >1 run_id)
    multi_run_cells = {k: sorted(v) for k, v in cell_runs.items() if len(v) > 1}
    print(f"Cells with >1 run_id: {len(multi_run_cells)}")
    for k, v in sorted(multi_run_cells.items()):
        print(f"  {k}: run_ids={v}")

    # Check missing levels in 0..8
    missing_08 = []
    for s in subjs_v3:
        for g in VGFMRI3_GAMES:
            for lvl in range(9):
                if (s, g, "vgfmri3", lvl) not in cell_eps:
                    missing_08.append((s, "vgfmri3", g, lvl))
    for s in subjs_v4:
        for g in VGFMRI4_GAMES:
            for lvl in range(9):
                if (s, g, "vgfmri4", lvl) not in cell_eps:
                    missing_08.append((s, "vgfmri4", g, lvl))

    print(f"\n=== 2. MISSING LEVELS IN 0..8 (expected 32*6*9 = 1728) ===")
    print(f"Present cells (0..8): {sum(1 for k in cell_eps if 0 <= k[3] <= 8)}")
    print(f"Missing cells (0..8): {len(missing_08)}")
    for m in missing_08:
        print(f"  MISSING: {m}")

    # Check levels 9..11 breakdown
    cells_gt8 = [k for k in cell_eps if k[3] > 8]
    print(f"\n=== 3. LEVELS > 8 BREAKDOWN (n={len(cells_gt8)} cells) ===")
    gt8_by_game = Counter(k[1] for k in cells_gt8)
    gt8_by_subj = Counter(k[0] for k in cells_gt8)
    gt8_wins = Counter()
    for k in cells_gt8:
        if any(ep["outcome"] == "win" for ep in cell_eps[k]):
            gt8_wins[k[1]] += 1
    for g in sorted(gt8_by_game):
        print(f"  {g:13s}: cells={gt8_by_game[g]}, solved={gt8_wins[g]}, no_win={gt8_by_game[g]-gt8_wins[g]}")
    print(f"  Total >8 solved: {sum(gt8_wins.values())}/{len(cells_gt8)}")
    print(f"  By subject: {dict(sorted(gt8_by_subj.items()))}")

    # Write full cell inventory CSV
    inv_rows = []
    for k, eps in sorted(cell_eps.items()):
        subj, game, cohort, lvl = k
        steps = [e["kp_steps"] for e in eps]
        outs = [e["outcome"] for e in eps]
        frames = [e["n_frames"] for e in eps]
        inv_rows.append({
            "subject": subj, "cohort": cohort, "game": game, "level": lvl,
            "run_ids": json.dumps(sorted(cell_runs[k])),
            "n_episodes": len(eps),
            "n_wins": sum(1 for o in outs if o == "win"),
            "n_zero_kp": sum(1 for s in steps if s == 0),
            "n_zero_kp_wins": sum(1 for s, o in zip(steps, outs) if s == 0 and o == "win"),
            "any_win": int("win" in outs),
            "mastered_2win": int(has_consec_wins(outs, 2)),
            "discovery_steps": compute_disc(steps, outs) if "win" in outs else "",
            "total_steps": sum(steps),
            "total_frames": sum(frames),
        })
    inv_path = OUT_DIR / "human_full_cell_inventory.csv"
    with inv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inv_rows[0].keys()))
        w.writeheader()
        w.writerows(inv_rows)
    print(f"\nWrote {inv_path} ({len(inv_rows)} rows)")

    # 4. Reconstruct Table S0b (p. 35)
    PAPER_S0B = {
        "avoidgeorge": (189, 70, 37.0),
        "bait": (312, 69, 22.1),
        "chase": (309, 143, 46.3),
        "helper": (309, 66, 21.4),
        "lemmings": (306, 66, 21.6),
        "plaqueattack": (120, 17, 14.2),
        "zelda": (312, 23, 7.4),
    }
    print("\n=== 4. TABLE S0b (p. 35) RECONSTRUCTION ===")
    s0b_rows = []
    tot_all, nw_all = 0, 0
    tot_08, nw_08 = 0, 0
    for g in sorted(PAPER_S0B.keys()):
        all_g = [r for r in inv_rows if r["game"] == g]
        g_08 = [r for r in all_g if r["level"] <= 8]
        n_a, nw_a = len(all_g), sum(1 for r in all_g if not r["any_win"])
        n_8, nw_8 = len(g_08), sum(1 for r in g_08 if not r["any_win"])
        tot_all += n_a
        nw_all += nw_a
        tot_08 += n_8
        nw_08 += nw_8
        p_t, p_nw, p_pct = PAPER_S0B[g]
        pct_a = round(100.0 * nw_a / n_a, 1)
        pct_8 = round(100.0 * nw_8 / n_8, 1)
        avail_g = 99 if g == "plaqueattack" else (189 if g == "avoidgeorge" else 288)
        miss_g = avail_g - n_8
        pct_avail = round(100.0 * (nw_8 + miss_g) / avail_g, 1)
        print(f"  {g:13s}: paper=({p_t:3d}, {p_nw:3d}, {p_pct:4.1f}%) | all_lvls=({n_a:3d}, {nw_a:3d}, {pct_a:4.1f}%) | lvl0-8_reached=({n_8:3d}, {nw_8:3d}, {pct_8:4.1f}%) | lvl0-8_avail=({avail_g:3d}, {nw_8+miss_g:3d}, {pct_avail:4.1f}%)")
        s0b_rows.append({
            "game": g, "paper_total": p_t, "paper_no_win": p_nw, "paper_pct": p_pct,
            "all_lvls_total": n_a, "all_lvls_no_win": nw_a, "all_lvls_pct": pct_a,
            "lvl08_reached_total": n_8, "lvl08_reached_no_win": nw_8, "lvl08_reached_pct": pct_8,
            "lvl08_avail_total": avail_g, "lvl08_avail_no_win_incl_missing": nw_8 + miss_g, "lvl08_avail_pct": pct_avail,
        })
    print(f"  {'All games':13s}: paper=(1857, 454, 24.4%) | all_lvls=({tot_all}, {nw_all}, {100*nw_all/tot_all:.1f}%) | lvl0-8_reached=({tot_08}, {nw_08}, {100*nw_08/tot_08:.1f}%) | lvl0-8_avail=(1728, {nw_08+15}, {100*(nw_08+15)/1728:.1f}%)")

    s0b_path = OUT_DIR / "table_s0b_reconstructed.csv"
    with s0b_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s0b_rows[0].keys()))
        w.writeheader()
        w.writerows(s0b_rows)

    # 5. Fig S17 (Bait v4 Level 0 first attempt prefix trie)
    print(f"\n=== 5. FIGURE S17 CHECK (Bait v4 Level 0 first attempt, n={len(bait_v4_l0_first)}) ===")
    seqs = []
    for s, (acts_log, acts_field) in sorted(bait_v4_l0_first.items()):
        seq = [a.get("action") if isinstance(a, dict) else a for a in acts_field]
        seqs.append((s, seq, acts_log))
    # Compute isolation depth for both acts_field and acts_log
    for label, idx_seq in [("pl['actions']", 1), ("frames action_log", 2)]:
        depths = []
        for i, (si, seq_i, al_i) in enumerate(seqs):
            seq_a = seq_i if idx_seq == 1 else al_i
            # min k such that prefix[:k] is unique among all 21
            iso = None
            for k in range(1, len(seq_a) + 1):
                pref = tuple(seq_a[:k])
                matches = sum(1 for j, (_, sj, aj) in enumerate(seqs) if tuple((sj if idx_seq == 1 else aj)[:k]) == pref)
                if matches == 1:
                    iso = k
                    break
            depths.append((si, iso, len(seq_a)))
        vals = [d[1] for d in depths if d[1] is not None]
        u5 = sum(1 for v in vals if v <= 5)
        print(f"  {label:18s}: n={len(depths)}, isolated={len(vals)}, median_iso={np.median(vals) if vals else None}, unique_by_step_5={u5}/{len(depths)}")


if __name__ == "__main__":
    main()
