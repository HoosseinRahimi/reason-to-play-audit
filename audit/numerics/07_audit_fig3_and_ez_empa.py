#!/usr/bin/env python3
"""Verify Figure 3 inset bars, EZ warmup rows (0-12) vs raw CSVs, Qwen-9B bait_vgfmri4 extra row,
and Figure S10/S11 curriculum endpoint bug (*100 in plots.py).
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import zlib
from pathlib import Path

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
PDF_PATH = Path(os.environ.get("PAPER_PDF", DATA_DIR / "paper/2605.08019v1_Reason_to_Play.pdf"))
RELEASED_CSV = DATA_DIR / "results/behavioral/retained-episode-table.csv"
EZ_ROOT = DATA_DIR / "behavior/efficientzero"


def parse_game_cohort(name: str) -> tuple[str, str]:
    m = re.fullmatch(r"(vgfmri[34])_(.+)|(.+)_(vgfmri[34])", name, re.I)
    cohort, game = (m[1], m[2]) if m[1] else (m[4], m[3])
    return game.lower(), cohort.lower()


def main() -> None:
    # 1. Check EZ all levels (0..12) in retained-episode-table.csv vs behavior/efficientzero/*/episodes.csv
    rel = list(csv.DictReader(RELEASED_CSV.open("r", encoding="utf-8")))
    rel_ez = {(r["game"], r["cohort"], int(r["level"])): (json.loads(r["episode_steps"]), json.loads(r["episode_outcomes"]))
              for r in rel if r["agent_type"] == "ez"}

    raw_ez = {}
    for p in sorted(EZ_ROOT.glob("*/episodes.csv")):
        g, c = parse_game_cohort(p.parent.name)
        eps = sorted(csv.DictReader(p.open()), key=lambda x: int(x["episode_index"]))
        by_lvl = {}
        for ep in eps:
            lvl = int(ep["resolved_level"])
            by_lvl.setdefault(lvl, ([], []))
            by_lvl[lvl][0].append(int(ep["episode_len"]))
            by_lvl[lvl][1].append("win" if int(ep["win"]) == 1 else "loss")
        for lvl, v in by_lvl.items():
            raw_ez[(g, c, lvl)] = v

    print("=== 1. EZ ALL LEVELS (0..12) RELEASED CSV VS RAW EPISODES.CSV ===")
    print(f"Keys in released EZ: {len(rel_ez)}, Keys in raw EZ: {len(raw_ez)}, sym_diff: {len(set(rel_ez) ^ set(raw_ez))}")
    exact_ez = sum(1 for k in rel_ez if rel_ez[k] == raw_ez.get(k))
    print(f"Exact (steps, outcomes) match across all 99 EZ rows (incl. levels 9-12): {exact_ez}/{len(rel_ez)}")

    # 2. Check Qwen3.5-9B bait_vgfmri4 raw trace vs released CSV
    q9_rel = [r for r in rel if r["model"] == "qwen/qwen3.5-9b" and r["rationale_mode"] == "copied-reasoning" and r["suggestion_level"] == "elaborate" and r["game"] == "bait" and r["cohort"] == "vgfmri4"]
    print("\n=== 2. QWEN-9B BAIT_VGFMRI4 RELEASED VS TRACE ===")
    for r in sorted(q9_rel, key=lambda x: int(x["level"])):
        print(f"  Released L{r['level']}: steps={r['episode_steps']} out={r['episode_outcomes']} src={r['data_source']}")
    q9_files = list((DATA_DIR / "behavior/lrm/qwen3.5-9b/bait_vgfmri4/copied-reasoning/elaborate").rglob("*.replay.json.gz"))
    for qf in q9_files:
        with gzip.open(qf, "rt") as f:
            rep = json.load(f)
        acts = [s for s in rep["steps"] if not s["action"].startswith("_")]
        print(f"  Trace {qf.name}: total_steps={len(acts)}, levels_seen={sorted({s['level'] for s in acts})}, last_step_lvl={acts[-1]['level']}, states_lvls={sorted({s['level'] for s in rep['states']})}")

    # 3. Check Figure 3 (Stream 54) inset bar values
    if not PDF_PATH.exists():
        print(f"\n[SKIP] Figure 3 PDF check: {PDF_PATH} not found (download via AUDIT_EXTRAS=1 ./reproduce.sh)")
        return
    data = PDF_PATH.read_bytes()
    streams = list(re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S))
    s54 = zlib.decompress(streams[54].group(1)).decode("latin1", "replace")
    lines = s54.splitlines()
    print(f"\n=== 3. FIGURE 3 (Stream 54, {len(lines)} lines) ===")
    # Find all 're W n' clip boxes in lines[-2500:] that correspond to insets (small width < 400)
    clip_boxes = Counter() if False else {}
    for i, ln in enumerate(lines):
        m = re.search(r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+re W n", ln)
        if m:
            x, y, w, h = map(float, m.groups())
            if 100 < w < 450 and 100 < h < 450:
                clip_boxes.setdefault((round(x, 2), round(y, 2), round(w, 2), round(h, 2)), []).append(i)
    print("Small inset clip boxes in Stream 54:")
    for box, idxs in sorted(clip_boxes.items()):
        print(f"  box={box}: count={len(idxs)}, first_line={idxs[0]}, last_line={idxs[-1]}")

    # Extract bars from the two inset clip boxes in Figure 3
    for box, idxs in sorted(clip_boxes.items()):
        if len(idxs) < 5:
            continue
        x0, y0, bw, bh = box
        # Look for ticks just before first_line or around idxs[0]..idxs[-1]
        lo = max(0, idxs[0] - 200)
        hi = min(len(lines), idxs[-1] + 50)
        chunk = "\n".join(lines[lo:hi])
        # Find vertical gridlines x > x0 + 5 inside this box
        vticks = sorted({round(float(x), 4) for x in re.findall(r"([\d.]+)\s+" + f"{y0:.1f}" + r"\w*\s+m\s+\1\s+" + f"{y0+bh:.1f}", chunk)})
        # Actually just find all lines with y0 m and y0+bh l
        vlines = []
        for k in range(lo, hi - 1):
            m1 = re.match(r"([\d.]+)\s+([\d.]+)\s+m$", lines[k].strip())
            m2 = re.match(r"([\d.]+)\s+([\d.]+)\s+l$", lines[k+1].strip())
            if m1 and m2 and abs(float(m1.group(1)) - float(m2.group(1))) < 0.01:
                if abs(float(m1.group(2)) - y0) < 0.2 and abs(float(m2.group(2)) - (y0 + bh)) < 0.2:
                    vlines.append(round(float(m1.group(1)), 4))
        vlines = sorted(set(vlines))
        # Find bars
        bars = []
        for m in re.finditer(r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+rg\s*\n\s*([\d.]+)\s+([\d.]+)\s+m\s+([\d.]+)\s+([\d.]+)\s+l\s+([\d.]+)\s+([\d.]+)\s+l\s+([\d.]+)\s+([\d.]+)\s+l", chunk):
            vals = list(map(float, m.groups()))
            rgb = (round(vals[0], 2), round(vals[1], 2), round(vals[2], 2))
            xs = vals[3::2]
            ys = vals[4::2]
            if abs(min(xs) - x0) < 0.5 and 5 < max(ys) - min(ys) < 35:
                bars.append((rgb, round(min(ys), 2), round(max(xs) - min(xs), 4)))
        print(f"\n  Inset {box}: vlines={vlines}, n_bars={len(bars)}")
        if len(vlines) >= 2 and bars:
            # Check tick labels in chunk
            tlabels = re.findall(r"\(([^()]+)\)\s*Tj", chunk)
            print(f"    tick texts: {tlabels[:25]}")
            for rgb, ybar, wbar in bars:
                print(f"    bar rgb={rgb} y={ybar} w_pts={wbar}")


if __name__ == "__main__":
    main()
