"""Patched EfficientZero exporter (our code; upstream/ untouched).

upstream analysis.behavioral.baselines.efficientzero_rows drops rows with resolved_level
outside 0..8 ("Warmup levels are not human experimental levels"), so
`plots.py --include-ez-curriculum` (which sums level>8 rows) is a no-op on a table built by
the release exporter. This copy is identical except it keeps levels 9..12 (warmup).
usage: ez_warmup_rows.py DATA/behavior/efficientzero OUT.csv   (rows for ez, levels 0-12)
"""
import csv, sys, json
from pathlib import Path
from analysis.behavioral.episodes import FIELDS, game_identity
from analysis.behavioral.baselines import _row, _append, _win

def efficientzero_rows_with_warmup(root: Path):
    files = sorted(root.glob("*/episodes.csv")) + sorted(root.glob("*/self_play_episodes.csv"))
    out = []
    for path in files:
        with path.open(newline="") as s:
            episodes = sorted(csv.DictReader(s), key=lambda r: int(r["episode_index"]))
        grouped = {}
        for e in episodes:
            level = int(e["resolved_level"])
            row = grouped.setdefault(level, _row("ez", "EfficientZero", path.parent.name, "run0", level,
                                                 path.relative_to(root).as_posix()))
            _append(row, int(e["episode_len"]), _win(int(e["win"])))
        out.extend(grouped.values())
    return out

if __name__ == "__main__":
    rows = efficientzero_rows_with_warmup(Path(sys.argv[1]))
    with open(sys.argv[2], "w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=FIELDS); w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})
    print(f"Wrote {len(rows)} EZ rows (levels incl. warmup) to {sys.argv[2]}")
