"""Merge chunk CSVs (human, LRM; sorted-file order) + baselines.csv (EZ, DDQN, EMPA from the CLI)
into out/episodes_rebuilt.csv, checking duplicate (instance, game, cohort, level) like the CLI does."""
import csv, sys
from pathlib import Path
csv.field_size_limit(10**9)
CH = Path("out/chunks")
rows = []; header = None
def read(p):
    global header
    with p.open(newline="") as s:
        r = csv.DictReader(s); header = header or r.fieldnames
        assert r.fieldnames == header, p
        return list(r)
H = sorted(CH.glob("H_*.csv")); L = sorted(CH.glob("L_*.csv"))
# sort exactly as the CLI would: human replay_paths sorted(glob sub-*/*/elaborate...), lrm sorted(rglob)
for p in H + L: rows += read(p)
rows += read(Path("out/baselines.csv"))
seen = set()
for r in rows:
    if r["owner"] == "model":
        k = (r["instance_id"], r["game"], r["cohort"], r["level"])
        if k in seen: raise SystemExit(f"Duplicate run/level: {k}")
        seen.add(k)
with open("out/episodes_rebuilt.csv", "w", newline="") as s:
    w = csv.DictWriter(s, fieldnames=header); w.writeheader(); w.writerows(rows)
print(f"merged {len(H)} human chunks + {len(L)} LRM chunks + baselines -> {len(rows)} rows")
