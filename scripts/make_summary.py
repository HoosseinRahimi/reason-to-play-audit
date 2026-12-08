#!/usr/bin/env python3
"""Write results/summary.json (and results/gate_records.jsonl) from the discovery-EMD tables the pipeline produced.

Reads results/rebuilt/discovery_emd.csv (episode table rebuilt from the raw gameplay traces) and
results/released/discovery_emd.csv (the authors' released episode table), both written by scripts/analyze.py with
the same code, and records the headline metric per agent: discovery EMD to humans (column EMD_PC_warm; lower is closer
to humans). The numbers the paper reports for the same quantity are copied from the paper (Table S0 / Sec. 3.1) into
"paper_reported" for comparison only. Deterministic: the same inputs give a byte-identical file.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAPER_REPORTED = {"DDQN": 3.07, "EfficientZero": 3.22, "EMPA": 0.49, "DeepSeek V4-Pro": 0.28, "DeepSeek V4-Flash": 0.65}


def read(path):
    with open(os.path.join(ROOT, path), newline="") as f:
        return {r["agent"]: float(r["EMD_PC_warm"]) for r in csv.DictReader(f)}


def main():
    rebuilt = read("results/rebuilt/discovery_emd.csv")
    released = read("results/released/discovery_emd.csv")
    agents = list(rebuilt)
    assert set(agents) == set(released), "the two tables name different agents"
    rows = []
    for arm, table in (("rebuilt", rebuilt), ("released", released)):
        for a in agents:
            rows.append({"arm": arm, "agent": a, "emd": round(table[a], 6)})
    summary = {
        "scores": ["emd"],
        "metric": "discovery EMD to humans, EMD_PC_warm (lower = closer to humans)",
        "arms": {"rebuilt": "episode table rebuilt from the raw gameplay traces (csbotos/reason-to-play@0c674c3)",
                 "released": "the authors' released retained-episode-table.csv, same analysis code"},
        "paper_reported": PAPER_REPORTED,
        "rows": rows,
    }
    with open(os.path.join(ROOT, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
        f.write("\n")
    with open(os.path.join(ROOT, "results", "gate_records.jsonl"), "w") as f:
        for r in rows:  # one record per (arm, agent); the agent is the run
            f.write(json.dumps({"arm": r["arm"], "seed": r["agent"], "emd": r["emd"]}, sort_keys=True) + "\n")
    print("wrote results/summary.json and results/gate_records.jsonl (%d rows)" % len(rows))


if __name__ == "__main__":
    sys.exit(main())
