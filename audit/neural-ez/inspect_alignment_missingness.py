#!/usr/bin/env python3
"""Audit all 592 .alignment.json files under data2/neural/ for missing/zero-filled intervals."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
NEURAL_DIR = DATA_DIR / "neural"
OUT_DIR = Path(__file__).resolve().parent


def parse_model_label(path: Path):
    rel = path.relative_to(NEURAL_DIR)
    parts = rel.parts
    subj = parts[0]
    if parts[1] == "bold.npz.alignment.json":
        return subj, "bold", "bold", "bold"
    if parts[1] == "nuisance.npz.alignment.json":
        return subj, "nuisance", "nuisance", "nuisance"
    if parts[1] == "model-features":
        if parts[2] == "ddqn.npz.alignment.json":
            return subj, "ddqn", "ddqn", "main"
        if parts[2] == "efficientzero.npz.alignment.json":
            return subj, "efficientzero", "ez", "main"
        if parts[2] == "empa":
            return subj, "empa", parts[3].replace(".npz.alignment.json", ""), "main"
        if parts[2] == "lrm":
            model = parts[3]
            cond = parts[4].replace(".npz.alignment.json", "")
            return subj, "lrm", model, cond
    return subj, "other", str(rel), ""


def main():
    files = sorted(NEURAL_DIR.rglob("*.alignment.json"))
    print(f"Found {len(files)} .alignment.json files")

    summary_rows = []
    interval_rows = []
    status_counts = Counter()

    for p in files:
        subj, family, model, cond = parse_model_label(p)
        doc = json.loads(p.read_text())
        schema = doc.get("schema")
        if schema == "reason-to-play/bold-samples":
            status_counts["bold-samples"] += 1
            continue

        cov = doc.get("feature_coverage", {})
        status = cov.get("status", "complete" if cov.get("complete") else "incomplete")
        status_counts[(family, status)] += 1

        retained = cov.get("retained_sample_count")
        miss_samples = cov.get("missing_feature_sample_count", 0)
        miss_plays = len(cov.get("missing_feature_play_ids", []))
        absent_games = cov.get("absent_game_files", [])

        summary_rows.append({
            "subject": subj,
            "family": family,
            "model": model,
            "condition": cond,
            "status": status,
            "retained_samples": retained,
            "missing_samples": miss_samples,
            "missing_plays": miss_plays,
            "absent_games": ",".join(absent_games),
            "missing_frac": (miss_samples / retained) if (retained and status != "unknown") else None,
        })

        for iv in cov.get("missing_feature_sample_intervals", []):
            interval_rows.append({
                "subject": subj,
                "family": family,
                "model": model,
                "condition": cond,
                "play_id": iv.get("play_id"),
                "game": iv.get("game"),
                "level": iv.get("level"),
                "sample_start": iv.get("sample_start"),
                "sample_stop": iv.get("sample_stop"),
                "n_samples": iv.get("sample_stop", 0) - iv.get("sample_start", 0),
            })

        # Also check per-layer coverage if present (EZ)
        if "feature_coverage_by_layer" in doc:
            for lname, lcov in doc["feature_coverage_by_layer"].items():
                if not lcov.get("complete", False) or lcov.get("missing_feature_sample_count", 0) > 0:
                    print(f"  NON-COMPLETE EZ LAYER: {subj} {lname}: {lcov}")

    print("Status counts:", dict(status_counts))
    sdf = pd.DataFrame(summary_rows)
    idf = pd.DataFrame(interval_rows)
    sdf.to_csv(OUT_DIR / "alignment_coverage_summary.csv", index=False)
    idf.to_csv(OUT_DIR / "alignment_missing_intervals.csv", index=False)

    print("\n=== Coverage by (family, model, condition, status) ===")
    grp = sdf.groupby(["family", "model", "condition", "status"], dropna=False).agg(
        n_archives=("subject", "count"),
        total_retained=("retained_samples", "sum"),
        total_missing_samples=("missing_samples", "sum"),
        total_missing_plays=("missing_plays", "sum"),
    ).reset_index()
    grp["missing_pct"] = 100 * grp["total_missing_samples"] / grp["total_retained"]
    print(grp.to_string(index=False))

    # LRM-only totals
    lrm = sdf[sdf["family"] == "lrm"]
    print(f"\nLRM total archives: {len(lrm)}, retained sample instances: {lrm['retained_samples'].sum()}, "
          f"missing sample instances: {lrm['missing_samples'].sum()}, missing play instances: {lrm['missing_plays'].sum()}")

    if len(idf):
        print("\n=== Missing intervals by model & condition ===")
        print(idf.groupby(["model", "condition"]).agg(
            n_subjects=("subject", "nunique"),
            n_plays=("play_id", "count"),
            n_samples=("n_samples", "sum"),
        ).to_string())

        print("\n=== Missing intervals by subject (top 15) ===")
        print(idf.groupby("subject").agg(
            n_archives=("model", "count"),
            n_play_instances=("play_id", "count"),
            n_sample_instances=("n_samples", "sum"),
        ).sort_values("n_sample_instances", ascending=False).head(15).to_string())

        print("\n=== Missing intervals by game (if recorded) ===")
        print(idf.groupby("game", dropna=False).agg(
            n_play_instances=("play_id", "count"),
            n_sample_instances=("n_samples", "sum"),
        ).to_string())

        print("\n=== Missing intervals by level (if recorded) ===")
        print(idf.groupby("level", dropna=False).agg(
            n_play_instances=("play_id", "count"),
            n_sample_instances=("n_samples", "sum"),
        ).to_string())


if __name__ == "__main__":
    main()
