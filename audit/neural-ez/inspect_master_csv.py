#!/usr/bin/env python3
"""Stream-inspect master_encoding_data.csv in bounded memory."""

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
CSV_PATH = DATA_DIR / "results/neural/master_encoding_data.csv"
OUT_DIR = Path(__file__).resolve().parent


def main():
    sha = hashlib.sha256()
    with CSV_PATH.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    actual_sha = sha.hexdigest()
    print(f"CSV sha256: {actual_sha}")

    total_rows = 0
    nan_perf = 0
    nonfinite_perf = 0
    combo_counts = Counter()  # (model, variant, stream, band) -> row count
    combo_subjects = defaultdict(set)
    combo_layers = defaultdict(set)
    combo_nlayers = defaultdict(set)
    combo_rois = defaultdict(set)
    combo_sides = defaultdict(set)
    combo_parts = defaultdict(set)
    combo_cells = defaultdict(set)  # (model, variant, stream, band) -> set of (subject, layer_idx)
    family_backbone = set()

    usecols = [
        "model", "variant", "stream", "family", "backbone",
        "n_layers", "layer_idx", "layer_depth", "band",
        "ROI", "side", "subject", "partition", "performance", "n_voxels"
    ]
    for chunk in pd.read_csv(CSV_PATH, chunksize=200_000, low_memory=False):
        total_rows += len(chunk)
        perf = pd.to_numeric(chunk["performance"], errors="coerce")
        nan_perf += int(perf.isna().sum())
        nonfinite_perf += int((~pd.Series(perf).apply(lambda x: pd.notna(x) and abs(x) < 1e308)).sum())

        # Group within chunk to keep aggregation lightweight
        chunk["variant_s"] = chunk["variant"].fillna("<NA>").astype(str)
        chunk["stream_s"] = chunk["stream"].fillna("<NA>").astype(str)
        chunk["band_s"] = chunk["band"].fillna("<NA>").astype(str)
        chunk["nl_s"] = chunk["n_layers"].fillna(-1).astype(int)

        for (m, v, st, b), grp in chunk.groupby(["model", "variant_s", "stream_s", "band_s"], sort=False):
            key = (m, v, st, b)
            combo_counts[key] += len(grp)
            combo_subjects[key].update(grp["subject"].unique())
            combo_layers[key].update(grp["layer_idx"].unique().tolist())
            combo_nlayers[key].update(grp["nl_s"].unique().tolist())
            combo_rois[key].update(grp["ROI"].unique())
            combo_sides[key].update(grp["side"].unique())
            combo_parts[key].update(grp["partition"].unique().tolist())
            for s, l in grp[["subject", "layer_idx"]].drop_duplicates().itertuples(index=False, name=None):
                combo_cells[key].add((s, int(l)))

        for row in chunk[["model", "family", "backbone"]].drop_duplicates().itertuples(index=False, name=None):
            family_backbone.add(tuple("" if pd.isna(x) else str(x) for x in row))

    print(f"Total rows: {total_rows}, NaN perf: {nan_perf}, nonfinite perf: {nonfinite_perf}")
    print("\n=== (model, variant, stream, band) summary ===")
    summary = []
    for key in sorted(combo_counts):
        m, v, st, b = key
        subs = sorted(combo_subjects[key])
        layers = sorted(int(x) for x in combo_layers[key])
        nls = sorted(combo_nlayers[key])
        expected = len(subs) * len(layers)
        actual = len(combo_cells[key])
        missing_cells = []
        if actual != expected:
            for s in subs:
                for l in layers:
                    if (s, l) not in combo_cells[key]:
                        missing_cells.append((s, l))
        rec = {
            "model": m,
            "variant": v,
            "stream": st,
            "band": b,
            "rows": combo_counts[key],
            "n_subjects": len(subs),
            "subjects": subs,
            "n_layers_col": nls,
            "n_unique_layers": len(layers),
            "layers_min_max": [min(layers), max(layers)],
            "n_rois": len(combo_rois[key]),
            "sides": sorted(combo_sides[key]),
            "partitions": sorted(int(x) for x in combo_parts[key]),
            "expected_subj_layer_cells": expected,
            "actual_subj_layer_cells": actual,
            "missing_subj_layer_cells": missing_cells[:30],
            "missing_count": expected - actual,
        }
        summary.append(rec)
        print(
            f"  {m:22s} var={v:10s} st={st:5s} band={b:5s} | rows={rec['rows']:7d} | "
            f"subs={len(subs):2d} | layers={len(layers):2d} ({min(layers)}..{max(layers)}) | "
            f"nl={nls} | cells={actual}/{expected} (miss={rec['missing_count']})"
        )
        if missing_cells:
            print(f"    missing sample: {missing_cells[:15]}")

    out = {
        "sha256": actual_sha,
        "total_rows": total_rows,
        "nan_perf": nan_perf,
        "nonfinite_perf": nonfinite_perf,
        "family_backbone": sorted(list(x) for x in family_backbone),
        "combos": summary,
    }
    (OUT_DIR / "master_csv_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote {OUT_DIR / 'master_csv_summary.json'}")


if __name__ == "__main__":
    main()
