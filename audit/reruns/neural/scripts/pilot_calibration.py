#!/usr/bin/env python3
"""Pilot calibration (sub-13 only, n_subjects=1): our A10G re-fit vs the released master_encoding_data.csv.
Reports per model/layer: MAE, mean offset (refit - released), OLS slope of refit on released (with intercept),
Pearson r, plus RMSE and MAE relative to the spread of released scores. Descriptive only: the 51 ROI-sides are
spatial units of ONE participant (same BOLD runs, same CV folds), NOT independent subjects -> no p-values."""
import numpy as np, pandas as pd
from pathlib import Path
R = Path.home() / "work/rtp-repro/audit2/refit"
pilot = pd.read_csv(R / "results/pilot_roi.csv")
master = pd.read_csv(R / "data/master_subset.csv", low_memory=False)
master = master[master.subject == "sub-13"]
match = {("ez", 3): 3, ("ez", 5): 5, ("ez", 8): 8}  # layer-index matched hooks (pilot_ez_hook_matching.csv)
rows = []
for band in ("main", "full"):
    p = pilot[pilot.band == band].groupby(["model", "layer_idx", "ROI", "side"], as_index=False).performance.mean()
    m = master[master.band == band].groupby(["model", "layer_idx", "ROI", "side"], as_index=False).performance.mean()
    for (model, lidx), g in p.groupby(["model", "layer_idx"]):
        if model.startswith("base_"): continue
        mm = m[(m.model == model) & (m.layer_idx == match.get((model, lidx), lidx))]
        d = g.merge(mm, on=["ROI", "side"], suffixes=("_refit", "_rel"))
        if d.empty: continue
        x, y = d.performance_rel.values, d.performance_refit.values
        slope, icpt = np.polyfit(x, y, 1)
        rows.append(dict(model=model, layer_idx=lidx, band=band, n_subjects=1, n_roi_sides=len(d),
                         mean_released=x.mean(), mean_refit=y.mean(), bias_refit_minus_released=(y - x).mean(),
                         MAE=np.abs(y - x).mean(), RMSE=np.sqrt(((y - x) ** 2).mean()),
                         sd_released_across_roi_sides=x.std(ddof=1), MAE_over_sd_released=np.abs(y - x).mean() / x.std(ddof=1),
                         ols_slope_refit_on_released=slope, ols_intercept=icpt, pearson_r=np.corrcoef(x, y)[0, 1]))
out = pd.DataFrame(rows).round(6)
out.to_csv("results/pilot_calibration.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.to_string(index=False))
