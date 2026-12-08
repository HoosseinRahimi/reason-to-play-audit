#!/usr/bin/env python3
"""From bootstrap draws (02_bootstrap.py) + point estimates: CIs, paired contrasts, finite-sample p, Holm, support counts.

p-value: for a paired difference d = metric(LRM) - metric(reference) (negative = LRM closer to humans), with n valid draws,
  p_one = (1 + #{draws on the opposite side of 0 from the point estimate}) / (n + 1)   (draw == 0 counts as opposite side)
  p_two = min(1, 2 * p_one).   Holm: step-down over the 8 LRMs of one (metric, reference) family.
Writes out/*.csv (see NOTES.md)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kendalltau
sys.path.insert(0, str(Path(__file__).parent)); import rtp_lib as L
HERE = Path(__file__).parent; OUT = HERE / "out"; CACHE = HERE / "cache"
pt = pd.read_csv(OUT / "point_estimates.csv").set_index("agent")
AUD = Path.home() / "work/rtp-repro/audit2/behavior-stats/out"


def load(scheme, B):
    import re
    parts = sorted([p for p in CACHE.glob("draws_*.npz") if re.fullmatch(rf"draws_{scheme}_\d+_\d+", p.stem)], key=lambda p: int(p.stem.split("_")[-2]))
    D, names, agents = [], None, None
    for p in parts:
        z = np.load(p); D.append(z["draws"]); names = list(z["names"]); agents = list(z["agents"])
    D = np.concatenate(D, axis=0)[:B]
    assert len(D) == B, (scheme, len(D), B)
    return D, agents, names


def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def contrast_table(D, agents, names, metrics, scheme, B):
    rows = []
    ai = {a: i for i, a in enumerate(agents)}
    for met in metrics:
        mi = names.index(met)
        for ref in L.REFS:
            fam = []
            for lrm in L.LRM_LABELS:
                d = D[:, ai[lrm], mi].astype(float) - D[:, ai[ref], mi].astype(float)
                d = d[~np.isnan(d)]
                n = len(d)
                diff = pt.loc[lrm, met] - pt.loc[ref, met]
                lo, hi = np.percentile(d, [2.5, 97.5])
                opp = (d >= 0).sum() if diff < 0 else (d <= 0).sum()
                p_one = (1 + opp) / (n + 1)
                p_two = min(1.0, 2 * p_one) if diff != 0 else 1.0
                p_min_side = min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (n + 1))
                fam.append(dict(scheme=scheme, B=B, metric=met, reference=ref, llm=lrm, ref_value=pt.loc[ref, met], llm_value=pt.loc[lrm, met],
                                diff=diff, ci_lo=lo, ci_hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0), n_valid_draws=n,
                                n_opposite=int(opp), p_raw=p_two, p_raw_minside=p_min_side,
                                boot_mean_diff=float(d.mean()), boot_se=float(d.std(ddof=1))))
            adj = holm([f["p_raw"] for f in fam])
            for f, a in zip(fam, adj):
                f["p_holm"] = a
                f["sig_holm_05"] = bool(a < 0.05)
                f["direction"] = "LRM closer" if f["diff"] < 0 else "reference closer"
                rows.append(f)
    return pd.DataFrame(rows)


def counts(C):
    g = C.groupby(["scheme", "B", "metric", "reference"])
    R = g.apply(lambda x: pd.Series(dict(
        n_lrm_closer_point=int((x["diff"] < 0).sum()),
        n_sig_holm_lrm_closer=int(((x.sig_holm_05) & (x["diff"] < 0)).sum()),
        n_sig_holm_ref_closer=int(((x.sig_holm_05) & (x["diff"] > 0)).sum()),
        n_ci_excludes0_lrm_closer=int(((x.ci_excludes_0) & (x["diff"] < 0)).sum()),
        n_ci_excludes0_ref_closer=int(((x.ci_excludes_0) & (x["diff"] > 0)).sum()),
        n_unadjusted_p05_lrm_closer=int(((x.p_raw < 0.05) & (x["diff"] < 0)).sum()),
        max_p_holm=float(x.p_holm.max()), min_p_raw=float(x.p_raw.min()),
        lrms_not_closer=";".join(x.loc[x["diff"] >= 0, "llm"]),
    )), include_groups=False).reset_index()
    return R


HEAD = ["EMD_PC", "EMD_cap_1125"]
GRID = ["EMD_PC", "EMD_PC_frames"]
for clock in L.CLOCKS:
    sfx = "" if clock == "native" else "_frames"
    for H in L.HS:
        GRID += [f"EMD_cap_{H}{sfx}", f"EMD_capexcl_{H}{sfx}", f"EMD_KM_{H}{sfx}", f"RMSTdiff_{H}{sfx}", f"Pdiff_{H}{sfx}"]

if __name__ == "__main__":
    allC = []
    # ---- primary scheme A, B=2000 and B=10000, full grid
    for B in (2000, 10000):
        D, agents, names = load("A", B)
        C = contrast_table(D, agents, names, GRID, "A", B)
        allC.append(C)
        if B == 10000:
            D10, ag10, nm10 = D, agents, names
    C = pd.concat(allC)
    C.to_csv(OUT / "contrasts_grid_schemeA.csv", index=False)
    counts(C).to_csv(OUT / "counts_grid_schemeA.csv", index=False)
    C[C.metric.isin(HEAD)].to_csv(OUT / "headline_contrasts_schemeA.csv", index=False)

    # ---- agent-level CIs (B=10000)
    ai = {a: i for i, a in enumerate(ag10)}
    rows = []
    for a in ag10:
        for n in nm10:
            v = D10[:, ai[a], nm10.index(n)].astype(float); v = v[~np.isnan(v)]
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append(dict(agent=a, metric=n, point=pt.loc[a, n] if n in pt.columns else np.nan, ci_lo=lo, ci_hi=hi, n_valid=len(v)))
    A = pd.DataFrame(rows); A.to_csv(OUT / "agent_cis_schemeA_B10000.csv", index=False)
    # human-side CIs for P/RMST (same across agents)
    hum = []
    for n in nm10:
        if n.startswith(("P_H_human", "RMST_H_human")):
            v = D10[:, 0, nm10.index(n)].astype(float)
            hum.append(dict(metric=n, point=pt.iloc[0][n], ci_lo=np.percentile(v, 2.5), ci_hi=np.percentile(v, 97.5)))
    pd.DataFrame(hum).to_csv(OUT / "human_cis_schemeA_B10000.csv", index=False)

    # ---- sensitivity schemes (headline metrics, B=10000) if available
    sens = []
    for sc in ("A_strat", "B"):
        if any(p.stem.startswith(f"draws_{sc}_0") for p in CACHE.glob("draws_*.npz")):
            D, agents, names = load(sc, 10000)
            sens.append(contrast_table(D, agents, names, HEAD, sc, 10000))
    if sens:
        S = pd.concat(sens); S.to_csv(OUT / "headline_contrasts_sensitivity_schemes.csv", index=False)
        counts(S).to_csv(OUT / "counts_headline_sensitivity_schemes.csv", index=False)

    # ---- comparison with old inv6 (joint game-cohort bootstrap, B=2000)
    old = pd.read_csv(AUD / "inv6_pairwise_holm.csv")
    old["reference"] = old.reference.replace({"EfficientZero": "EfficientZero (+warmup)"})
    old["metric"] = old.metric.replace({"EMD_cens_1125": "EMD_cap_1125"})
    new = C[(C.B == 10000) & C.metric.isin(HEAD)]
    cmp_ = new.merge(old, left_on=["metric", "reference", "llm"], right_on=["metric", "reference", "llm"], suffixes=("_new", "_old"))
    cmp_ = cmp_.rename(columns={"ci_lo": "new_ci_lo", "ci_hi": "new_ci_hi", "p_raw": "new_p_raw", "p_holm": "new_p_holm", "sig_holm_05_new": "new_sig_holm_05",
                                "sig_holm_05_old": "old_sig_holm_05", "joint_ci_lo": "old_ci_lo", "joint_ci_hi": "old_ci_hi",
                                "p_boot_two_sided": "old_p_raw", "p_holm_8tests": "old_p_holm"})
    keep = ["metric", "reference", "llm", "diff", "diff_point", "new_ci_lo", "new_ci_hi", "old_ci_lo", "old_ci_hi", "new_p_raw", "old_p_raw", "new_p_holm", "old_p_holm", "new_sig_holm_05", "old_sig_holm_05"]
    cmp_[[c for c in keep if c in cmp_.columns]].to_csv(OUT / "compare_with_old_inv6.csv", index=False)

    # ---- Kendall tau of every metric's LRM ranking vs paper-metric (EMD_PC) ranking
    rows = []
    lrm = pt.loc[L.LRM_LABELS]; allr = pt.loc[pt.index]
    for met in GRID + [m for m in pt.columns if m.startswith(("P_", "RMST_")) and "human" not in m]:
        if met not in pt.columns:
            continue
        if met in ("EMD_PC",):
            continue
        higher_better = met.startswith("P_") and not met.startswith("Pdiff")
        sign = -1.0 if higher_better else 1.0
        t8, p8 = kendalltau(lrm["EMD_PC"].values, sign * lrm[met].values)
        t11, p11 = kendalltau(pt["EMD_PC"].values, sign * pt[met].values)
        clock = "frames" if met.endswith("_frames") else "native"
        if met == "EMD_PC_frames":
            kind = "clock change only (solved-only paper metric on engine-frame clock)"
        elif "capexcl" in met:
            kind = f"failure-aware variant: never-reached excluded ({clock} clock)"
        elif met.startswith(("EMD_cap", "EMD_KM", "RMSTdiff", "Pdiff")):
            kind = f"failure-aware ({clock} clock)"
        else:
            kind = f"failure-aware level (not distance to humans; {'higher P better' if higher_better else 'lower RMST better'}; {clock} clock)"
        rows.append(dict(metric=met, kind=kind, tau_8LRMs_vs_EMD_PC=t8, p_8=p8, tau_11agents_vs_EMD_PC=t11, p_11=p11,
                         top_lrm=lrm[met].idxmax() if higher_better else lrm[met].idxmin()))
    K = pd.DataFrame(rows); K.to_csv(OUT / "kendall_tau_vs_paper_metric.csv", index=False)
    old_k = pd.read_csv(AUD / "inv5_rank_stability.csv")[["metric", "tau_8LRMs_vs_PC", "tau_11agents_vs_PC"]]
    old_k.to_csv(OUT / "kendall_tau_audit2_inv5_reference.csv", index=False)
    print(K.round(4).to_string(index=False))
    print(counts(C[C.B == 10000]).query("metric in @HEAD").to_string(index=False))
