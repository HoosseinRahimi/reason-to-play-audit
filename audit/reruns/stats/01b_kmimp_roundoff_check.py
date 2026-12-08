#!/usr/bin/env python3
"""Shows that audit2's EMD_KM_imp_4500 differs from the exact KM imputation by a float round-off artefact.
inv5.km_impute_log1p evaluates the KM step function at expm1(log1p(t)); for an event time t the round trip can land
at t-3e-14, i.e. one step too early, so S(u)/S(c) is evaluated on the wrong side of the step (overestimating the
imputed value by up to ~0.1 in log1p units for single slots). Adding 1e-7 to the evaluation grid reproduces rtp_lib exactly.
Needs the audit2 code (reads it, does not modify it). Writes out/kmimp_roundoff_check.csv"""
import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import rtp_lib as L
AUD = Path.home() / "work/rtp-repro/audit2/behavior-stats"
sys.path.insert(0, str(Path.home() / "work/rtp-repro/upstream"))
spec = importlib.util.spec_from_file_location("inv5", AUD / "inv5_survival_censoring.py")
m = importlib.util.module_from_spec(spec); sys.modules["inv5"] = m; spec.loader.exec_module(m)
orig = m.eval_step_fn
s = pd.read_csv(Path(__file__).parent / "out/slots.csv")
rows = []
for lab in L.AGENT_LABELS:
    x = s[s.label == lab]
    t = np.where(x.pc_observed == 1, x.disc_nat, x.cens_nat).astype(float); o = x.pc_observed.values
    m.eval_step_fn = orig
    a = m.km_impute_log1p(t, o, 4500.0)
    m.eval_step_fn = lambda st, sv, g: orig(st, sv, g + 1e-7)
    a_fix = m.km_impute_log1p(t, o, 4500.0)
    b = L.km_impute_log1p_w(t, o, np.ones(len(t)), 4500.0)
    rows.append(dict(agent=lab, max_slot_diff_audit2_vs_exact=np.abs(a - b).max(), mean_slot_diff_audit2_vs_exact=np.abs(a - b).mean(),
                     max_slot_diff_patched_audit2_vs_rtp_lib=np.abs(a_fix - b).max()))
pd.DataFrame(rows).to_csv(Path(__file__).parent / "out/kmimp_roundoff_check.csv", index=False)
print(pd.DataFrame(rows).to_string())
