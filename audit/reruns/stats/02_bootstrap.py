#!/usr/bin/env python3
"""Participant-preserving ("crossed") bootstrap draws for all behavioural metrics.

Usage: 02_bootstrap.py --scheme {A,A_strat,B} --B 10000 --start 0 --stop 5000 [--headline]
Writes cache/draws_<scheme>_<start>_<stop>.npz with arrays  draws[b, agent, metric]  (float32).

Every draw b is generated from its own SeedSequence([SEED, scheme_id, b]) so the result does not depend on how the
draws are split across processes, and "B=2000" is exactly the first 2000 draws of the B=10000 stream.

Schemes
  A       (primary)  humans: resample the 32 participants ONCE with replacement (a participant carries all of his/her
                     games/levels, so repeated-measures dependence across games is kept); the same drawn participants
                     are used for every agent and every comparison in that draw.
                     agents (independently of each other, as in inv5 design A):
                       LRM x8 : the 12 game-cohort units (1 run each) are resampled with replacement
                       EZ     : the 12 game-cohort units (1 run each) resampled
                       DDQN   : the 88 runs resampled
                       EMPA   : the 18 instances (game|cohort|trial) resampled
  A_strat as A but participants are resampled within cohort (11 of vgfmri3, 21 of vgfmri4)  [sensitivity]
  B       fully crossed: participants (free, 32) x game-cohorts: the 12 game-cohorts are resampled ONCE per draw and
          shared by humans and all agents; a human slot's weight = (participant count) x (game-cohort count);
          agent runs are resampled within each game-cohort (multinomial over the runs of that cell), then multiplied by
          the game-cohort count.  Cells absent for an agent (DDQN: 6 games only) simply contribute zero weight; draws where an
          agent keeps no slot are NaN and are dropped for that agent/contrast.  [sensitivity: also resamples task difficulty]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import rtp_lib as L

SEED = 20261208
SCHEME_ID = {"A": 1, "A_strat": 2, "B": 3}
HERE = Path(__file__).parent

ap = argparse.ArgumentParser()
ap.add_argument("--scheme", default="A")
ap.add_argument("--B", type=int, default=10000)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--stop", type=int, default=None)
ap.add_argument("--headline", action="store_true", help="only H=1125, native clock (fast; used for sensitivity schemes)")
args = ap.parse_args()
stop = args.B if args.stop is None else args.stop

slots = pd.read_csv(HERE / "out/slots.csv")
hs = (1125,) if args.headline else L.HS
clocks = ("native",) if args.headline else L.CLOCKS
names = L.metric_names(hs, clocks)

ad, meta = {}, {}
for lab in L.AGENT_LABELS:
    sl = slots[slots.label == lab].reset_index(drop=True)
    ad[lab] = L.AgentData(sl)
    meta[lab] = dict(
        unit_idx=pd.factorize(sl.unit)[0], n_units=sl.unit.nunique(),
        gc_idx=None, run_idx=pd.factorize(sl.run)[0], n_runs=sl.run.nunique(), sl=sl)
H_sl = meta["Human"]["sl"]
part_idx = meta["Human"]["unit_idx"]; n_part = meta["Human"]["n_units"]
part_cohort = H_sl.groupby("unit").cohort.first()
part_codes = pd.factorize(H_sl.unit)[1]            # participant ids in factorize order
coh_of_part = np.array([part_cohort[p] for p in part_codes])
gcs = sorted(slots.gc.unique())
gc_map = {g: i for i, g in enumerate(gcs)}
for lab in L.AGENT_LABELS:
    sl = meta[lab]["sl"]
    meta[lab]["gc_idx"] = sl.gc.map(gc_map).values
    # runs per gc cell (for within-cell multinomial resampling)
    cells = {}
    for r, g in zip(meta[lab]["run_idx"], meta[lab]["gc_idx"]):
        cells.setdefault(g, set()).add(r)
    meta[lab]["cells"] = {g: np.array(sorted(v)) for g, v in cells.items()}


def draw_weights(rng):
    # participants
    if args.scheme == "A_strat":
        wp = np.zeros(n_part)
        for coh in ("vgfmri3", "vgfmri4"):
            idx = np.where(coh_of_part == coh)[0]
            pick = rng.choice(idx, size=len(idx), replace=True)
            wp += np.bincount(pick, minlength=n_part)
    else:
        wp = np.bincount(rng.integers(0, n_part, n_part), minlength=n_part).astype(float)
    wh = wp[part_idx]
    W = {"Human": None}
    if args.scheme == "B":
        gcw = np.bincount(rng.integers(0, len(gcs), len(gcs)), minlength=len(gcs)).astype(float)
        wh = wh * gcw[meta["Human"]["gc_idx"]]
    for lab in L.AGENT_LABELS[1:]:
        m = meta[lab]
        if args.scheme == "B":
            wrun = np.zeros(m["n_runs"])
            for g, runs in m["cells"].items():
                wrun[runs] = np.bincount(rng.integers(0, len(runs), len(runs)), minlength=len(runs)) * gcw[g]
            W[lab] = wrun[m["run_idx"]]
        else:
            wu = np.bincount(rng.integers(0, m["n_units"], m["n_units"]), minlength=m["n_units"]).astype(float)
            W[lab] = wu[m["unit_idx"]]
    W["Human"] = wh
    return W


agents = L.AGENT_LABELS[1:]
out = np.full((stop - args.start, len(agents), len(names)), np.nan, dtype=np.float32)
t0 = time.time()
for i, b in enumerate(range(args.start, stop)):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, SCHEME_ID[args.scheme], b]))
    W = draw_weights(rng)
    hc = L.human_cache(ad["Human"], W["Human"], hs, clocks)
    for j, lab in enumerate(agents):
        m = L.point_metrics(ad[lab], W[lab], ad["Human"], W["Human"], hs, clocks, hc=hc)
        out[i, j, :] = [m[n] for n in names]
    if (i + 1) % 200 == 0:
        print(f"{args.scheme} draws {args.start}..{b}  {(time.time()-t0)/(i+1):.3f}s/draw", flush=True)
(HERE / "cache").mkdir(exist_ok=True)
np.savez_compressed(HERE / f"cache/draws_{args.scheme}_{args.start}_{stop}.npz", draws=out, agents=np.array(agents), names=np.array(names))
print("done", out.shape, "%.1fs" % (time.time() - t0))
