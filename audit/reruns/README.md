# Reruns (snapshot taken 2026-12-08, round 2 of the corrections)

Evidence for the round-2 corrections (see `CORRECTIONS.md`). Copied unchanged from the paper-writing workspace (`reruns/`); the large bootstrap draw cache (`stats/cache/`, ~26 MB) and the Modal client logs are not included.

- `stats/`: participant-preserving (crossed) bootstrap with B = 10,000, failure-aware grid, leave-one-participant/game-cohort/game-out, V4-Flash level counts, Kendall tau, KM-imputation round-off check. Start with `stats/NOTES.md`; reproduce with `stats/run_all.sh` (about 25 min on 2 CPUs; inputs are the rebuilt episode tables from `run/`).
- `neural/`: pilot calibration, GameSummary feature inventory, gap closure, nested layer-selection granularity, the row-matched nuisance-only control (n = 10 of 21 participants), the score equations as implemented, Modal cost reading. Start with `neural/README.md`.

These supersede the Holm counts, leave-one-out statements and the band = full reading in the older `behavior-stats/` and `refit/` files (those carry a banner).
