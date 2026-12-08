# Reproduction & audit of "Reason to Play" (arXiv 2605.08019)

An independent re-analysis of the behavioural claims in *Reason to Play* (arXiv 2605.08019), built for the
Hugging Face "Reproduce with ML Intern: NeurIPS 2026" challenge. We rebuilt the episode tables from the
released gameplay traces, re-ran the paper's discovery-EMD analysis, and checked the paper's numbers and
methodological statements against the released code and data.

**Verdict (partly falsified, precisely scoped).** The paper's main behavioural ordering (LRM agents
discover game rules much more like humans than deep-RL agents, on the paper's EMD metric) is **verified**;
the released episode table reproduces the paper's reported EMDs. Specific claims do not hold as written:
the DeepSeek V4-Flash discovery EMD (0.65 in Table S0 / Section 3.1) is **0.331** when rebuilt from the
released raw traces (64 solved levels from the traces vs 70 in the released table, which also holds a
duplicated Zelda run; the report attributes the difference to an released-table discrepancy in the released table),
which moves V4-Flash from 8th/8 to 3rd/8; "V4-Pro is the most human-like LRM" is not robust to
bootstrap/censoring choices; "holding the evaluation protocol constant" and "dramatic and uniform collapse
without reasoning" are contradicted by the released run metadata/results; "most LRMs" being closer to humans
than the symbolic EMPA agent is not supported (0/8 significant after correction); several EfficientZero/DDQN setup
statements differ from the released training logs. The fMRI predictive numbers reproduce (a one-subject
GPU re-fit, sub-13, matches the authors' per-ROI scores; the 21-subject Qwen/EZ/DDQN numbers and the nested layer
selection are a re-analysis of the authors' released per-layer scores, not a re-fit, and the LRM advantage over RL agents survives nested
selection), but a simple 75-number game-state summary (which we did re-fit for all 21 subjects) with no neural network scores 6.6x EfficientZero and 9.1x DDQN over all 23 ROIs and
closes about 43-44% of the Qwen3.5-9B-RL gap (21 subjects), and Qwen3.5-9B beats that summary by about 2x; the apparent reversal on total
prediction accuracy is a row-set effect (Qwen drops 4-9% of TRs; against row-matched nuisance-only fits Qwen gains and the others do not, 10 of 21
subjects), not a model ranking. Not run: live LRM API re-runs, RL training from scratch, and the full
21-subject x 52-layer fMRI re-fit of Qwen/EZ/DDQN/HRR. All findings are stated as discrepancies between documents and artefacts; we make no claim about intent.
Claim-by-claim table: [`REPORT.md`](REPORT.md) and [`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md);
falsification dossier: [`FALSIFICATION.md`](FALSIFICATION.md).

## Corrections (2026-12-08)

After publication we corrected statements that were overstated or wrong; no verdict changed. See [`CORRECTIONS.md`](CORRECTIONS.md) for the full table with evidence. In short:

1. **Neural re-fit provenance.** Re-fitted by us on Modal (52 fits = 15 + 20 + 17): the sub-13 pilot (reproduces the released scores), the game-state baseline for all 21 participants, and a joint model for 17. Re-analysed from the authors' released per-layer scores, not re-fitted: Qwen-9B, EfficientZero, DDQN and HRR in the 21-participant comparison and the nested layer selection.
2. **EMPA CI.** It had been bootstrapped with 3 clusters instead of 18; corrected `0.508 [0.22, 0.95]` (was `[0.307, 0.839]`). The released-table EMPA CI (`[0.31, 0.78]`) is still the 3-cluster value and has no corrected counterpart.
3. An unsourced rerun cost estimate ("$150-400") was withdrawn (the original runs' own cost records sum to about $2.1k).
4. V4-Pro is 5th of 8 LRMs on solve rate (not 6th) and 7th of 8 on uncensored discovery EMD.
5. The consistency check list has 47 checked statement rows (+ 6 test rows), not 63.
6. The paper's `r ~ 0.07-0.10` in visual areas is consistent in direction and rough size with our group scores (Visual 0.041-0.072, Early Visual 0.060-0.103); VERIFIED means the released scores reproduce.
7. Qwen-9B's all-ROI mean depends on the layer-selection rule: 0.0478 / 0.0541 / 0.0494 / 0.0471 (best-on-test / per-subject best / single best layer / nested LOSO).
8. Failure-aware "7/8" is a point-estimate count (capped EMD H = 1125; Holm-significant 5/8 vs DDQN, 2/8 vs EfficientZero after round 2); Qwen-9B is no better than EfficientZero.

### Round 2 (2026-12-08, after the referee pass and reruns)

Evidence: [`audit/reruns/`](audit/reruns/README.md). Full table: [`CORRECTIONS.md`](CORRECTIONS.md). No verdict changed.

1. **Holm:** 16/16 paper-metric differences vs DDQN/EZ are significant after Holm at 0.05 under a participant-preserving bootstrap (largest Holm p 0.0016 at B = 10,000); "p < 0.001" was below the resolution of B = 2,000. Paper metric vs EMPA: 0/8.
2. **Failure-aware counts** (capped EMD, H = 1125): Holm-significant 5/8 vs DDQN (not 6/8), 2/8 vs EZ, 0/8 LRM-closer vs EMPA; EMPA is closer than 6/8 LRMs by point estimate; "7/8" is a point-estimate count.
3. **Leave-one-out:** 8-LRM order holds in 31/32 participant drops (sub-01 swaps V4-Flash and Qwen-9B), LRM-vs-reference conclusions in 32/32; dropping sub-02 moves EMPA ahead of Qwen-27B on capped EMD; leave-one-game-cohort-out keeps the order in 2/12.
4. **V4-Flash pre-resume levels:** 33 / 3 / 1 by discovery steps, 32 / 3 / 2 by total steps.
5. **Full band:** the "reversal" is a row-set effect, not a model ranking (row-matched nuisance-only control, 10 of 21 participants: Qwen +0.017, GameSummary/EZ/DDQN -0.003/-0.005/-0.007); GameSummary closes 43-44% (not "most") of the Qwen-RL gap; "5-12x" is the EZ ratio.
6. **Wording:** internal behavioural plan frozen in git, not an external registration; the 17 consistency-check items are flagged items (22 of 47 rows), not an error rate.
7. **KM-imputed EMD (H = 4500):** V4-Pro 0.365 (not 0.328); EMPA beats 8/8 LRMs on it.
8. **"Data-export defect"** is now "released-table discrepancy" (the exporter mechanism is a hypothesis); we could not reconcile Fig S23 with the Fig 3 EMD.
9. **Modal ledger:** $10.65 + about $2.89 + $0.28 = $13.82 by per-resource sums; $14.01 metered on the billing summary; $0 billed.

## Links

- Hugging Face Space (report + figures): https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/repro-2605.08019-reason-to-play
- Trace / results dataset: https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/repro-2605.08019-reason-to-play-trace (trace); open artifact: https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/reason-to-play-2605.08019-corrected-episodes
- Original paper: <https://arxiv.org/abs/2605.08019>
- Original code (MIT): <https://github.com/botcs/reason-to-play-src> (pinned `d94b686`)
- Original data (MIT): <https://huggingface.co/datasets/csbotos/reason-to-play> (pinned `0c674c3`)

## Reproduce

**Smoke test (about 20 s, no dataset download).** Verifies imports and regenerates a figure from the saved
CSVs; this is what CI runs.

```bash
pip install -r requirements.txt      # Python 3.12; pulls the pinned upstream code from GitHub
SMOKE=1 ./reproduce.sh
```

**Full local reproduction** (downloads about 1.5 GB of the pinned dataset; designed for a 2-CPU / 3 GB RAM
machine, memory-safe chunked rebuild; about 65 min on 2 vCPUs):

```bash
./reproduce.sh                    # download, rebuild episodes, analysis (B=2000 bootstrap), checks, figures
AUDIT_EXTRAS=1 ./reproduce.sh     # additionally fetch about 570 MB of audit extras
SKIP_REBUILD=1 ./reproduce.sh     # re-run analysis only, from existing out/episodes_rebuilt.csv
```

**On Modal (CPU only; an 8-core run took about 26 min).** Needs your own Modal account (`pip install modal && modal setup`):

```bash
modal run modal_app.py
```

It runs the full `./reproduce.sh` in one container, then unpacks the results into `modal_run/outputs/` and
writes `modal_run/run_info.json`. [`modal_run/VERIFY.md`](modal_run/VERIFY.md) compares that run to the
committed local results (all compared metrics agree to about 1e-12).

## Repository map

| Path | Contents |
|---|---|
| `CORRECTIONS.md` | Dated corrections (2026-12-08) to earlier statements, with evidence |
| `REPORT.md` | Full written report: claim-by-claim verdict table, corrected numbers, statistics, caveats |
| `FALSIFICATION.md` | The statements that do not hold as written: scripts, evidence and caveats for each (V4-Flash released-table discrepancy, "uniform collapse", "protocol held constant") |
| `index.html` | Static landing page used by the HF Space |
| `reproduce.sh`, `requirements.txt` | End-to-end pipeline and pinned environment (`SMOKE=1` for the fast path) |
| `modal_app.py` | Runs the full pipeline on Modal CPU |
| `scripts/` | Pipeline and check scripts (download, chunked rebuild, baselines, analysis, controls, checks) |
| `results/` | Rebuilt vs released tables (EMD, bootstrap CIs, solve rates, controls, diffs) |
| `figures/` | Discovery-curriculum figures (rebuilt / released) and the V4-Flash comparison |
| `logs/` | Pipeline and review logs |
| `modal_run/` | Modal re-run info, verification note and regenerated outputs |
| `audit/` | Audit workstreams: `AUDIT_REPORT.md` (authoritative), `numerics/`, `behavior-stats/`, `ablation-claims/`, `neural-ez/`, `refit/` (each with FINDINGS, COMMANDS and scripts) |

Large raw inputs (dataset, `data/`, `out/`, an fMRI subset CSV of about 27 MB) are not stored here; the scripts
fetch or regenerate them from the pinned upstream revisions.

## Citation

If you use this audit, cite this repository (see [`CITATION.cff`](CITATION.cff)) **and** the original work:

```bibtex
@misc{reasontoplay2026,
  title        = {Reason to Play},
  howpublished = {arXiv:2605.08019},
  year         = {2026},
  url          = {https://arxiv.org/abs/2605.08019},
  note         = {Author list: see the arXiv page}
}
```

Dataset: `csbotos/reason-to-play` (Hugging Face, revision `0c674c3`); code: `botcs/reason-to-play-src` (commit `d94b686`). Both MIT-licensed.

## License

MIT for the material in this repository (see [`LICENSE`](LICENSE)). The upstream code and dataset retain
their own MIT licences.
