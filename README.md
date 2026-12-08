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
duplicated Zelda run; the report attributes the difference to an export defect in the released table),
which moves V4-Flash from 8th/8 to 3rd/8; "V4-Pro is the most human-like LRM" is not robust to
bootstrap/censoring choices; "holding the evaluation protocol constant" and "dramatic and uniform collapse
without reasoning" are contradicted by the released run metadata/results; "most LRMs" being closer to humans
than the symbolic EMPA agent is not supported (0/8 significant after correction); several EfficientZero/DDQN setup
statements differ from the released training logs. The fMRI predictive numbers reproduce (a one-subject
GPU re-fit matches the authors' per-ROI scores, and the LRM advantage over RL agents survives nested layer
selection), but a simple 75-number game-state summary with no neural network already beats the RL agents
5-12x and Qwen3.5-9B beats that summary by about 2x (21 subjects); on total prediction accuracy the summary
and EfficientZero beat Qwen3.5-9B. Not run: live LRM API re-runs, RL training from scratch, and the full
21-subject x 52-layer fMRI re-fit. All findings are stated as discrepancies between documents and artefacts; we make no claim about intent.
Claim-by-claim table: [`REPORT.md`](REPORT.md) and [`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md);
falsification dossier: [`FALSIFICATION.md`](FALSIFICATION.md).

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
| `REPORT.md` | Full written report: claim-by-claim verdict table, corrected numbers, statistics, caveats |
| `FALSIFICATION.md` | The statements that do not hold as written: scripts, evidence and caveats for each (V4-Flash export defect, "uniform collapse", "protocol held constant") |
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
