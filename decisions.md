# Reproduction of arXiv 2605.08019 "Reason to Play" (HF NeurIPS 2026 repro hackathon)

Claim (organizer card, Table S0): reproduce the human-like LRM discovery profile from released gameplay traces, keeping solve-rate, execution and curriculum differences.
Paper reports: discovery EMD to humans DDQN 3.07, EfficientZero 3.22 (incl. warmup), EMPA 0.49, DeepSeek V4-Pro 0.28, V4-Flash 0.65. Median steps for subsequent wins: human 32, EMPA 34, EfficientZero 40, LRMs 45-88, DDQN 189. Human pooled level solve rate 1303/1728 (~75%).
Pins: code botcs/reason-to-play-src@d94b686666c34743356fef2b13b4b9c57f3ab994 (plots.py also @53c6045d84451ebe9341260f3e87f05d583f8c4d); data csbotos/reason-to-play@0c674c3ff19b64a55f3fba6d862f5fb828292b74 (behavior/ ~1.48 GB).

## Decisions
- 2026-12-05: User chose this paper (neuroscience x agents). CPU-only analysis in the sandbox; no GPU or paid LLM API. Rebuild from episode-level traces, not only the released aggregate CSV.
- 2026-12-05: Work split: subagent A runs the pipeline (workspace run/), subagent B audits paper vs code definitions (workspace audit/).
- 2026-12-05: User asked for the intersection of neuroscience and agents and approved starting with this paper; asked for subagents and a model recommendation for them.
- 2026-12-06: User asked for the Gemini 4 Hydrogen ("hydrogen") model for the next subagents; the later audit and write-up subagents ran on it. (Subsequent preference, 2026-12-06 in memory: Claude Sonnet for subagents.)
- 2026-12-06: User supplied the deep-audit brief (numerical-integrity, statistical and falsification investigation beyond the V4-Flash export issue) and asked for the paper PDF; four audit subagents (numerics, behaviour stats, neural/EfficientZero, ablation claims) ran from it.
- 2026-12-06: User asked whether the sponsor credits (HF, Modal, Maritime) were useful for this study, set up Modal access (login approved in the browser, key expiring in 14 days) and chose options "1 and 2" from the agent's proposal (Modal GPU fMRI re-fit with simple baselines; update the Space draft with the audit).
- 2026-12-06: After a payment-method blocker on Modal GPUs was cleared, user said "try again using modal"; the re-fit ran on Modal A10G (about $10.65 metered, covered by credits).
- 2026-12-06: User approved re-running the behavioural reproduction (`reproduce.sh`) end to end on Modal CPU (about $0.28, covered by credits): see `modal_run/`.
- 2026-12-07: User asked how to make the work more elite and where to publish; then "Do 1-4": draft author outreach (not posted), open-artifact dataset folder, Space hero figure, GitHub repo folder, plus a final consistency check. Nothing was posted or uploaded.
- 2026-12-08: User asked to publish and for a Hugging Face login. At the time of this hand-in nothing is published; the hand-in is prepared locally.
- Not decided by the human (agent choices, listed for the contribution disclosure): the scoring choices in the audit (failure-aware metrics, leave-one-game-out, rank bootstrap), the reading of the paper's claims, and the wording of the verdicts.

- 2026-12-08 (hand-in preparation, agent choices): results/summary.json and results/gate.json are thin pointers written by scripts/make_summary.py and tools/results_gate.py from the discovery-EMD tables (results/rebuilt, results/released). The gate's "trivial" reference is the rebuilt DDQN discovery EMD (3.39), a deep-RL baseline rather than a constant predictor, so the gate only shows that the tables are complete and finite; it is not a test of the verdict.
- 2026-12-08 (trace): trace/ is the lead session plus its 17 study subagents and this hand-in subagent. Three automatic memory-housekeeping subagents of the lead session (they edit the user's private notes, not the study) were left out of the trace, and the redaction list included the user's name, handle and a few private strings (billing figures, one-time login links, app identifiers, an extension error payload). The tool also withholds outputs of listing commands, commands reading files outside the project, and long outputs are cut in the middle (see trace/MANIFEST.json); full run logs are in logs/ and modal_run/.

FORMAT: LAYOUT | our entry point is reproduce.sh (not run.sh); results live in results/ as CSV tables (results/rebuilt, results/released, results/*.csv) with the audit evidence in audit/ and the comparisons in FALSIFICATION.md; coverage is the claim table in README.md; logs are in logs/ and modal_run/.
