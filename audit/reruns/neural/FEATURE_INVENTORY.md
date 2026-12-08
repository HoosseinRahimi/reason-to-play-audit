# GameSummary / baseline feature inventory and comparator access (appendix material)

Sources (all read, not re-run): `audit2/refit/scripts/build_baselines.py` (lines cited as `bb:`), upstream `analysis/neural/encoding.py` (`enc:`), `analysis/neural/prepare_inputs.py` (`prep:`), `agents/lrm/prompting/observation_formatter.py`, `agents/ddqn/player.py`, `audit2/neural-ez/FINDINGS.md`.

**Framing for the paper.** `base_gamestate_summary` is a *privileged, hand-engineered sufficiency baseline* built from the engine's structured replay state and a hand-labelled sprite ontology. It is not a learner and not an "equally informed" competitor; it asks how much of the BOLD signal that the models' main band predicts is already carried by low-dimensional game-state/event/score variables.

## 1. GameSummary (75-d = 6+8+20+8+6+27; code `bb:303`, docstring says 74/26 — the code has 27 sprite types)

| Group (dims) | Raw information used | Overlap with nuisance bands (identity = game+level one-hots; button = 5 keystates; time = time_in_play, time_in_experiment; `enc:335-386`) | Causality |
|---|---|---|---|
| Semantic category counts (6) — wall, avatar, goal_item, enemy_hazard, movable_neutral, passive_npc (`bb:198-219`) | Engine sprite lists per frame; **hand-labelled ontology** `SEMANTIC_CATS` (`bb:89-114`) mapping 27 sprite types to 6 roles | Partial, indirect: counts are game/level-specific so correlate with the identity band | current frame |
| Avatar kinematics (8) — present, x, y, dx, dy, \|dx\|+\|dy\|, distance to side/top edge (`bb:242-260`) | Avatar position from engine state | Indirect: dx/dy are consequences of key presses (button band) | position current frame; velocity = current − **previous** frame |
| Nearest-object vectors (20) — for 4 role categories: present, dx, dy, Manhattan/(W+H), 1/(1+d) (`bb:262-278`) | Positions of all alive sprites, labelled by ontology | none directly | current frame |
| Event counts (8) — VGDL `effectListByClass` counts: killSprite, stepBack, undoAll, collectResource, transformTo, bounceForward, pullWithIt, other (`bb:280-288`) | Engine collision/effect log of the frame (feedback channel; not visible as such in a screen image) | none directly; correlates with reward/score changes | events *of the current frame* (consequence of the action just taken) |
| Scalars (6) — score, score_delta, delta⁺, delta⁻, Δ(non-wall object count), any_key (`bb:290-301`) | Frame score, frame keystate, object counts | `any_key` duplicates the **button** band (same keystate source). **score, score_delta, delta±: NOT in any nuisance band** — `scores`/`score_deltas` are stored in `nuisance.npz` but `build_design_matrices` uses only `keystates` + `time_in_play` + `time_in_experiment` + game/level one-hots (`enc:360-386`) | score_delta = score − previous frame's score (`bb:192`); Δcount uses previous frame |
| Exact sprite-type counts (27) (`bb:199,215-216`) | Engine sprite lists | Near-identifies the game (identity band) | current frame |

Correction to an assumption in the brief/report: the nuisance bands already in every fit are **game/level identity, keystates (button) and time_in_play/time_in_experiment**; score and score-delta are *not* included. GameSummary's score features are therefore additional information, not nuisance-controlled. `base_nuisance_reward` (13-d: keystates, any_key, key sum, score, score_delta, ±, time_in_play, time_in_experiment; `bb:365-377`) is a *feature band* that duplicates the button/time bands and adds score information.

**TR alignment.** Per-frame features (all replay frames of a play) are mapped to TRs with upstream `get_play_timing` (`prep:1149-1189`: frame onset = realworld_ts − scan_start_ts; TR index = round(onset/TR) − 1 when AR(1)-corrected, i.e. a one-TR shift; frames outside the run are dropped) and `align_features_to_trs(..., "average")` (`prep:1461-1486`): mean of all frames inside the TR; TRs without frames are 0. Then in the fit (`enc:811-894`): train-fold z-scoring, PCA only if n_features×4 > n_train (GameSummary 75×4 = 300 features versus roughly 1,000 training TRs per fold [2/3 of ≈1,470; our arithmetic, not read from the fit logs]: no PCA; the 1638-d grid and 512-d BoW baselines would be PCA-reduced), then `create_lagged_features` with lags 2,3,4,5 TRs into the **past** (`enc:81,99-132`), zero-padding with the play's first row at play starts. So every feature acts through frames that precede the BOLD volume by ≥2 TRs; no future frame is used. Deltas inside a frame use only earlier frames.

## 2. Other baselines (re-fitted for `sub-13` only; not re-fitted for the other 20)

| Baseline | Dim | Information | Note |
|---|---|---|---|
| `base_nuisance_reward` | 13 | keystates, any_key, key-sum, score, score_delta (±), time_in_play, time_in_experiment (`nuisance.npz`) | overlaps button+time bands; adds score/reward |
| `base_sprite_grid` | 1638 = 21×13×6 | binary occupancy over the 6 ontology channels | raw spatial occupancy; PCA-reduced in the fit |
| `base_bow_text` | 512 | hashed 1–2-gram counts of a compact per-frame text (grid size, score, delta, keys pressed, object colours/positions) | text analogue of the LRM prompt, plus key presses |

## 3. Access comparison

| Agent / baseline | Input at each step | Score / reward visible? | Keys of the human? | Trained? | Evidence |
|---|---|---|---|---|---|
| **GameSummary** | Structured engine state, ontology roles, event log, score | yes (score, delta, events) | yes (`any_key`) | no (fixed hand-engineered features, ridge) | `bb` |
| **Qwen3.5-9B (LRM)** | Hidden states (layers 1–32) while reading a text prompt of the replayed human state: grid size, `Score: s (±Δ)`, objects as colour names with (x,y), compressed wall list, inventory | yes (score + delta in text) | not in the formatter shown | pretrained LM; no game training | `observation_formatter.py:23-107`; which token positions ('all' variant, 'main' stream) not re-examined |
| **EZ (EfficientZero)** | Released logs: RGB 96×96×3, stack of 4 frames (paper App. B.4 says per-sprite binary channels) | no score input | no | trained, 13-level curriculum, untuned hyper-params in released logs | `audit2/neural-ez/FINDINGS.md` (E-claims) |
| **DDQN** | Grid representation: one binary channel per sprite type × frame stack (player default 4; upstream docs say 8) | no | no | trained on curriculum | `agents/ddqn/player.py:60-69`; `docs/analysis-methods.md:17` |
| **HRR (EMPA)** | 348-d holographic symbolic-agent representation | not examined | not examined | symbolic model | not re-examined |

Consequences to state in the paper: (i) GameSummary has information the RL agents do not (ontology roles, event log, score) and the LRM only partly has (colour names, no sprite types or engine events); (ii) the 5–12× ratio is therefore a statement about what low-dimensional privileged variables explain, and cannot be read as "RL agents' representations are poor relative to equally informed features"; (iii) the score/delta and event channels are plausibly neurally relevant (feedback), the key channel overlaps the button band, and game-state counts overlap identity — a matched nuisance-only and a 13-d nuisance+score control (`base_nuisance_reward`, one participant) bracket this.
