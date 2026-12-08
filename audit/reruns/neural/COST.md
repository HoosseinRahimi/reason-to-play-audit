# Modal spend, step 4 only (cap $3.60; remaining part of the earlier $15 re-fit cap)

| | `modal billing summary` (month, metered) | per-resource `billing report` for the app(s) |
|---|---|---|
| before pilot (2026-12-08 10:40 UTC) | $10.93 | — (`logs/billing_before_pilot.txt`) |
| after sub-13 pilot (10:57) | $11.26 | app `ap-mfAhXq…`: A10G 0.2847 + CPU 0.0273 + memory 0.0185 + egress 0.0009 = $0.331 (read at 10:57: 0.2734+0.0263+0.0178+0.0009 = $0.318 — report rows were still accruing) |
| after 9-subject run (11:23) | $14.01 | app `ap-foVkKU…`: 2.1835 + 0.2099 + 0.1417 + 0.0199 = $2.555 |
| step 4 total | **$3.08** (summary delta) | **$2.886** (sum of the two apps) |

The two readings differ by ≈ $0.20 (as with the earlier re-fit, summary > per-resource sum; the summary may include other usage in the workspace since 10:40 — not checked); both are below $3.60. Fits: 2 + 18 = 20 (10 participants × {all rows, Qwen rows}); about $0.14–0.15/fit by the per-resource sum (≈ 5–8 min/fit on A10G, 2 vCPU / 8 GiB, `max_containers=8`, `timeout=1800`).

Projection from the sub-13 timing (before launching the rest): ~$0.165/fit (2 fits/container, $0.33 per participant) → 20 more participants × 2 row-sets ≈ $6.6 > cap → subset. 9 more participants projected $2.97 (total ≈ $3.3 ≤ $3.60); actual $2.56 + $0.33.
No volumes; both apps ephemeral and `stopped` (`modal app list`, 11:23 UTC).
