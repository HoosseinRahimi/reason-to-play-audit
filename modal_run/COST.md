# Modal run: cost and wall time

Run date: 2026-12-06 (UTC). Command: `modal run space/modal_app.py` (Modal client 1.7.0).
App `rtp-behaviour-reproduction`, one CPU-only container, no GPU, no Volumes, `max_containers=1`, timeout 3 h.

| Item | Value |
|---|---|
| Requested resources | 8 CPU cores, 32 GiB RAM (container sees 24 host CPUs; the cgroup limit is 8 cores) |
| Python | 3.12.16 (`requirements.txt` pins, upstream `botcs/reason-to-play-src@d94b686`) |
| Run window | 16:14 – 16:41 UTC |
| `./reproduce.sh` wall time (inside the container, incl. ~3 min dataset download) | **1556.8 s (25.9 min)**; exit code 0 |
| Client wall time (incl. image build, ~33 s) | 1563.9 s |
| Stage timing (from log) | download ≈ 3 min; chunked episode rebuild (385 chunks, 8 concurrent) 586 s; analysis, bootstrap B = 2000, plots and the review scripts: the rest |
| Chunk failures / serial retries | 0 / none needed (the 2-CPU sandbox needed a serial retry for 3 human chunks) |

## Spend (from `modal billing`)

Before the run (`modal billing summary`, today): metered cost **$10.65** (ephemeral apps $10.59, egress $0.06).
After the run: metered cost **$10.94** (ephemeral apps $10.88, egress $0.06).

Itemised for this app (`modal billing report --for today --show-resources`):

| Resource | USD |
|---|---|
| CPU | 0.1665 |
| Memory | 0.1114 |
| Network egress | 0.0006 |
| **Total** | **≈ $0.28** |

The before/after summaries differ by $0.29 (the ≈ $0.01 gap is rounding and other jobs billed the same day). The whole amount was covered by workspace credits (billed cost $0.00).
Budget cap was $3; the run used under 10 % of it.

After the run: `modal app list` shows the app as `stopped` with 0 tasks; `modal volume list` is empty.
