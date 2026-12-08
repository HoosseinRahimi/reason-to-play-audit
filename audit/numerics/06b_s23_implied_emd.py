#!/usr/bin/env python3
"""Fig S23 (p. 38) left panel: read the x position of every model marker from the PDF vector
stream and convert it to the EMD implied by the caption's axis definition x = 1/(1+EMD).

Why: to check whether S23's V4-Flash point uses the same EMD as Fig 3 / Section 3.1 (0.647 in the
released table). It does not: the implied S23 value is 0.549. S23's EMD definition is therefore not
the one used in Fig 3, and we could not reproduce it.

Method: x-axis tick marks 0.4 / 0.6 give the pixel->value map; marker colours are matched to the
legend entries in the same content stream. Assumes the PDF layout of arXiv 2605.08019v1.

Usage: python audit2/numerics/06b_s23_implied_emd.py   (PAPER_PDF or DATA_DIR/paper/... or ./paper/... is used)
"""
from __future__ import annotations

import os
import re
import zlib
from pathlib import Path

HERE = Path(__file__).resolve()
CANDIDATES = [os.environ.get("PAPER_PDF", "")]
for up in (1, 2, 3):
    root = HERE.parents[up]
    CANDIDATES += [str(Path(os.environ.get("DATA_DIR", root / "data")) / "paper/2605.08019v1_Reason_to_Play.pdf"),
                   str(root / "paper/2605.08019v1_Reason_to_Play.pdf")]
PDF = next((Path(c) for c in CANDIDATES if c and Path(c).exists()), None)
STREAM = 84  # Figure S23 content stream (same index as 06_extract_pdf_figure_coords.py)
CLIP = "140.9304498998 101.5809554503 614.9387755102 532.224"  # left panel ("All ROIs") clip box

# EMDs used in Fig 3 / Section 3.1 for comparison (paper text / released table, results/released/bootstrap_emd.csv)
FIG3 = {"DDQN": 3.065, "EfficientZero": 3.223, "EMPA/HRR": 0.487, "V3.2": 0.349, "V4-Flash": 0.647,
        "V4-Pro": 0.281, "Q-9B": 0.286, "Q-27B": 0.392, "Q-35B": 0.377, "Q-122B": 0.319}


def main() -> None:
    if PDF is None:
        raise SystemExit("paper PDF not found (set PAPER_PDF)")
    data = PDF.read_bytes()
    streams = list(re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S))
    lines = zlib.decompress(streams[STREAM].group(1)).decode("latin1", "replace").splitlines()

    # tick positions: the x ticks are the "m"/"l" pairs at y=101.58 -> 98.08 (tick lines)
    ticks = [float(m.group(1)) for l in lines if (m := re.match(r"([\d.]+) 101\.580955 m$", l))]
    ticks = sorted(set(t for t in ticks if t > 141))
    # ticks correspond to x = 0.4, 0.6, 0.8 (axis labels in the stream)
    t04, t06 = ticks[0], ticks[1]
    to_x = lambda px: 0.4 + (px - t04) / (t06 - t04) * 0.2

    # legend: colour -> label
    txt = "\n".join(lines[560:900])
    names = {}
    for m in re.finditer(r"/A4 gs ([\d.]+) ([\d.]+) ([\d.]+) rg.*?BT\n/F1 [\d.]+ Tf\n[\d. ]+ Td\n(\(.*?\) Tj|\[.*?\] TJ)",
                         txt, re.S):
        lab = "".join(re.findall(r"\(((?:[^()\\]|\\.)*)\)", m.group(4))).replace("\x0e", "ffi")
        lab = {"EMPA/HRR": "EMPA/HRR"}.get(lab, lab)
        names[tuple(round(float(x), 3) for x in m.groups()[:3])] = lab
    print(f"PDF: {PDF.name}, stream {STREAM}; x ticks (px) {ticks[:3]} -> 0.4/0.6/0.8")
    print(f"{'legend label':<16} {'x (S23)':>8} {'implied EMD':>12} {'Fig 3 / released EMD':>22}")
    out = []
    for i, l in enumerate(lines):
        if l.startswith(f"Q q {CLIP} re W n /A4 gs"):
            m = re.match(r"([\d.]+) ([\d.]+) ([\d.]+) rg", lines[i + 1])
            if not m:
                continue
            col = tuple(round(float(x), 3) for x in m.groups())
            xs, j = [], i + 2
            while lines[j] != "h" and j < i + 40:
                mm = re.match(r"([\d.\-]+) ([\d.\-]+) [mlc]$", lines[j])
                if mm:
                    xs.append(float(mm.group(1)))
                j += 1
            if xs and col in names:
                x = to_x((min(xs) + max(xs)) / 2)
                out.append((names[col], x))
                ref = FIG3.get(names[col].replace("Efficient", "Efficient"), float("nan"))
                print(f"{names[col]:<16} {x:8.4f} {1 / x - 1:12.3f} {ref:22.3f}")
    print("\nFor comparison, 1/(1+0.647) = %.4f (V4-Flash with the Fig 3 EMD, released table), "
          "1/(1+0.331) = %.4f (rebuilt)" % (1 / 1.647, 1 / 1.331))
    print("Implied S23 EMDs differ from the Fig 3 EMDs for most models, so S23 uses a different (unreproduced) "
          "EMD variant; whether the V4-Flash point inherits the export defect is therefore unverified.")


if __name__ == "__main__":
    main()
