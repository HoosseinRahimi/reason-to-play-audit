#!/usr/bin/env python3
"""Extract exact vector coordinates from Figure S7 (Stream 68), Figure S9 (Stream 70),
and Figure S23 (Stream 84) in paper/2605.08019v1_Reason_to_Play.pdf to verify
whether Figure S7/S9/S23 inherit the released CSV's V4-Flash defect and what the
exact inset bar values are.
"""

from __future__ import annotations

import os
import re
import zlib
from pathlib import Path

SPACE_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("DATA_DIR", SPACE_ROOT / "data"))
PDF_PATH = Path(os.environ.get("PAPER_PDF", DATA_DIR / "paper/2605.08019v1_Reason_to_Play.pdf"))


def get_stream(idx: int) -> str:
    data = PDF_PATH.read_bytes()
    streams = list(re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S))
    return zlib.decompress(streams[idx].group(1)).decode("latin1", "replace")


def inspect_bars_near_emd(stream_idx: int, name: str) -> None:
    txt = get_stream(stream_idx)
    # Find the "EMD vs Human" label position and inspect colored rectangles ('re' + 'f' or 'B') near it
    lines = txt.splitlines()
    print(f"\n=== {name} (Stream {stream_idx}, {len(lines)} lines) ===")
    # Look for "EMD vs Human" or "EMD (log-space)" in text blocks
    for i, ln in enumerate(lines):
        if "EMD" in ln and ("vs" in ln or "log-space" in ln):
            start = max(0, i - 15)
            end = min(len(lines), i + 15)
            print(f"  Found EMD label at line {i}:")
            for k in range(start, end):
                if any(tok in lines[k] for tok in ("Tm", "cm", "re", "rg", "RG", "TJ", "Tj")):
                    print(f"    L{k}: {lines[k][:140]}")


def inspect_s23(stream_idx: int = 84) -> None:
    txt = get_stream(stream_idx)
    lines = txt.splitlines()
    print(f"\n=== Figure S23 (Stream {stream_idx}, {len(lines)} lines) ===")
    # Print text positions for V4-Flash, V4-Pro, V3.2, Q-35B, DDQN, EfficientZero, EMPA/HRR and tick labels 0.4, 0.6, 0.8
    # Track current CTM or Td/Tm
    # Print lines around V4-Flash and All ROIs
    for i, ln in enumerate(lines):
        if any(lbl in ln for lbl in ("V4-Flash", "V4-Pro", "V3.2", "Q-35B", "All ROIs", "0 : 4", "0 : 6", "0 : 8", "0.4", "0.6", "0.8")):
            print(f"  L{i}: {ln[:140]}")
            for j in range(max(0, i - 6), min(len(lines), i + 4)):
                if j != i:
                    print(f"    ctx L{j}: {lines[j][:140]}")


def main() -> None:
    inspect_bars_near_emd(68, "Figure S7 (Discovery all LRMs)")
    inspect_bars_near_emd(70, "Figure S9 (Execution all LRMs)")
    inspect_s23(84)


if __name__ == "__main__":
    main()
