#!/usr/bin/env python
# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Parse RF-DETR training logs and compute the user-defined "super-class"
average precision.

Super-class grouping (confirmed with user):
    - aircraft (20):  A1_SU-35 .. A20_SU-24
    - other    (4):   HM, LQS, QHS, MS
    - FSC      (1):   FSC

Super-class mAP = mean( aircraft_AP, other_AP, FSC_AP )  (each super-class
weighted equally, not by class count).

Usage:
    python scripts/analyze_superclass_map.py [--log output/rfdetr_nano_coco/train.log]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SUPERCLASSES: dict[str, list[str]] = {
    "aircraft": [
        "A1_SU-35",
        "A2_C-130",
        "A3_C-17",
        "A4_C-5",
        "A5_F-16",
        "A6_TU-160",
        "A7_E-3",
        "A8_B-52",
        "A9_P-3C",
        "A10_B-1B",
        "A11_E-8",
        "A12_TU-22",
        "A13_F-15",
        "A14_KC-135",
        "A15_F-22",
        "A16_FA-18",
        "A17_TU-95",
        "A18_KC-10",
        "A19_SU-34",
        "A20_SU-24",
    ],
    "other": ["HM", "LQS", "QHS", "MS"],
    "FSC": ["FSC"],
}

# ANSI color codes from the rich table output.
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _parse_per_class_table(log_text: str) -> list[tuple[int, dict[str, float]]]:
    """Extract (epoch, {class: ap50_95}) pairs from the log's rich tables.

    Tables appear as blocks headed ``Val (Epoch N/100) — Per-class Metrics`` followed by rows ``│ <name> │ <ap50_95> │
    <ar> │ <f1> │ <prec> │ <recall> │``.
    """
    results: list[tuple[int, dict[str, float]]] = []
    lines = log_text.splitlines()
    i = 0
    while i < len(lines):
        m = re.search(r"Val \(Epoch (\d+)/", _ANSI.sub("", lines[i]))
        if not m:
            i += 1
            continue
        epoch = int(m.group(1))
        # Skip ahead to the per-class table body (find the header row).
        j = i + 1
        body: dict[str, float] = {}
        while j < len(lines):
            clean = _ANSI.sub("", lines[j]).strip()
            if clean.startswith("└") or clean.startswith("──") or "Train" in clean:
                break
            row = re.match(r"│\s*(\S+)\s*│\s*([\d.]+)\s*│", clean)
            if row and row.group(1) not in {"Class", "mAP", "mAR", "@500", "F1", "Precision", "Recall"}:
                body[row.group(1)] = float(row.group(2))
            j += 1
        if body:
            results.append((epoch, body))
        i = j + 1
    return results


def compute_superclass_map(per_class: dict[str, float]) -> dict[str, float]:
    """Compute per-super-class AP (mean over member classes) + overall super-class mAP."""
    out: dict[str, float] = {}
    for name, members in SUPERCLASSES.items():
        aps = [per_class[c] for c in members if c in per_class]
        out[name] = sum(aps) / len(aps) if aps else float("nan")
    sc_aps = [out[name] for name in SUPERCLASSES if out[name] == out[name]]
    out["superclass_mAP"] = sum(sc_aps) / len(sc_aps) if sc_aps else float("nan")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="output/rfdetr_nano_coco/train.log")
    parser.add_argument("--last", type=int, default=1, help="report the last N epochs (0 = all)")
    args = parser.parse_args()

    log = Path(args.log)
    if not log.exists():
        print(f"log not found: {log}", file=sys.stderr)
        sys.exit(1)

    tables = _parse_per_class_table(log.read_text(errors="replace"))
    if not tables:
        print("no per-class tables parsed", file=sys.stderr)
        sys.exit(1)

    # De-duplicate: keep only the last table per epoch (resume snapshots produce
    # duplicate partial tables for the same epoch; the last one is the real value).
    by_epoch: dict[int, dict[str, float]] = {}
    for epoch, per_class in tables:
        by_epoch[epoch] = per_class
    tables = sorted(by_epoch.items())

    rows = tables if args.last <= 0 else tables[-args.last :]
    print(f"{'epoch':>6} | {'aircraft':>8} {'other':>6} {'FSC':>6} | superclass_mAP  (coco_mAP ref)")
    for epoch, per_class in rows:
        sc = compute_superclass_map(per_class)
        coco = sum(per_class.values()) / len(per_class)
        print(
            f"{epoch:>6} | {sc['aircraft']:>8.4f} {sc['other']:>6.4f} {sc['FSC']:>6.4f} "
            f"| {sc['superclass_mAP']:>6.4f}        ({coco:.4f})"
        )

    if args.last != 1:
        latest = compute_superclass_map(rows[-1][1])
        print("\nLatest (epoch %d): superclass_mAP=%.4f" % (rows[-1][0], latest["superclass_mAP"]))
        for name in SUPERCLASSES:
            print(f"  {name}: {latest[name]:.4f}")


if __name__ == "__main__":
    main()
