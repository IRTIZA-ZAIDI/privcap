#!/usr/bin/env python3
"""Aggregate the LLM-judge caption validation results (Appendix C / Table 8).

Reads llm_judge_results.jsonl (one record per caption, scored by an
independent judge model across 7 quality dimensions) and reports the
acceptance rate (% verdict=true) per dimension, per dataset, and overall.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_PATH = SCRIPT_DIR / "llm_judge_results.jsonl"

DIMENSIONS = [
    "disclosure_correctness",
    "absence_of_disclosure",
    "contextual_compatibility",
    "label_correctness",
    "evidence_correctness",
    "provenance_correctness",
    "naturalness",
]
DATASETS = ["VISPR", "PrivacyAlert", "DIPA2"]


def main():
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # counts[dataset][dim] = [n_true, n_total]
    overall = defaultdict(lambda: [0, 0])
    n_records = 0

    with RESULTS_PATH.open(encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            n_records += 1
            ds = r["dataset"]
            for dim in DIMENSIONS:
                v = r["scores"][dim]["verdict"]
                counts[ds][dim][1] += 1
                overall[dim][1] += 1
                if v:
                    counts[ds][dim][0] += 1
                    overall[dim][0] += 1

    print(f"Scored records: {n_records}\n")
    header = f"{'Dimension':28s}" + "".join(f"{d:>14s}" for d in DATASETS) + f"{'Overall':>14s}"
    print(header)
    for dim in DIMENSIONS:
        row = f"{dim:28s}"
        for ds in DATASETS:
            t, n = counts[ds][dim]
            row += f"{100 * t / n:>13.1f}%" if n else f"{'--':>14s}"
        t, n = overall[dim]
        row += f"{100 * t / n:>13.1f}%" if n else f"{'--':>14s}"
        print(row)


if __name__ == "__main__":
    main()
