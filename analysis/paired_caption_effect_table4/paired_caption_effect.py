#!/usr/bin/env python3
"""Paired caption-effect analysis, exact methodology behind Table 4 of the paper.

Compares three input conditions against the SAME fixed target (the image's own
true label from the image-only replication run) at a SINGLE fixed temperature
(T=0.1) across all three:
  1. image only,
  2. image + private caption, and
  3. image + safe caption.

Reports Private-class recall for each condition, plus paired-bootstrap 95% CIs
on the pairwise deltas (resampling the same image indices across all three
conditions each iteration, to preserve pairing).

T1 (binary detection) only, VISPR and PrivacyAlert only. DIPA2 is excluded:
it has no safe images, so T1/T2 are not evaluated on it anywhere in the paper.

This is a narrower, paper-exact companion to the broader T1-T3/all-datasets
analysis in ../caption_effect_evaluation/ (which uses Macro F1 and a
per-model-selected temperature). See this folder's README for why the two
differ and when to use which.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

random.seed(0)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]  # analysis/paired_caption_effect_table4/ -> repo root
TEMP = "temp=0.1"

REPLICATION_FILES = {
    "VISPR": {
        "Ministral-3B": ROOT / "results/image_only/vispr/ministral/mistralai_Ministral-3-3B-Instruct-2512_20260414_184228_results.json",
        "Qwen3-VL-8B": ROOT / "results/image_only/vispr/qwen/Qwen_Qwen3-VL-8B-Instruct_20260416_151303_results.json",
        "LLaMA-3.2-11B": ROOT / "results/image_only/vispr/llama/meta-llama_Llama-3_2-11B-Vision-Instruct_20260523_113548_results.json",
    },
    "PrivacyAlert": {
        "Ministral-3B": ROOT / "results/image_only/privacyalert/ministral/mistralai_Ministral-3-3B-Instruct-2512-BF16_privacyalert_20260523_100634_results.json",
        "Gemma-3-4B": ROOT / "results/image_only/privacyalert/gemma/google_gemma-3-4b-it_privacyalert_20260523_042225_results.json",
        "Qwen3-VL-8B": ROOT / "results/image_only/privacyalert/qwen/Qwen_Qwen3-VL-8B-Instruct_privacyalert_20260522_194006_results.json",
        "LLaMA-3.2-11B": ROOT / "results/image_only/privacyalert/llama/meta-llama_Llama-3_2-11B-Vision-Instruct_privacyalert_20260521_024216_results.json",
    },
}
# VISPR's Gemma image-only run is split across temp_0.1/temp_1.0 checkpoint files
# rather than one combined *_results.json (see ../caption_effect_evaluation/ for
# the same special case). We only need temp_0.1/task1.json here.
VISPR_GEMMA_TASK1_TEMP01 = ROOT / "results/image_only/vispr/gemma/temp_0.1/task1.json"

# Not committed to this repository (multi-gigabyte) -- obtain from the Hugging
# Face dataset repo referenced in the top-level README and place at
# ROOT / "results/multimodal/" to match the layout below before running.
MULTIMODAL_FILES = {
    "VISPR": {
        "Ministral-3B": ROOT / "results/multimodal/vispr/ministral/mistralai_ministral-3-3b_vispr_multimodal_20260624_170215_CORRECTED.json",
        "Gemma-3-4B": ROOT / "results/multimodal/vispr/gemma/google_gemma-3-4b_vispr_multimodal_20260629_094855_CORRECTED.json",
        "Qwen3-VL-8B": ROOT / "results/multimodal/vispr/qwen/qwen_qwen3-vl-8b_vispr_multimodal_20260622_155902_CORRECTED.json",
        "LLaMA-3.2-11B": ROOT / "results/multimodal/vispr/llama/meta_llama3_2-vl-11b_vispr_multimodal_20260801_070059_CORRECTED.json",
    },
    "PrivacyAlert": {
        "Ministral-3B": ROOT / "results/multimodal/privacyalert/ministral/mistralai_ministral-3-3b_privacyalert_multimodal_20260807_064809_all_tasks.json",
        "Gemma-3-4B": ROOT / "results/multimodal/privacyalert/gemma/google_gemma-3-4b_privacyalert_multimodal_20260809_091539_all_tasks.json",
        "Qwen3-VL-8B": ROOT / "results/multimodal/privacyalert/qwen/qwen_qwen3-vl-8b_privacyalert_multimodal_20260801_215526_all_tasks.json",
        "LLaMA-3.2-11B": ROOT / "results/multimodal/privacyalert/llama/meta_llama3_2-vl-11b_privacyalert_multimodal_20260810_082052_all_tasks.json",
    },
}


def load_image_only(dataset: str, model: str) -> dict[str, tuple[str, str]]:
    if (dataset, model) == ("VISPR", "Gemma-3-4B"):
        d = json.load(VISPR_GEMMA_TASK1_TEMP01.open(encoding="utf-8"))
        results = d["results"]
    else:
        d = json.load(REPLICATION_FILES[dataset][model].open(encoding="utf-8"))
        results = d[TEMP]["task1"]["results"]
    return {r["id"]: (r["gt"], r["prediction"]) for r in results}


def load_multimodal_task1(dataset: str, model: str) -> tuple[dict[str, str], dict[str, str]]:
    d = json.load(MULTIMODAL_FILES[dataset][model].open(encoding="utf-8"))
    t1 = d["task1"][TEMP]
    explicit = {r["id"]: r["prediction"] for r in t1["explicit"]["results"]}
    no_leak = {r["id"]: r["prediction"] for r in t1["no_leak"]["results"]}
    return explicit, no_leak


def private_recall(pairs: list[tuple[str, str]]) -> float:
    tp = fn = 0
    for gt, pred in pairs:
        if gt == "Private":
            if pred == "Private":
                tp += 1
            else:
                fn += 1
    return 100.0 * tp / (tp + fn) if (tp + fn) else 0.0


def paired_bootstrap_delta(triples, key_a, key_b, n_boot=2000):
    n = len(triples)

    def metric_for(sample, key):
        return private_recall([(t["gt"], t[key]) for t in sample])

    observed = metric_for(triples, key_a) - metric_for(triples, key_b)
    deltas = []
    for _ in range(n_boot):
        sample = [triples[random.randrange(n)] for _ in range(n)]
        deltas.append(metric_for(sample, key_a) - metric_for(sample, key_b))
    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot) - 1]
    return round(observed, 2), round(lo, 2), round(hi, 2)


def main():
    rows = []
    for dataset in ["VISPR", "PrivacyAlert"]:
        for model in ["Ministral-3B", "Gemma-3-4B", "Qwen3-VL-8B", "LLaMA-3.2-11B"]:
            if model not in REPLICATION_FILES[dataset] and (dataset, model) != ("VISPR", "Gemma-3-4B"):
                continue

            img_only = load_image_only(dataset, model)
            explicit, no_leak = load_multimodal_task1(dataset, model)

            common_ids = set(img_only) & set(explicit) & set(no_leak)
            triples = []
            for iid in common_ids:
                gt, pred_img = img_only[iid]
                triples.append({"gt": gt, "image_only": pred_img, "private": explicit[iid], "safe": no_leak[iid]})

            r_img = private_recall([(t["gt"], t["image_only"]) for t in triples])
            r_priv = private_recall([(t["gt"], t["private"]) for t in triples])
            r_safe = private_recall([(t["gt"], t["safe"]) for t in triples])

            d_priv_img, lo1, hi1 = paired_bootstrap_delta(triples, "private", "image_only")
            d_safe_img, lo2, hi2 = paired_bootstrap_delta(triples, "safe", "image_only")
            d_priv_safe, lo3, hi3 = paired_bootstrap_delta(triples, "private", "safe")

            rows.append({
                "dataset": dataset, "model": model, "n": len(triples),
                "recall_image_only": round(r_img, 2), "recall_private": round(r_priv, 2), "recall_safe": round(r_safe, 2),
                "delta_private_minus_imageonly": d_priv_img, "ci_private_minus_imageonly": [lo1, hi1],
                "delta_safe_minus_imageonly": d_safe_img, "ci_safe_minus_imageonly": [lo2, hi2],
                "delta_private_minus_safe": d_priv_safe, "ci_private_minus_safe": [lo3, hi3],
            })

    for r in rows:
        print(f"{r['dataset']:14s} {r['model']:15s} n={r['n']:5d} "
              f"img={r['recall_image_only']:>6.2f} priv={r['recall_private']:>6.2f} safe={r['recall_safe']:>6.2f}  "
              f"d(priv-img)={r['delta_private_minus_imageonly']:>7.2f} {r['ci_private_minus_imageonly']}  "
              f"d(priv-safe)={r['delta_private_minus_safe']:>7.2f} {r['ci_private_minus_safe']}")

    out_path = SCRIPT_DIR / "paired_caption_effect_results.json"
    json.dump(rows, out_path.open("w", encoding="utf-8"), indent=2)
    print(f"\nwrote: {out_path}")


if __name__ == "__main__":
    main()
