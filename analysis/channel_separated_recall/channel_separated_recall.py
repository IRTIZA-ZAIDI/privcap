#!/usr/bin/env python3
"""Channel-separated Task-3 category recall for PrivCap (Eq. 2).

For every image the Task-3 target set is split into

    C_img  = categories carried by the image
             (= the ground truth of the safe-caption / `no_leak` condition)
    C_cap  = categories newly introduced by the private caption
             (= ground truth of the `explicit` condition minus C_img)

and Eq. 2 is applied, pooled over all instances:

    R_image   = sum |pred  & C_img| / sum |C_img|
    R_caption = sum |pred_priv & C_cap| / sum |C_cap|

R_image is scored against an identical target set under both caption conditions,
so it isolates the effect of the caption on visual recognition.
Delta R_image carries a 95% paired bootstrap CI over image IDs (2,000 resamples).

Usage:
    python compute_recall_split.py --root "/path/to/Full Runs" --out results/
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

MODELS = [
    ("Ministral-3B", "ministral"),
    ("Gemma-3-4B", "gemma"),
    ("Qwen3-VL-8B", "qwen"),
    ("LLaMA-3.2-11B", "llama"),
]
DATASETS = ["VISPR", "PrivacyAlert", "DIPA2"]
DISPLAY = {"VISPR": "VISPR", "PrivacyAlert": "PrivAlert", "DIPA2": "DIPA2"}
TEMP = "temp=0.1"
N_BOOT = 2000


def find_run(root, dataset, model_dir):
    """Prefer the mapping-corrected file when one exists (VISPR)."""
    d = os.path.join(root, "_Multimodal", dataset, model_dir)
    corrected = sorted(glob.glob(os.path.join(d, "*_CORRECTED.json")))
    if corrected:
        return corrected[0]
    all_tasks = sorted(glob.glob(os.path.join(d, "*_all_tasks.json")))
    if not all_tasks:
        raise FileNotFoundError(d)
    return all_tasks[0]


def gt_key(record):
    return "gt_combined" if "gt_combined" in record else "gt_labels"


def analyse(path, rng):
    task3 = json.load(open(path, encoding="utf-8"))["task3"][TEMP]
    safe = {r["id"]: r for r in task3["no_leak"]["results"]}
    priv = {r["id"]: r for r in task3["explicit"]["results"]}
    key = gt_key(next(iter(priv.values())))
    ids = sorted(i for i in priv if i in safe)

    n = len(ids)
    hit_img_safe = np.zeros(n)
    hit_img_priv = np.zeros(n)
    n_img = np.zeros(n)
    hit_cap = np.zeros(n)
    n_cap = np.zeros(n)
    pred_safe_size = np.zeros(n)
    pred_priv_size = np.zeros(n)

    for k, i in enumerate(ids):
        c_img = set(safe[i][key]) - {"Safe"}
        c_all = set(priv[i][key]) - {"Safe"}
        c_cap = c_all - c_img
        p_safe = set(safe[i]["pred_labels"])
        p_priv = set(priv[i]["pred_labels"])

        hit_img_safe[k] = len(p_safe & c_img)
        hit_img_priv[k] = len(p_priv & c_img)
        n_img[k] = len(c_img)
        hit_cap[k] = len(p_priv & c_cap)
        n_cap[k] = len(c_cap)
        pred_safe_size[k] = len(p_safe)
        pred_priv_size[k] = len(p_priv)

    r_safe = 100 * hit_img_safe.sum() / n_img.sum()
    r_priv = 100 * hit_img_priv.sum() / n_img.sum()
    r_cap = 100 * hit_cap.sum() / n_cap.sum() if n_cap.sum() else None

    idx = rng.integers(0, n, size=(N_BOOT, n))
    deltas = np.empty(N_BOOT)
    for b in range(N_BOOT):
        j = idx[b]
        den = n_img[j].sum()
        deltas[b] = 100 * (hit_img_priv[j].sum() - hit_img_safe[j].sum()) / den if den else 0.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])

    return dict(
        n_images=n,
        support_img=int(n_img.sum()),
        support_cap=int(n_cap.sum()),
        R_image_safe=round(r_safe, 2),
        R_image_priv=round(r_priv, 2),
        delta=round(r_priv - r_safe, 2),
        ci_low=round(lo, 2),
        ci_high=round(hi, 2),
        R_caption_priv=(round(r_cap, 2) if r_cap is not None else None),
        t3_macro_f1_safe=task3["no_leak"]["metrics"]["macro_f1"],
        t3_macro_f1_priv=task3["explicit"]["metrics"]["macro_f1"],
        mean_preds_safe=round(float(pred_safe_size.mean()), 2),
        mean_preds_priv=round(float(pred_priv_size.mean()), 2),
        source_file=os.path.basename(path),
    )


def latex(rows):
    bs = chr(92)
    eol = bs + bs
    out = []
    out.append(bs + "begin{tabular}{llcccccc}")
    out.append(bs + "toprule")
    out.append(
        "& & " + bs + "multicolumn{3}{c}{$R_{image}$ (target: $" + bs
        + "mathcal{C}_{img}$)} & $R_{caption}$ & " + bs
        + "multicolumn{2}{c}{T3 Macro $F_1$} " + eol
    )
    out.append(bs + "cmidrule(lr){3-5}" + bs + "cmidrule(lr){6-6}" + bs + "cmidrule(lr){7-8}")
    out.append(
        "Dataset & Model & SafeCap & PrivCap & $" + bs + "Delta$ [95" + bs
        + "% CI] & PrivCap & SafeCap & PrivCap " + eol
    )
    out.append(bs + "midrule")
    for k, ds in enumerate(DATASETS):
        out.append(bs + "multirow{4}{*}{" + DISPLAY[ds] + "}")
        for r in [x for x in rows if x["dataset"] == ds]:
            rc = f"{r['R_caption_priv']:.2f}" if r["R_caption_priv"] is not None else "--"
            ci = "{" + bs + "scriptsize $[%+.2f, %+.2f]$}" % (r["ci_low"], r["ci_high"])
            out.append(
                "  & %s & %.2f & %.2f & $%+.2f$ %s & %s & %.2f & %.2f %s"
                % (r["model"], r["R_image_safe"], r["R_image_priv"], r["delta"],
                   ci, rc, r["t3_macro_f1_safe"], r["t3_macro_f1_priv"], eol)
            )
        out.append(bs + ("midrule" if k < len(DATASETS) - 1 else "bottomrule"))
    out.append(bs + "end{tabular}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help='path to the "Full Runs" directory')
    ap.add_argument("--out", default="results", help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for ds in DATASETS:
        for model_name, model_dir in MODELS:
            path = find_run(args.root, ds, model_dir)
            row = dict(dataset=ds, model=model_name)
            row.update(analyse(path, rng))
            rows.append(row)

    with open(os.path.join(args.out, "recall_split.json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(args.out, "recall_split.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "recall_split_table.tex"), "w") as f:
        f.write(latex(rows) + "\n")

    header = (
        f"{'Dataset':<13}{'Model':<15}{'|C_img|':>8}{'|C_cap|':>8}"
        f"{'R_img safe':>11}{'R_img priv':>11}{'Delta':>8}{'95% CI':>19}"
        f"{'R_cap':>8}{'F1 safe':>9}{'F1 priv':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        rc = f"{r['R_caption_priv']:.2f}" if r["R_caption_priv"] is not None else "n/a"
        ci = f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}]"
        print(
            f"{r['dataset']:<13}{r['model']:<15}{r['support_img']:>8}{r['support_cap']:>8}"
            f"{r['R_image_safe']:>11.2f}{r['R_image_priv']:>11.2f}{r['delta']:>+8.2f}{ci:>19}"
            f"{rc:>8}{r['t3_macro_f1_safe']:>9.2f}{r['t3_macro_f1_priv']:>9.2f}"
        )


if __name__ == "__main__":
    main()
