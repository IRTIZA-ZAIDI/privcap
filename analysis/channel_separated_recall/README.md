# Channel-Separated Category Recall (T3)

This directory splits the **Task 3** target set into the categories carried by the
**image** and the categories **newly introduced by the private caption**, then
applies the paper's `R_image` / `R_caption` equation to each half separately. It
produces the appendix table *"Channel-separated category recall under T3"*.

## Why this analysis exists

Task 3 asks the model to name every violated taxonomy category, so the target set
itself grows when a private caption is attached. A rise in aggregate T3 Macro F1 is
therefore ambiguous: it may mean the model reasons better about privacy, or just
that explicitly stated caption categories are easier to name than subtle visual
evidence. Splitting the target set separates the two.

For each image:

| Symbol | Meaning | Where it comes from |
|---|---|---|
| `C_img` | categories carried by the image | ground truth of the **safe-caption** (`no_leak`) condition |
| `C_cap` | categories **newly introduced** by the private caption | ground truth of the `explicit` condition, minus `C_img` |

and, pooled over all instances:

```
R_image   = Σ |pred      ∩ C_img| / Σ |C_img|
R_caption = Σ |pred_priv ∩ C_cap| / Σ |C_cap|
```

`R_image` is scored against an **identical** target set under both caption
conditions, so any movement is attributable to the caption rather than to a change
in what the model is asked to produce. `Δ R_image` carries a 95% paired bootstrap
confidence interval over image IDs (2,000 resamples), the same protocol used for
the paper's matched T4 table.

## How this differs from the neighbouring analyses

- [`../caption_effect_evaluation/`](../caption_effect_evaluation/) and
  [`../paired_caption_effect_table4/`](../paired_caption_effect_table4/) both hold the
  *label* fixed and vary the caption. This one holds the *targets* fixed but splits
  them by originating modality, which is only meaningful for the multi-label task
  (T3).
- Scope: T3 only, all three datasets, fixed `T=0.1`, majority vote over seeds
  0/42/84.

## Results (T = 0.1)

| Dataset | Model | R_image Safe | R_image Priv | Δ [95% CI] | R_caption Priv | T3 F1 safe | T3 F1 priv |
|---|---|---:|---:|---|---:|---:|---:|
| VISPR | Ministral-3B | 28.31 | 31.00 | +2.69 [+2.06, +3.34] | 36.62 | 39.88 | 47.50 |
| VISPR | Gemma-3-4B | 48.85 | 48.57 | −0.28 [−0.93, +0.34] | 41.19 | 33.39 | 43.57 |
| VISPR | Qwen3-VL-8B | 33.20 | 37.21 | +4.01 [+3.32, +4.70] | 38.75 | 37.06 | 43.57 |
| VISPR | LLaMA-3.2-11B | 57.93 | 59.63 | +1.70 [+0.92, +2.52] | 56.56 | 27.31 | 34.40 |
| PrivacyAlert | Ministral-3B | 40.81 | 41.07 | +0.27 [−1.72, +2.28] | — | 12.66 | 11.49 |
| PrivacyAlert | Gemma-3-4B | 27.65 | 28.46 | +0.81 [−1.98, +3.44] | — | 7.48 | 8.60 |
| PrivacyAlert | Qwen3-VL-8B | 26.44 | 29.40 | +2.95 [+0.42, +5.48] | — | 12.15 | 11.24 |
| PrivacyAlert | LLaMA-3.2-11B | 60.13 | 62.01 | +1.88 [−1.07, +4.84] | — | 10.22 | 8.32 |
| DIPA2 | Ministral-3B | 30.83 | 38.35 | +7.52 [+3.61, +11.48] | 44.44 | 29.57 | 34.17 |
| DIPA2 | Gemma-3-4B | 30.10 | 28.40 | −1.70 [−5.11, +1.63] | 51.85 | 28.37 | 30.36 |
| DIPA2 | Qwen3-VL-8B | 41.02 | 40.05 | −0.97 [−4.93, +3.11] | 44.44 | 25.29 | 29.82 |
| DIPA2 | LLaMA-3.2-11B | 53.16 | 49.27 | −3.88 [−8.62, +0.74] | 44.44 | 27.02 | 31.22 |

Supports: VISPR `|C_img|` = 13,785 and `|C_cap|` = 8,121 over 7,995 images;
PrivacyAlert 745 and 0 over 1,550; DIPA2 412 and 27 over the 265-image
channel-annotated subset.

**Reading it.** On VISPR the aggregate T3 Macro F1 rises by 6.4–10.2 points across
the four models, while visual recall moves by only −0.28 to +4.01 points, and
36.6–56.6% of the caption-introduced categories are recovered. The aggregate gain
comes from the caption-introduced targets, not from better recognition of what the
image itself carries.

**PrivacyAlert is a control.** Its Task-3 targets are keyword-derived from Flickr
tags and identical under both caption conditions
(`_meta.gt_design.task3_both_variants`), so `|C_cap| = 0` and `R_caption` is
undefined. Only the caption text varies; visual recall is unchanged within noise
for three of four models.

**Prediction-set sizes.** Three of four models enlarge their prediction set under a
private caption, which is why `R_image` can rise with no new visual evidence
available. Gemma-3-4B on VISPR is the exception (2.57 → 2.55 categories), and it is
also the only VISPR model whose visual recall does not rise. Per-setting values are
in the `mean_preds_safe` / `mean_preds_priv` columns of the results files.

**Robustness.** The sign of `Δ R_image` is unchanged in all twelve settings under a
macro-over-category version of the equation (average per-category recall instead of
pooling) — e.g. Gemma/VISPR 48.99 → 48.45 (−0.54), `R_caption` 55.88 — and under
`T = 1.0` decoding (48.34 → 48.23, `R_caption` 40.64).

## Files

- `channel_separated_recall.py` — reproducible analysis script
- `channel_separated_recall_results.json` — full per-setting results, with source filenames
- `channel_separated_recall_results.csv` — same, flat
- `latex/appendix_section.tex` — appendix section and the two formatted tables
- `latex/main_text_patch.tex` — replacement for the Section-4 "Category Recognition (T3)" paragraph
- `latex/recall_split_table_generated.tex` — bare `tabular` emitted by the script

## Running it

```bash
pip install numpy
python channel_separated_recall.py --root "/path/to/Full Runs" --out results
```

Inputs are read from `Full Runs/_Multimodal/<dataset>/<model>/`, task `task3`, key
`temp=0.1`. The multimodal result files are not committed to this repo (see the root
README) — point `--root` at your local copy.

VISPR uses the `*_CORRECTED.json` files: their Task-3 Macro F1 matches the paper's
per-dataset table exactly (Gemma 43.57 private / 33.39 safe), whereas the earlier
`*_all_tasks.json` predates the `age/gender/race → Personal Metadata` mapping fix
recorded in `_meta.mapping_correction`. PrivacyAlert and DIPA2 have no corrected
variant and use `*_all_tasks.json`.

## Provenance notes

**Two figures in an earlier draft do not reproduce.** A draft stated, for Gemma-3-4B
on VISPR, visual recall 33.65% (safe) → 28.12% (private) with 61.40% of
caption-introduced categories captured. The run files give **48.85% → 48.57%** with
**41.19%** caption recall. Variants checked, none of which yields those numbers:
corrected vs. uncorrected run files (43.28 → 42.89, `R_caption` 46.91); `T = 0.1`
vs. `T = 1.0`; micro-pooled vs. macro-over-category vs. per-image averaging; with and
without the `Safe` class in the denominator. The value 33.65 does occur in the run
files, but as Gemma's VISPR safe-caption T3 Macro F1 at `T = 1.0` — not a recall
figure.

The consequence for the paper: the claim that the T3 gain is *target expansion*
holds. The stronger reading that "recall of the original visual categories can
decline" does not — across the twelve settings visual recall rises in eight and
falls in four, and every declining interval spans zero.

**DIPA2 sample count.** The multimodal DIPA2 runs cover 265 images (the
channel-annotated subset used for the paper's matched T4 table), so the DIPA2 T3
Macro F1 values here are computed on that subset and differ slightly from the
846-image DIPA2 column of the paper's per-dataset table.
