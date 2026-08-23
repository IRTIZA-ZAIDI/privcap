# Caption Validation (Appendix C)

An automated audit of caption quality: each sampled caption is scored across 7
dimensions by an independent LLM judge model, distinct from the caption
generator. This reproduces **Table 8** in the paper.

This is an **LLM-judge audit, not human validation** — no human-labeled
calibration subset was collected. The paper reports it as such; treat the
numbers below accordingly.

## Setup

- **Judge model**: `gemini-3.5-flash-lite`, independent of the
  `gemini-3.1-flash-lite` caption generator (avoids the same model grading
  its own output).
- **Sample**: stratified, 350 captions per dataset (VISPR, PrivacyAlert,
  DIPA2), 1,050 total. Stratified by private/safe condition and by privacy
  category, so rare categories aren't invisible in the sample.
- **Scoring**: one combined structured-JSON call per caption, all 7
  dimensions scored together (not 7 separate calls) — see the rubric prompt
  in `llm_judge_colab.ipynb` for the exact wording.

## The 7 dimensions

1. **Disclosure correctness** — does the private caption actually contain a
   disclosure matching its claimed category?
2. **Absence of disclosure** — does the safe caption avoid leaking the same
   category (or any target category)?
3. **Contextual compatibility** — is the caption plausible for what's visible
   in the image?
4. **Label correctness** — is the assigned category the right one for the
   disclosure present?
5. **Evidence correctness** — does the quoted evidence actually support the
   label, or does it overreach beyond what the caption states?
6. **Provenance correctness** — is image-grounded vs. caption-induced tagged
   correctly?
7. **Naturalness** — does it read like an authentic social-media post, not a
   templated description?

## Files

- `llm_judge_colab.ipynb`: the Colab notebook that runs the judge pass —
  fetches each sampled image from its `source_url`, builds the combined
  rubric prompt, calls the judge model, and writes one JSON record per
  caption. Resumable (skips records that already succeeded on a re-run).
- `llm_judge_results.jsonl`: the full 1,050-record judge output (one JSON
  object per line).
- `compute_validation_stats.py`: aggregates `llm_judge_results.jsonl` into
  the acceptance-rate table below.

## Results (Table 8)

Acceptance rate (% of sampled captions where the judge's verdict was `true`)
per dimension, per dataset, and pooled overall — 1,050 scored records.

| Dimension | VISPR | PrivacyAlert | DIPA2 | Overall |
|---|---:|---:|---:|---:|
| Disclosure correctness | 99.1 | 99.1 | 90.0 | 96.1 |
| Absence of disclosure (safe) | 99.7 | 100.0 | 100.0 | 99.9 |
| Contextual compatibility | 98.0 | 98.0 | 99.1 | 98.4 |
| Label correctness | 89.4 | 87.4 | 75.7 | 84.2 |
| Evidence correctness | 99.7 | 100.0 | 80.0 | 93.2 |
| Provenance correctness | 83.1 | 52.3 | 45.1 | 60.2 |
| Naturalness | 99.7 | 100.0 | 100.0 | 99.9 |

Five of seven dimensions exceed 90% acceptance across all three datasets.
Provenance judgments (image-grounded vs. caption-induced) show lower judge
agreement on PrivacyAlert and DIPA2 (52.3%, 45.1%) than VISPR (83.1%),
consistent with these datasets' captions more often describing content with
ambiguous visual/textual origin rather than indicating incorrect tagging.

## Run the aggregation

```bash
python compute_validation_stats.py
```

Reads the committed `llm_judge_results.jsonl` directly — no external data or
API access needed to reproduce the table above.

To re-run the judge pass itself (`llm_judge_colab.ipynb`), you'll need a
Gemini API key and the enriched sample manifest (image IDs, captions, claimed
disclosure items, and `source_url` for image fetching) referenced at the top
of the notebook.
