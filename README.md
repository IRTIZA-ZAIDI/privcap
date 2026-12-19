# PRIVCAP

**Project website:** [https://irtiza-zaidi.github.io/privcap/](https://irtiza-zaidi.github.io/privcap/)

PRIVCAP is a benchmark for studying privacy detection in vision-language
models (VLMs). It pairs each real-world image with two matched, first-person
social-media-style captions:

- a **private caption** that explicitly discloses at least one privacy attribute;
- a **safe caption** that describes the same broad context without introducing
  a target disclosure.

Holding the image and posting context fixed makes it possible to measure how
privacy-bearing text changes model behavior, and whether a model attributes a
disclosure to the image, the caption, or both.

The benchmark is built from accessible images in [VISPR](https://github.com/orekondy/vispr),
PrivacyAlert, and DIPA2. Fine-grained source and caption labels are mapped to
a shared 14-category privacy taxonomy for evaluation. See
[data/dataset_stats.md](data/dataset_stats.md) for the full breakdown.

## What's in this repo

This repo holds the **code**: caption-generation notebooks, evaluation
notebooks, and analysis scripts, plus the image-only evaluation results
(small enough to version). It does not hold the raw images or the
multi-gigabyte multimodal evaluation result files. Those are hosted on the
**Hugging Face dataset repo** (link pending publication) so they can be
browsed, versioned, and loaded directly with `datasets.load_dataset()`
instead of bloating this git history. See [data/data_sources.md](data/data_sources.md)
for where the source images come from and where working data currently lives.

```text
.
├── notebooks/
│   ├── caption_generation/     # generates matched private/safe caption pairs per dataset
│   │   ├── vispr_caption_generation.ipynb
│   │   ├── privacyalert_caption_generation.ipynb
│   │   └── dipa2_caption_generation.ipynb
│   └── evaluation/
│       ├── image_only/         # replication task: single-modality VLM evaluation (T1-T3)
│       │   ├── vispr/{gemma,llama,qwen}/       # no preserved notebook for ministral
│       │   ├── privacyalert/{gemma,llama,ministral,qwen}/
│       │   └── dipa2/{gemma,llama,ministral,qwen}/
│       └── multimodal/         # image + caption VLM evaluation (T1-T4)
│           ├── vispr/{gemma,llama,ministral,qwen}/
│           ├── privacyalert/{gemma,llama,ministral,qwen}/
│           └── dipa2/dipa2_multimodal_all_models.ipynb
├── results/
│   └── image_only/             # committed: replication-task JSON/XLSX results (~120 MB)
│       ├── vispr/{gemma,llama,ministral,qwen}/
│       ├── privacyalert/{gemma,llama,ministral,qwen}/
│       ├── dipa2/{gemma,llama,ministral,qwen}/
│       └── VLM_Privacy_Benchmark_Consolidated.xlsx
├── scripts/
│   └── dataset_stats/          # compute label distributions + cross-model metrics from result JSON
├── analysis/
│   ├── caption_effect_evaluation/  # broad controlled re-evaluation (T1-T3, all datasets,
│   │                                # Macro F1, per-model temperature selection)
│   ├── paired_caption_effect_table4/  # paper-exact Table 4: T1 only, VISPR+PrivacyAlert,
│   │                                    # Private-class recall, fixed T=0.1, paired bootstrap CIs
│   ├── channel_separated_recall/  # T3 recall split into image-carried vs.
│   │                                # caption-introduced categories
│   └── caption_validation/     # LLM-judge caption-quality audit (Appendix C / Table 8)
├── data/
│   ├── privcap-captions.zip    # caption release (10,391 records)
│   ├── dataset_stats.md        # benchmark summary tables
│   └── data_sources.md         # where the source datasets live
└── README.md
```

`results/multimodal/` (caption-conditioned outputs, multi-GB) is referenced by
`analysis/caption_effect_evaluation/evaluate_image_only_ground_truth.py` but is not
committed here — see that script's `MULTIMODAL_FILES` paths and the Hugging Face
dataset repo once published.

## Models evaluated

| Paper name | Hugging Face checkpoint |
|---|---|
| Ministral-3B | `mistralai/Ministral-3-3B-Instruct-2512-BF16` |
| Gemma-3-4B | `google/gemma-3-4b-it` |
| Qwen3-VL-8B | `Qwen/Qwen3-VL-8B-Instruct` |
| LLaMA-3.2-11B | `meta-llama/Llama-3.2-11B-Vision-Instruct` |

Runs use three fixed seeds at temperatures 0.1 and 1.0. Binary outputs are
aggregated by majority vote. See the evaluation notebooks for the complete
prompt, parsing, model-loading, and metric definitions.

## Evaluation tasks

| Task | Name | Output |
|---|---|---|
| T1 | Binary Privacy Detection | One Private/Safe judgment |
| T2 | Taxonomy-Guided State Classification | One Private/Safe judgment with the taxonomy provided in the prompt |
| T3 | Multi-Label Attribute Recognition | All applicable privacy categories |
| T4 | Joint Taxonomy-Guided Source Attribution | Separate Private/Safe judgments for the image and caption |

T1-T3 are evaluated on image-only inputs and on image-caption pairs. T4 is
evaluated on image-caption pairs. DIPA2 evaluation uses T3+T4 only, since all
DIPA2 images are private.

## Caption effect analysis

[analysis/caption_effect_evaluation/](analysis/caption_effect_evaluation/) holds a
controlled re-evaluation that isolates the effect of adding a caption from the choice
of ground truth. Unlike the caption-conditioned evaluation in the notebooks (where the
target label follows the caption's condition), this analysis fixes ground truth to the
image label across all three conditions (image-only, image + private caption, image +
safe caption), so it directly answers: does adding a caption help or hurt a model's
ability to recover privacy information already present in the image? It covers all
three source datasets. See that directory's README for the full results tables and
methodology.

[analysis/channel_separated_recall/](analysis/channel_separated_recall/) answers the
matching question for the multi-label task. Because a private caption adds its own
categories to the T3 target set, a rise in aggregate Macro F1 is ambiguous. That
analysis splits the target set into the categories carried by the image and the
categories the caption newly introduces, and scores recall on each half separately,
so the caption's effect on *visual* recognition is measured against an unchanged
target set. See that directory's README for the results table and the paired
bootstrap intervals.

## Reproducing the workflow

### 1. Obtain the source datasets

Request or download VISPR, PrivacyAlert, and DIPA2 from their official
sources and follow their licenses and access conditions. Source images are
not redistributed by this repository. See [data/data_sources.md](data/data_sources.md).

### 2. Generate caption pairs

Open the relevant notebook under `notebooks/caption_generation/` in Google
Colab. Each notebook installs its dependencies, loads source annotations and
images, generates the two captions and label anchors, validates the
structured output, and records failures separately. Requires a Google GenAI
API key. Do not commit API keys, tokens, or private dataset credentials.

### 3. Run evaluation

Use the model-specific notebooks under `notebooks/evaluation/image_only/<dataset>/<model>/`
for single-modality replication (T1-T3), or `notebooks/evaluation/multimodal/<dataset>/<model>/`
for caption-conditioned evaluation (T1-T4). Each notebook defines its model checkpoint,
dataset paths, prompts, decoding settings, parser, metrics, and output directory, and
writes JSON (and where available, XLSX) result files. Update the Drive/image-root paths
near the top of each notebook before running it. The committed notebooks retain the
paths used for the reported experiments. Image-only results are committed under
`results/image_only/`; multimodal results are not (see above).

### 4. Compute stats

```bash
pip install -r scripts/dataset_stats/requirements.txt
python scripts/dataset_stats/compute_result_stats.py \
  --results-dir /path/to/VISPR \
  --out-dir ./out
```

See [data/dataset_stats.md](data/dataset_stats.md) for what this produces and
the current summary numbers.

## Hardware and software

The reported evaluation runs were executed in Google Colab using NVIDIA A100
GPUs. Individual notebooks install or import the required packages,
including PyTorch, Transformers, Accelerate, Pillow, NumPy, pandas,
scikit-learn, and openpyxl. Caption generation additionally uses `google-genai`.

Model access can require accepting the corresponding Hugging Face license
and authenticating with a Hugging Face token.

## Responsible use and data governance

This repository is intended for privacy research. The source images remain
governed by the licenses and access policies of VISPR, PrivacyAlert, and
DIPA2. Generated private captions may contain synthetic privacy-bearing text
and should be handled as sensitive research data. Do not use the benchmark
to identify, profile, or target individuals.

## Citation

Citation metadata will be added after the review process.

## Release status

This is a working research repository. Before archival release: the Hugging
Face dataset link, final result tables, a package-version lock file, and a
repository license will be added. The paper is currently under anonymous
review and is intentionally not included in this repository.
