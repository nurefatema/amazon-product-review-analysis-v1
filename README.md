# Amazon Product Review Analysis – V1 (Approach A)

**Nur E Fatema | Simon Fraser University | CMPT 732: Big Data Lab I**

An independently developed V1 baseline for the team project on detecting potentially problematic Amazon product listings and unusual review patterns. This project uses Apache Spark to validate, integrate and transform review and product metadata, engineer features, and rank products for manual review.

## Dataset and reported results

The analysis uses the All Beauty category of the [Amazon Reviews 2023 dataset](https://amazon-reviews-2023.github.io/).

| Metric | V1 reported result |
|---|---:|
| Review records | 701,528 |
| Product metadata records | 112,590 |
| Products ranked (at least 50 reviews) | 1,902 |
| Products manually assessed | 50 |
| Decisive labels | 39 |
| ROC-AUC on decisive labels | ~0.705 |

The original evaluation excluded 11 uncertain assessments. The remaining sample contains 7 suspicious and 32 non-suspicious assessments. These are subjective manual labels, not confirmed fraud outcomes.

## Data pipeline

1. Validate input records, missing fields, duplicate identifiers and unmatched reviews.
2. Join review and product metadata on the parent ASIN, flag missing review text and standardize timestamps.
3. Extract rating, unverified-purchase, temporal burst, duplicate-text and text-rating consistency features.
4. Combine product-level features and calculate a weighted score.
5. Min-max normalize the four scoring signals across eligible products and rank products with at least 50 reviews.
6. Generate charts, validate ranked outputs and compare the scores with manual assessments.

| Normalized signal | Weight |
|---|---:|
| Unverified purchase ratio | 20% |
| Review burst ratio | 30% |
| Duplicate review ratio | 30% |
| Text-rating mismatch ratio | 20% |

The weighted normalized score ranges from 0 to 100. Higher values indicate stronger heuristic signals requiring further review, not proof of fraud.

## Results

### Score distribution

![Distribution of suspiciousness scores](output/figures/score_distribution.png)

### Top 10 products flagged for review

![Top-ranked products](output/figures/top_10_suspicious_products.png)

### Score contribution breakdown

![Weighted signal breakdown](output/figures/suspiciousness_breakdown.png)

## Repository structure

```text
src/                  PySpark processing, scoring and evaluation scripts
output/figures/       Original V1 result visualizations
manual_labels.csv     Manual evaluation sample
run_v1.sh             Pipeline runner
requirements.txt      Python dependencies
```

## Run the project

Use a Python environment and Java installation compatible with the installed PySpark version. The dependency ranges are suggested installation requirements; exact versions from the original execution environment were not included in the archive.

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data
```

Download the following files from the linked dataset source and place them in `data/`:

- `All_Beauty.jsonl.gz`
- `meta_All_Beauty.jsonl.gz`

Then run:

```bash
python src/validate_data.py
MPLBACKEND=Agg bash run_v1.sh
python src/evaluate_v1.py
```

The raw data and generated Parquet directories are not included; the pipeline generates its intermediate and ranked data outputs locally. The original figures are included for inspection without running Spark.

## Limitations

- There are no confirmed fraud labels. Scores and manual assessments flag possible anomalies; they do not establish wrongdoing.
- Manual labels are subjective and use a small sample; the AUC is not a population-wide performance estimate.
- The text-rating consistency feature uses heuristic sentiment signals.
- Duplicate metadata identifiers are checked in the validation script; the archived join implementation does not explicitly deduplicate metadata before joining. See `src/validate_data.py` and `src/join_data.py`.
- This is the archived V1 Approach A, not the team's combined V2 pipeline.

## Contribution

This repository represents Nur E Fatema's V1 Approach A contribution to the CMPT 732 team project. Original source code, manual assessment file and result figures are preserved.
