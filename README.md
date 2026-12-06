# BHM5053 Group Project - Topic 1: AI-Powered Insurance Claim Fraud Detection

Code behind `GroupX_BHM5053_AI_Finance_Project_Report.docx` and
`GroupX_BHM5053_AI_Finance_Project_Slides.pptx`. Every figure and statistic in those two
documents is written by the scripts here, so the text cannot drift from the model.

## Run

```bash
bash code/run_all.sh
```

Deterministic: one random seed (20261201), same environment, same numbers. Runtime is a
few minutes on a laptop CPU.

## Files

| File | Role |
|---|---|
| `generate_data.py` | builds the synthetic claims cohort - 30,000 motor / property / personal-accident claims over 24 monthly cohorts, 7.2% fraudulent, across three documented schemes (exaggerated loss, staged accident, duplicate claim), plus the label-camouflage step, and exports the data dictionary |
| `simple_pipeline.py` | all analysis: feature engineering, time-ordered split, 5-fold stratified cross-validation, logistic regression / random forest / XGBoost / rule-engine comparison, threshold comparison, fairness check, economics, SHAP, and all charts |
| `run_all.sh`, `requirements.txt` | one-command reproduction |

## Outputs

| Path | Contents |
|---|---|
| `data/claims_synthetic.csv` | the cohort - generated locally, not shipped in the zip; recreate with `python3 code/generate_data.py` |
| `../results_simple/results.json` | every number quoted in the report and the deck |
| `../results_simple/model_metrics.csv` | report Table 2 |
| `../results_simple/fairness_check.csv` | report Table 5 |
| `../results_simple/data_dictionary.csv`, `data_summary.csv` | appendices |
| `../figures_simple/` | the six charts (English labels) plus `meta.json` used for sizing |

## Choice of methods

The analysis is intentionally limited to what the course covers: engineered tabular
features, a time-respecting hold-out, cross-validation for tuning, class weights for the
7% base rate, and precision / recall / F1 / ROC-AUC / PR-AUC for evaluation. Threshold
placement is treated as a business decision, price is stated as an assumption rather than
a measurement, gender / age / region are excluded from the features and only used to test
whether the errors fall evenly across customers.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Review load |
|---|---|---|---|---|---|---|
| Logistic regression | 32.7% | 60.2% | 0.42 | 0.78 | 0.53 | 13.0% |
| Random forest | 48.5% | 60.0% | 0.54 | 0.81 | 0.59 | 8.7% |
| **XGBoost (recommended)** | **90.7%** | **47.3%** | **0.62** | **0.82** | **0.63** | **3.7%** |
| Rule engine (incumbent) | 33.9% | 19.6% | 0.25 | 0.58 | 0.12 | 4.1% |

Accuracy is reported but not used for selection: at a 7.1% base rate a model that always
says "genuine" already reaches 92.9%.
