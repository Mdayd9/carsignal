# CarSignal: Automotive Complaint Classification & Early-Warning Forecasting

> *Every vehicle complaint is a driver's voice.* CarSignal treats NHTSA complaints as a stream of signals and tries to spot component problems early, so manufacturers can react before small issues turn into recalls.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mdayd9/carsignal/blob/main/CarSignal_ML_Ayed.ipynb)

## Overview

Car owners report problems to the US National Highway Traffic Safety Administration (NHTSA) as free text. Reading them by hand does not scale. CarSignal turns this text into a monthly early-warning signal in two stages:

| Stage | Task | Methods |
|---|---|---|
| **1. Classification** | Assign each complaint text (`CDESCR`) to one of 10 vehicle component classes | TF-IDF + Logistic Regression (baseline), fine-tuned DistilBERT |
| **2. Forecasting & early warning** | Count the predicted components per month, forecast next month's volume, flag unusual surges | Naive baseline, 3-month moving average, Linear Regression, pooled Random Forest |

**Pipeline:** raw complaints → cleaning & EDA → component classification → monthly counts per component → forecast → early-warning alarm → dashboard export

## Data

- **Source:** [NHTSA Office of Defects Investigation (ODI) complaint files](https://www.nhtsa.gov/nhtsa-datasets-and-apis), `COMPLAINTS_RECEIVED_2020-2024` and `COMPLAINTS_RECEIVED_2025-2026`
- **Size:** 637,007 complaints loaded (January 2020 to November 2026), 9 of the 51 original fields kept
- **Cleaning:** the incomplete last month is dropped, NHTSA clerical codes are removed from the text, and complaints shorter than 25 characters are discarded
- **Labels:** the 718 raw `COMPDESC` labels are grouped into 10 component classes. These cover about 84% of the unique complaints.
- **Duplicates:** a complaint (`ODINO`) can appear once per affected component. Stage 1 uses one row per complaint (361,647 complaints) so the same text never lands in both train and test. Stage 2 counts use one row per complaint and component.

The data is **downloaded automatically** by the notebook (Section 1), so no manual download is needed. The raw files are not stored in this repository.

**The 10 component classes:** ADAS & Safety, Airbags & Seat Belts, Brakes, Electrical System, Engine & Cooling, Fuel System, Powertrain, Steering, Suspension, Visibility & Lighting.

## Evaluation setup

All splits are **chronological**, not random, to mimic real use (the model only sees the past):

| Set | Period | Complaints (Stage 1) |
|---|---|---|
| Train | up to April 2025 | 263,824 |
| Validation | the 6 months before the test period | 32,420 |
| Test | November 2025 to October 2026 | 65,403 |

Vectorizers and encoders are fitted on the training set only. The test set is used once for the final evaluation.

## Results

### Stage 1: classification (test set, 10 classes)

| Model | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.754 | 0.758 | 0.754 |
| DistilBERT (120,000 training texts, 128 tokens, 1 epoch) | **0.770** | **0.777** | **0.770** |

![Normalized confusion matrix for DistilBERT on the test set](images/confusion_matrix_distilbert.png)

*Normalized confusion matrix (DistilBERT, test set). Airbags & Seat Belts is the easiest class (0.90). Fuel System is the weakest (0.64), mostly confused with Engine & Cooling and Electrical System, and Electrical System itself is often confused with ADAS & Safety and Engine & Cooling.*

For comparison, the same baseline on the 104 original NHTSA labels reaches only 0.417 accuracy and 0.288 macro-F1. The two runs are not strictly comparable (different label sets, and the merged run is also deduplicated), but they show why merging overlapping labels makes the classifier far more usable.

### Stage 2: one-step-ahead forecast (last 12 months, all 10 components)

Errors are in complaints per month (lower is better). The forecasts use the DistilBERT predictions as input.

| Model | MAE | RMSE | MAE vs. naive | RMSE vs. naive |
|---|---|---|---|---|
| Naive (next = last month) | 69.1 | 98.6 | – | – |
| Moving average (3 months) | 57.6 | 77.5 | 16.6% | 21.4% |
| Linear Regression | 53.9 | 72.7 | 22.0% | 26.2% |
| **Random Forest (pooled)** | **51.9** | 74.1 | **24.9%** | 24.8% |

The Random Forest beats the naive baseline in 10 of 10 components, Linear Regression in 9 of 10.

**How the Random Forest works:** it does not predict the count directly. It predicts the *ratio* of next month's count to last month's, from the earlier ratios, a 6-month rolling average, the calendar month and the component. The ratio is scale-free, so one model can be shared by all components (about ten times more training rows), and it is not capped at the highest value seen in training, which matters for growing components such as ADAS & Safety.

### Early-warning alarm

An alarm is raised when the actual monthly count is **greater than the forecast + 2σ**. σ is estimated out of sample (a forest trained without the last 12 training months, errors measured on those months), so the threshold is not too tight.

In the test period the rule raised **one alert**: *Engine & Cooling, August 2026* (1,481 complaints vs. a forecast of 1,150 and a threshold of 1,354), partly a rebound after an unusually low July.

![Engine & Cooling: monthly complaints, forecast and alert threshold](images/forecast_alert.png)

*Engine & Cooling: actual monthly complaints, the Random Forest forecast and the forecast + 2σ alert threshold. The dotted vertical line marks the start of the test period, and the red dot is the alert.*

## Repository structure

```
├── CarSignal_ML_Ayed.ipynb   # full pipeline: data loading, EDA, Stage 1, Stage 2, export
├── README.md
├── images/                   # figures used in this README
├── requirements.txt          # Python dependencies
└── .gitignore                # keeps raw data, checkpoints and outputs out of the repo
```

Outputs created when the notebook runs (not committed): `bert_predictions.csv`, `forecast_data.json`, `classifier.json`, `distilbert_results/`.

## How to run

**In Google Colab (recommended):** click the badge at the top, switch the runtime to a **GPU** (needed for DistilBERT), and run all cells. The notebook downloads the NHTSA data itself.

Approximate runtimes on a Colab GPU: DistilBERT training about 8 minutes, test prediction about 1 minute, inference on all complaints for Stage 2 about 5 minutes. The TF-IDF + Logistic Regression baseline trains on CPU.

**Locally:**

```bash
git clone https://github.com/Mdayd9/carsignal.git
cd carsignal
pip install -r requirements.txt
jupyter notebook CarSignal_ML_Ayed.ipynb
```

The data path in the notebook is `/content/nhtsa_data` (Colab). Change `DATA_DIR` in Section 1 for a local run. The last export cells use `google.colab.files`, so replace them with a plain file save outside Colab.

## Tested environment

| Component | Version |
|---|---|
| Platform | Google Colab, GPU runtime (Tesla T4) |
| Python | 3.13 |
| PyTorch | 2.14.1 (CUDA 13.0 build) |
| Transformers | 5.24.1 |
| scikit-learn | 1.6.1 |
| pandas / NumPy | 2.2.3 / 2.4.6 |
| Datasets | 5.0.1 |

Other versions may work, but these are the ones the reported results were produced with. Colab updates its packages over time, so pin these versions if you need to reproduce the numbers exactly.

## Dashboard export

The notebook exports two JSON files for a dashboard demo:

- **`forecast_data.json`**: monthly actuals, forecast and alert threshold per component, the next-month forecast, the list of alerts and the model metrics.
- **`classifier.json`**: the exported TF-IDF + Logistic Regression model (vocabulary, IDF weights, coefficients, intercepts), so a typed complaint can be classified in the browser without a Python server. DistilBERT is not exported because the baseline only needs a weighted sum of word scores.

## Limitations

- Labels come from NHTSA's component field, which is not a perfect ground truth. Complaints with several components keep only the first one in Stage 1.
- Only 10 components are covered, about 84% of the unique complaints. Tires, structure, latches and others are left out.
- Stage 2 inherits the classifier's errors. Part of an alert could come from misclassified complaints rather than a real increase.
- DistilBERT predictions for the training months are partly in-sample, so the history looks cleaner than the test months.
- DistilBERT was trained on a subsample for one epoch, and 37.7% of the texts are cut at 128 tokens. More data and epochs may widen the gap to the baseline.
- The 2σ rule is a heuristic and has **not been validated against recall data**. Because each forecast starts from the previous month, an unusually low month can make the next one look like a surge.
- Complaints are reported with a delay, so the most recent months are incomplete. The last month is removed.

## Outlook

- Cover the components outside the 10 classes, or keep the finer sub-components
- Validate alerts against NHTSA recall data to check if flagged months match real defect investigations
- Run the pipeline continuously on incoming complaints and raise alerts automatically
- Train DistilBERT on more data and for more epochs

## References and acknowledgements

- **Data:** NHTSA Office of Defects Investigation, vehicle owner complaints, https://www.nhtsa.gov/nhtsa-datasets-and-apis
- **Course material:** ReDI School course slides and notebooks, used as the basis for the project structure and methods
- **Libraries:** scikit-learn, Hugging Face Transformers and Datasets
- **Model:** Sanh et al. (2019), *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*, arXiv:1910.01108
- **Kaggle:** public notebooks on NHTSA complaint data were used for exploration only
- **AI assistants:** Claude, ChatGPT, Gemini and Perplexity were used for brainstorming, verifying methods, explaining concepts, debugging and improving wording. The analysis, design decisions, code runs and interpretation of results were done and checked by the author.

## Author

Connect with me on [LinkedIn](https://www.linkedin.com/in/ayedmohamed).
