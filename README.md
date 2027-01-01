# 🛡️ Fraud Detection & Transaction Risk Scoring

A practical machine learning project for spotting suspicious credit card transactions, assigning risk scores, and building a review queue for investigators.

The goal is not to automatically block payments. Think of it as a second pair of eyes that helps a fraud team decide what to review first.

## ✨ What this project does

- Cleans and checks highly imbalanced transaction data.
- Compares class weighting, undersampling, SMOTE, tree models, and boosting models.
- Tunes the decision threshold instead of relying on the default `0.5`.
- Turns model output into simple risk levels and an investigation queue.
- Includes a batch prediction tool and a Streamlit dashboard.
- Adds calibration checks, drift monitoring, explainability, tests, and CI.

## 📊 Results at a glance

The active model is an **Extra Trees classifier** with a decision threshold of **0.3783**. It was tested in two ways:

| Metric | Random split | Time split |
|---|---:|---:|
| Precision | 94.8% (88–100%) | 92.7% (84–100%) |
| Recall | 77.5% (68–87%) | 73.1% (60–85%) |
| F1 score | 85.3% (78–91%) | **81.7%** (72–89%) |
| PR-AUC | 82.3% | 77.8% |
| Fraud cases in the test set | 71 | 52 |

Ranges are 95% bootstrap intervals.

**Use the time split as the realistic estimate.** With a random split, the model also learns from transactions that happened *after* the ones it is tested on. In real use it only has the past.

In a stricter check, the model was retrained every six hours on day two and tested on the next six hours:

| Model | F1 over 201 fraud cases | Lowest and highest period |
|---|---:|---:|
| Extra Trees | **77.7%** | 60.9–83.1% |
| XGBoost | 75.9% | 61.8–81.8% |
| Logistic regression | 63.9% | 44.4–70.5% |

What this means:

- **Expect an F1 score of roughly 78–82%, not 85%.** Results also change a lot from one period to the next.
- **Tree models clearly beat logistic regression.** The gap between Extra Trees and XGBoost is too small to call a winner.
- **About one in four fraud cases is missed.** On the random test set, the 55 detected cases cover 5,762 of 9,241 in fraud value (62%), so the missed cases tend to be larger.
- **The data changes quickly.** 14 of 29 features shift noticeably (PSI of 0.10 or more) between the training period and the last transactions.

The project aimed for an F1 score above 90% and did not reach it. Validation scores were higher than test scores because the model and threshold were chosen on that same validation data.

## 💳 Dataset

This project uses the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

Download `creditcard.csv` and place it here:

```text
Data/creditcard.csv
```

The raw data contains 284,807 transactions and only 492 fraud cases. Exact duplicates are removed before splitting the data to reduce leakage.

## 🚀 Quick start

You need Python 3.10 or newer. Python 3.12 is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
```

Build the main project artifacts, in this order:

```powershell
.\.venv\Scripts\python.exe scripts\run_eda.py
.\.venv\Scripts\python.exe scripts\train_baseline.py
.\.venv\Scripts\python.exe scripts\train_model_comparison.py
.\.venv\Scripts\python.exe scripts\optimize_threshold.py
.\.venv\Scripts\python.exe scripts\tune_advanced_models.py
.\.venv\Scripts\python.exe scripts\promote_tuned_model.py
```

The last two steps are required to get the model in the results table. Without them, the active model is a Random Forest with a threshold of 0.194 and a test F1 score of 75.0%.

Then run the checks behind the time split, calibration, and drift results:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_out_of_time.py
.\.venv\Scripts\python.exe scripts\check_calibration.py
.\.venv\Scripts\python.exe scripts\monitor_drift.py
```

The full run takes about ten minutes on a laptop.

## 🖥️ Run the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

The dashboard includes:

- A quick performance overview.
- A filterable investigation queue.
- Model and threshold comparisons.
- Feature importance and drift checks.
- CSV upload for batch predictions.

## 📁 Score a CSV file

Your CSV needs `Time`, `V1` through `V28`, and `Amount`. The `Class` column is optional.

```powershell
.\.venv\Scripts\python.exe scripts\predict_transactions.py `
  --input Data\creditcard.csv `
  --output data\predictions\scored_transactions.csv
```

Each transaction receives a model score, risk score, risk level, predicted class, and suggested action.

## 🚦 Risk levels

The model score is multiplied by 100 to make it easier to read. On the random test set the scores are close to real fraud rates (66 expected versus 71 actual cases), but very few transactions score in the middle range, so do not read them as exact probabilities.

| Risk level | Score | Suggested action |
|---|---:|---|
| Low | 0–37.83 | Process normally |
| Medium | 37.83–58.56 | Enhanced monitoring |
| High | 58.56–79.28 | Manual review |
| Critical | 79.28–100 | Priority investigation |

Medium, High, and Critical all count as alerts and appear in the investigation queue. The precision and recall above assume every alert is reviewed.

## ☁️ Deploy on Streamlit Community Cloud

The trained model and generated reports are intentionally kept out of Git. Package them into one deployment bundle:

```powershell
.\.venv\Scripts\python.exe scripts\package_streamlit_artifacts.py
```

This creates:

```text
outputs/streamlit_artifacts.zip
```

Upload that ZIP as an asset in a GitHub Release. Do not use the release page or GitHub's automatic source-code ZIP—the dashboard needs the direct asset download URL.

Create an app at [Streamlit Community Cloud](https://share.streamlit.io) with:

```text
Repository : Salajalaludin/creditcard-fraud-detection
Branch     : main
Main file  : dashboard/app.py
Python     : 3.12
```

Add these values under **Advanced settings → Secrets**:

```toml
ARTIFACT_URL = "https://github.com/Salajalaludin/creditcard-fraud-detection/releases/download/v1.0.0/streamlit_artifacts.zip"
ARTIFACT_SHA256 = "SHA256_PRINTED_BY_THE_PACKAGE_SCRIPT"
```

The dashboard downloads the bundle at startup and verifies its checksum before loading the model.

## ✅ Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The current test suite has 22 passing tests. GitHub Actions runs the tests again after each push or pull request.

## 🗂️ Project structure

```text
dashboard/              Streamlit app
notebooks/              Project notebooks 01–10
scripts/                Training, evaluation, and deployment commands
src/fraud_detection/    Reusable Python code
tests/                  Unit tests
models/                 Local model and threshold files
reports/                Local metrics and charts
data/predictions/       Local scores and investigation queue
```

Large datasets, trained models, generated reports, deployment ZIP files, and presentation outputs are ignored by Git.

## 🧪 Extra experiments

The repository also includes optional scripts for:

- Isolation Forest anomaly detection (`train_anomaly_detection.py`).
- Permutation feature importance (`explain_model.py`).

These scripts are useful for exploration, but they are not required to run the dashboard.

## ⚠️ Limitations

- The dataset covers only about two days of transactions, so the time split tests hours, not weeks or months.
- Each test set has only 52–71 fraud cases. Small differences between models can be chance.
- The model settings were chosen on a random split that includes some later transactions, so even the time split may look slightly too good.
- The active threshold maximizes F1. It does not minimize business cost.
- Most features are anonymous PCA components, so business explanations are limited.
- Customer, merchant, device, location, and transaction-history features are missing.
- The business costs in the simulation are example assumptions.
- The model still needs validation on truly new future data before real-world use.

## 📝 Final note

This is a portfolio and learning project, not a production fraud-blocking system. Its safest use is to rank transactions for human investigation and make the review process more focused.
