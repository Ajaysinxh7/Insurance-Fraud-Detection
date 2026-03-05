# Insurance Fraud Detection System

End-to-end machine learning project for detecting fraudulent insurance claims with a Flask web interface and interactive dashboard.

## Project Structure

- `data/` – place your dataset here (e.g. `insurance_claims.csv`)
- `models/` – trained model artifacts (`fraud_model.pkl`, performance summary)
- `notebooks/` – Jupyter notebooks for EDA and experimentation
- `static/` – CSS and plots generated during training
- `templates/` – HTML templates for Flask (`index.html`, `result.html`, `dashboard.html`)
- `app.py` – Flask application (prediction API and dashboard)
- `train_model.py` – model training, evaluation, and saving
- `requirements.txt` – Python dependencies

## Dataset Requirements

Place a CSV file at `data/insurance_claims.csv` with at least the following columns:

- `claim_id`
- `customer_id`
- `policy_type` (e.g. Auto, Health, Property)
- `claim_amount`
- `policy_coverage`
- `incident_type`
- `incident_location`
- `date_of_claim`
- `policy_start_date`
- `num_previous_claims`
- `police_report` (Yes/No)
- `witness_present` (Yes/No)
- `fraud_reported` (target: 0 = genuine, 1 = fraud)

Additional columns will be ignored or used automatically where relevant.

## Features & Pipeline

- Data cleaning (missing values, duplicates)
- Categorical encoding (one-hot)
- Numeric scaling (standardization)
- Class imbalance handling with SMOTE and class weights
- Feature engineering:
  - Claim frequency per customer
  - Claim amount / policy coverage ratio
  - Days between policy start and claim
  - Time since last claim
  - Composite risk score
- Models trained:
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
  - XGBoost
- Metrics:
  - Accuracy, Precision, Recall, F1-score
  - ROC-AUC, ROC curves
  - Confusion matrices

The best model is selected based on F1-score (with ROC-AUC as tiebreaker) and saved as `models/fraud_model.pkl`. The saved pipeline includes preprocessing and the classifier, so the Flask app can call `predict_proba` directly on raw form input.

## Threshold Optimization

The decision threshold was optimized using 5-fold cross-validation to maximize F1-score. The optimal threshold (0.28) increased fraud recall from 0.79 to 0.89 while maintaining acceptable precision (0.79).

## 🚀 Step-by-Step Installation & Setup Guide

Follow these steps to clone, set up, and run the project on your local machine.

### Prerequisites

Make sure you have the following installed before you begin:

| Tool       | Version   | Download Link                                  |
| ---------- | --------- | ---------------------------------------------- |
| **Python** | 3.9 – 3.12 | [python.org/downloads](https://www.python.org/downloads/) |
| **Git**    | Any       | [git-scm.com](https://git-scm.com/)           |
| **pip**    | (bundled with Python) | —                                   |

> **Tip:** During the Python installer on Windows, check **"Add Python to PATH"** so you can run `python` from any terminal.

---

### Step 1 – Clone the Repository

Open a terminal (Command Prompt, PowerShell, or Terminal on macOS/Linux) and run:

```bash
git clone https://github.com/Ajaysinxh7/Insurance-Fraud-Detection.git
cd Insurance-Fraud-Detection
```

---

### Step 2 – Create a Virtual Environment

A virtual environment keeps project dependencies isolated from your system Python.

**Windows (PowerShell / CMD):**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> After activation you should see `(.venv)` at the start of your terminal prompt.

---

### Step 3 – Install Dependencies

With the virtual environment activated, install all required packages:

```bash
pip install -r requirements.txt
```

This installs Flask, pandas, scikit-learn, XGBoost, SHAP, and other libraries listed in `requirements.txt`.

---

### Step 4 – Add Your Dataset

Place your insurance claims CSV file at:

```
data/insurance_claims.csv
```

> Create the `data/` folder if it doesn't exist:
> ```bash
> mkdir data
> ```

The CSV must include the columns listed in the [Dataset Requirements](#dataset-requirements) section above.

---

### Step 5 – Train the Model

Run the training script to preprocess data, train multiple models, and save the best one:

```bash
python train_model.py
```

**What this does:**
- Generates EDA plots in `static/plots/`
- Trains Logistic Regression, Random Forest, Gradient Boosting, and XGBoost models
- Evaluates all models and selects the best one based on F1-score
- Saves the winning model pipeline to `models/fraud_model.pkl`
- Saves the optimized decision threshold to `models/optimal_threshold.pkl`

> ⏱️ Training may take a few minutes depending on dataset size and your hardware.

---

### Step 6 – Run the Flask Application

Start the web server:

```bash
python app.py
```

You should see output similar to:

```
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5000
```

---

### Step 7 – Open the App in Your Browser

Navigate to the following URLs:

| Page          | URL                            | Description                                                  |
| ------------- | ------------------------------ | ------------------------------------------------------------ |
| **Home**      | http://localhost:5000          | Submit claim details and get a fraud risk prediction          |
| **Dashboard** | http://localhost:5000/dashboard | View fraud distribution charts, policy-type breakdowns, and claim amount statistics |

---

### Step 8 – Stop the Server

Press `Ctrl + C` in the terminal to stop the Flask development server.

---

## 🔧 Troubleshooting

| Problem                                         | Solution                                                                                                                  |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'pandas'`  | Make sure your virtual environment is **activated** before running `pip install -r requirements.txt` and `python app.py`.  |
| `FileNotFoundError: .../fraud_model.pkl`          | You need to train the model first — run `python train_model.py`.                                                          |
| `FileNotFoundError: .../insurance_claims.csv`     | Place your dataset CSV at `data/insurance_claims.csv`.                                                                    |
| `python` command not found                        | Use `python3` instead (common on macOS/Linux), or add Python to your system PATH.                                         |
| Port 5000 already in use                          | Set a different port: `set PORT=8080 && python app.py` (Windows) or `PORT=8080 python app.py` (macOS/Linux).              |

---

## 📝 Notes & Extensions

- For deeper explainability (e.g. SHAP values) or model retraining flows, extend `train_model.py` and add new routes/templates as needed.
- For batch predictions, you can add a CSV upload form that reads records into a DataFrame, applies the loaded model, and returns results for download.
- To deploy to production, consider using **Gunicorn** (already in `requirements.txt`) behind a reverse proxy like Nginx.
