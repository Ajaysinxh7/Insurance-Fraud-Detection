# 🛡️ Insurance Fraud Detection System

An end-to-end **Machine Learning** web application that detects fraudulent insurance claims. The system trains multiple ML models, selects the best performer, and serves real-time predictions through a modern Flask-based web interface with SHAP-powered explainability.

---

## 📌 Project Overview

Insurance fraud is a major problem costing the industry billions annually. This project builds an intelligent system that:

- **Ingests** raw insurance claim data (CSV)
- **Engineers** meaningful features from the data (e.g., claim frequency, claim-to-coverage ratio, days between policy start and claim)
- **Trains & compares** four different ML models to find the best fraud detector
- **Optimizes** the decision threshold using cross-validation for maximum recall
- **Serves predictions** via a sleek web UI where users enter claim details and get instant fraud risk assessments
- **Explains** each prediction using SHAP (SHapley Additive exPlanations) values, showing which features drove the decision
- **Visualizes** fraud statistics on an analytics dashboard

---

## 🧠 How It Works

### Data Pipeline

```
Raw CSV → Cleaning → Feature Engineering → Train/Test Split → Model Training → Best Model Saved
```

1. **Data Cleaning** — removes duplicates, handles missing values
2. **Feature Engineering** — creates powerful derived features:
   - `claim_frequency_per_customer` — how many claims a customer has made
   - `claim_to_coverage_ratio` — claim amount relative to policy coverage (higher = suspicious)
   - `days_between_policy_and_claim` — very short gaps may indicate fraud
   - `days_since_last_claim` — frequent claims are a red flag
   - `risk_score` — composite heuristic risk indicator
3. **Preprocessing Pipeline** — standard scaling for numeric features, one-hot encoding for categorical features
4. **Class Imbalance Handling** — uses `class_weight="balanced"` and `scale_pos_weight` to handle skewed fraud/non-fraud distribution

### ML Models Trained

| Model                  | Key Characteristics                              |
| ---------------------- | ------------------------------------------------ |
| **Logistic Regression** | Linear baseline, fast, interpretable             |
| **Random Forest**       | Ensemble of 200 decision trees, handles non-linear patterns |
| **Gradient Boosting**   | Sequential boosting, strong on tabular data      |
| **XGBoost**             | 300 estimators, learning rate 0.05, regularized   |

- All models are evaluated using **5-fold Stratified Cross-Validation**
- The **best model is selected based on F1-score** (with ROC-AUC as tiebreaker)
- The winner is saved as a complete sklearn Pipeline (`preprocessing + classifier`)

### Threshold Optimization

Instead of using the default 0.5 threshold, the system uses **5-fold cross-validation** to find the optimal probability threshold that:
- Maximizes **F1-score**, OR
- Achieves **≥ 85% recall** while maximizing precision

This significantly improves fraud detection recall (e.g., from 0.79 → 0.89).

### Prediction & Explainability

When a user submits a claim through the web form:
1. The form data is combined with the original dataset structure
2. Feature engineering is applied (same pipeline as training)
3. The trained model produces a **fraud probability**
4. The optimized threshold determines **Fraud / Genuine**
5. **SHAP values** highlight the top 5 features that influenced the decision

---

## 🛠️ Technology Stack

| Category           | Technology                                                   |
| ------------------ | ------------------------------------------------------------ |
| **Language**        | Python 3.9+                                                 |
| **Web Framework**   | Flask                                                       |
| **ML Libraries**    | scikit-learn, XGBoost, imbalanced-learn                     |
| **Explainability**  | SHAP (SHapley Additive exPlanations)                        |
| **Data Processing** | pandas, NumPy                                               |
| **Visualization**   | matplotlib, seaborn                                         |
| **Frontend**        | HTML5, CSS3, Bootstrap 5, JavaScript                        |
| **UI Components**   | Flatpickr (date picker), Google Material Icons, Google Fonts |
| **Serialization**   | joblib (model persistence)                                  |
| **Production Server** | Gunicorn (WSGI)                                           |

---

## 📁 Project Structure

```
Insurance-Fraud-Detection/
├── app.py                  # Flask application (routes, prediction, dashboard)
├── train_model.py          # Model training, evaluation, threshold optimization
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── data/
│   └── insurance_claims.csv    # Input dataset (user-provided)
│
├── models/
│   ├── fraud_model.pkl             # Saved best model (pipeline)
│   ├── optimal_threshold.txt       # Optimized decision threshold
│   └── model_performance_summary.csv  # Metrics for all trained models
│
├── static/
│   ├── style.css               # Custom CSS styles
│   └── plots/                  # Auto-generated charts
│       ├── fraud_distribution.png
│       ├── claim_amount_distribution.png
│       ├── correlation_heatmap.png
│       ├── fraud_by_policy_type.png
│       ├── roc_*.png               # ROC curves per model
│       ├── cm_*.png                # Confusion matrices per model
│       ├── cross_validation_comparison.png
│       ├── threshold_optimization.png
│       └── shap_output.png         # SHAP chart for latest prediction
│
├── templates/
│   ├── index.html          # Home page — claim input form + live risk preview
│   ├── result.html         # Prediction result page with SHAP explanations
│   └── dashboard.html      # Analytics dashboard with fraud statistics
│
└── notebooks/
    └── *.ipynb             # Jupyter notebooks for EDA and experimentation
```

---

## 📊 Key Features

### 🏠 Home Page (`/`)
- Clean, dark-themed form for entering claim details
- **Live Risk Preview** — estimates fraud probability in real-time as you type
- Animated ring indicator and color-coded risk meter (green → yellow → red)
- Date proximity warning when claim date is too close to policy start

### 📈 Prediction Result (`/predict`)
- Shows fraud probability, risk level (Low / Medium / High), and verdict
- **SHAP Feature Importance** chart — visual breakdown of why the model made its decision
- Top 5 features listed with direction of impact (increases/decreases fraud risk)

### 📊 Analytics Dashboard (`/dashboard`)
- Fraud vs. Non-Fraud distribution
- Fraud rates by incident type
- Claim amount statistics (min, max, mean, median)

---

## 📋 Dataset Requirements

Place a CSV file at `data/insurance_claims.csv` with at least these columns:

| Column              | Description                          | Example Values        |
| ------------------- | ------------------------------------ | --------------------- |
| `claim_id`          | Unique identifier for each claim     | `CLM001`, `1`, `2`    |
| `customer_id`       | Unique identifier for each customer  | `CUST001`, `101`      |
| `policy_type`       | Type of insurance policy             | Auto, Health, Property|
| `claim_amount`      | Dollar amount of the claim           | 5000, 12000           |
| `policy_coverage`   | Dollar amount of policy coverage     | 50000, 100000         |
| `incident_type`     | Type of incident                     | Collision, Theft, Fire|
| `incident_location` | Where the incident occurred          | New York, Chicago     |
| `date_of_claim`     | Date the claim was filed             | 2024-01-15            |
| `policy_start_date` | Date the policy was started          | 2023-06-01            |
| `num_previous_claims` | Number of prior claims by customer | 0, 1, 5              |
| `police_report`     | Was a police report filed?           | Yes, No               |
| `witness_present`   | Was a witness present?               | Yes, No               |
| `fraud_reported`    | **Target** — is the claim fraudulent?| 0 (Genuine), 1 (Fraud)|

Additional columns will be used automatically if present.

---

## 📉 Model Performance Metrics

Each model is evaluated on:

| Metric        | What It Measures                                    |
| ------------- | --------------------------------------------------- |
| **Accuracy**  | Overall correct predictions                         |
| **Precision** | Of predicted frauds, how many were actually fraud   |
| **Recall**    | Of actual frauds, how many were correctly detected  |
| **F1-Score**  | Harmonic mean of precision and recall               |
| **ROC-AUC**   | Model's ability to distinguish fraud from genuine   |

All metrics are computed on a held-out test set (80/20 stratified split) and via 5-fold cross-validation.

---

## 🚀 Step-by-Step Setup Guide

Follow these steps to set up and run the project on your local machine.

### Prerequisites

| Tool       | Version    | Download Link                                          |
| ---------- | ---------- | ------------------------------------------------------ |
| **Python** | 3.9 – 3.12 | [python.org/downloads](https://www.python.org/downloads/) |
| **Git**    | Any        | [git-scm.com](https://git-scm.com/)                   |
| **pip**    | (comes with Python) | —                                             |

> **Windows Tip:** During Python installation, check **"Add Python to PATH"** so you can run `python` from any terminal.

---

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Ajaysinxh7/Insurance-Fraud-Detection.git
cd Insurance-Fraud-Detection
```

---

### Step 2 — Create a Virtual Environment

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

> ✅ You should see `(.venv)` at the beginning of your terminal prompt after activation.

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages: Flask, scikit-learn, XGBoost, SHAP, pandas, matplotlib, etc.

---

### Step 4 — Add Your Dataset

Create the `data/` directory and place your CSV file:

```bash
mkdir data
```

Copy your `insurance_claims.csv` file into the `data/` folder. See the [Dataset Requirements](#-dataset-requirements) section above for the required columns.

---

### Step 5 — Train the Model

```bash
python train_model.py
```

**What happens during training:**
1. Loads and cleans the dataset
2. Engineers new features (claim frequency, risk scores, etc.)
3. Generates EDA plots and saves them to `static/plots/`
4. Trains 4 models with 5-fold cross-validation
5. Selects the best model based on F1-score
6. Optimizes the decision threshold
7. Saves the model to `models/fraud_model.pkl`
8. Saves the threshold to `models/optimal_threshold.txt`

> ⏱️ Training typically takes 2–5 minutes depending on dataset size.

---

### Step 6 — Run the Application

```bash
python app.py
```

You should see:
```
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5000
```

---

### Step 7 — Use the Application

Open your browser and navigate to:

| Page               | URL                               | Description                                    |
| ------------------ | --------------------------------- | ---------------------------------------------- |
| **Home**           | http://localhost:5000             | Enter claim details and get fraud prediction   |
| **Dashboard**      | http://localhost:5000/dashboard   | View fraud statistics and model insights       |

---

### Step 8 — Stop the Server

Press `Ctrl + C` in the terminal to stop the Flask server.

---

## 🔧 Troubleshooting

| Problem                                          | Solution                                                                                     |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError: No module named 'pandas'`  | Activate your virtual environment first, then run `pip install -r requirements.txt`          |
| `FileNotFoundError: .../fraud_model.pkl`         | Train the model first with `python train_model.py`                                           |
| `FileNotFoundError: .../insurance_claims.csv`    | Place your dataset at `data/insurance_claims.csv`                                            |
| `python` command not found                       | Use `python3` (macOS/Linux) or add Python to your system PATH                                |
| Port 5000 already in use                         | Use a different port: `set PORT=8080 && python app.py` (Win) or `PORT=8080 python app.py`    |
| Virtual environment won't activate (PowerShell)  | Run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` and try again     |

---

## 📝 Future Enhancements

- **SMOTE** — re-enable synthetic oversampling for improved class balance handling
- **Hyperparameter Tuning** — add GridSearchCV or Optuna for automated tuning
- **Batch Predictions** — CSV upload for bulk fraud screening
- **Deployment** — containerize with Docker, deploy to AWS/GCP/Heroku using Gunicorn
- **Advanced Explainability** — global SHAP summary plots, LIME integration
- **User Authentication** — add login for secure access to dashboards

---

## 👨‍💻 Authors

- **Ajay Singh** — [GitHub](https://github.com/Ajaysinxh7)

---

## 📄 License

This project is for educational and demonstration purposes.
