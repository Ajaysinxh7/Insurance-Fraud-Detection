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

## Setup & Usage

1. **Create and activate a virtual environment (recommended)**.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Add your dataset to `data/insurance_claims.csv` following the schema above.

4. Train and evaluate models, generate plots, and save the best model:

   ```bash
   python train_model.py
   ```

   This will:
   - Generate EDA plots in `static/plots/`
   - Train multiple models and compute metrics
   - Save the best model to `models/fraud_model.pkl`

5. Run the Flask app:

   ```bash
   python app.py
   ```

6. Open `http://localhost:5000` in your browser:
   - Home page: submit claim details and get fraud risk prediction
   - `/dashboard`: view fraud vs non-fraud distribution, fraud by policy type, and claim amount stats

## Notes & Extensions

- For deeper explainability (e.g. SHAP values) or model retraining flows, extend `train_model.py` and add new routes/templates as needed.
- For batch predictions, you can add a CSV upload form that reads records into a DataFrame, applies the loaded model, and returns results for download.

