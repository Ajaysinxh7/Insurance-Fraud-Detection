import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from train_model import preprocess_and_engineer_features
import shap
import matplotlib.pyplot as plt
from flask import Flask, render_template, request
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"
DATA_PATH = BASE_DIR / "data" / "insurance_claims.csv"
PLOTS_DIR = BASE_DIR / "static" / "plots"
PLOTS_DIR.mkdir(exist_ok=True, parents=True)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            f"Run 'python train_model.py' to train and save the model first."
        )
    return joblib.load(MODEL_PATH)


app = Flask(__name__)
model = None


def get_model():
    """Lazy-load the trained model the first time it is needed."""
    global model
    if model is None:
        model = load_model()
    return model


def get_risk_level(probability: float) -> str:
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


def _is_tree_based_classifier(clf) -> bool:
    return isinstance(clf, (GradientBoostingClassifier, RandomForestClassifier, XGBClassifier))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    model = get_model()

    # Extract form fields; names must match template
    form = request.form
    claim_id_str = form.get("claim_id", "0")
    
    # Always load the dataset to guarantee all columns the model expects
    df_all = pd.read_csv(DATA_PATH)
    
    # Try to use claim_id as a row index; otherwise fall back to first row
    try:
        idx = int(claim_id_str)
        idx = idx % len(df_all)
    except (ValueError, TypeError):
        idx = 0
    
    row_df = df_all.iloc[[idx]].copy().reset_index(drop=True)
        
    # Override the dataset row with fields from the UI form where they align
    if form.get("claim_amount"):
        row_df["total_claim_amount"] = float(form.get("claim_amount", 0) or 0)
    if form.get("policy_coverage"):
        row_df["policy_coverage"] = float(form.get("policy_coverage", 0) or 0)
    if form.get("incident_type"):
        row_df["incident_type"] = form.get("incident_type", "")
    if form.get("incident_location"):
        row_df["incident_location"] = form.get("incident_location", "")
    if form.get("policy_type"):
        row_df["policy_type"] = form.get("policy_type", "")
    if form.get("num_previous_claims"):
        row_df["num_previous_claims"] = int(form.get("num_previous_claims", 0) or 0)
    if form.get("police_report"):
        row_df["police_report_available"] = form.get("police_report", "")
    if form.get("witness_present"):
        row_df["witnesses"] = 1 if form.get("witness_present") == "Yes" else 0
    if form.get("date_of_claim"):
        row_df["date_of_claim"] = form.get("date_of_claim")
    if form.get("policy_start_date"):
        row_df["policy_start_date"] = form.get("policy_start_date")
        
    # Now apply feature engineering (skip target column check for prediction)
    engineered_df = preprocess_and_engineer_features(row_df, require_target=False)

    # Drop target and IDs just like in train_model
    drop_cols = ["fraud_reported", "claim_id", "customer_id"]
    for col in drop_cols:
        if col in engineered_df.columns:
            engineered_df = engineered_df.drop(columns=[col])
    
    # Also drop any date columns that aren't numeric features
    for col in engineered_df.columns:
        if engineered_df[col].dtype == "datetime64[ns]":
            engineered_df = engineered_df.drop(columns=[col])
            
    input_df = engineered_df



    # The saved model should encapsulate preprocessing + classifier.
    proba = model.predict_proba(input_df)[:, 1][0]
    
    with open("models/optimal_threshold.txt") as f:
        threshold = float(f.read().strip())

    prediction = int(proba >= threshold)
    risk_level = get_risk_level(proba)

    result_label = "Fraudulent (High Risk)" if prediction == 1 else "Genuine (Low Risk)"

    # SHAP-based local explanation for this single prediction
    top_features = []
    try:
        if hasattr(model, "named_steps") and "preprocessor" in model.named_steps and "clf" in model.named_steps:
            preprocessor = model.named_steps["preprocessor"]
            clf = model.named_steps["clf"]

            # Transform input using the same preprocessing as the model
            X_trans_raw = preprocessor.transform(input_df)
            X_trans = X_trans_raw.toarray() if hasattr(X_trans_raw, "toarray") else np.array(X_trans_raw)

            # Feature names after preprocessing (handles OneHotEncoder etc.)
            feature_names = preprocessor.get_feature_names_out()

            if _is_tree_based_classifier(clf):
                explainer = shap.TreeExplainer(clf)
                shap_values = explainer.shap_values(X_trans)

                # Handle list output (e.g. for some tree models) vs array
                if isinstance(shap_values, list):
                    shap_row = shap_values[1][0]
                else:
                    shap_row = shap_values[0]
            else:
                # Fallback to KernelExplainer for non-tree models
                background = X_trans
                f = lambda x: clf.predict_proba(x)[:, 1]
                explainer = shap.KernelExplainer(f, background)
                shap_values = explainer.shap_values(X_trans, nsamples=100)
                shap_row = shap_values[0]

            shap_row = np.array(shap_row)
            abs_vals = np.abs(shap_row)
            top_idx = np.argsort(-abs_vals)[:5]

            # Prepare data for template
            for idx in top_idx:
                value = float(shap_row[idx])
                direction = "increases" if value > 0 else "decreases" if value < 0 else "neutral"
                top_features.append(
                    {
                        "name": str(feature_names[idx]),
                        "shap_value": value,
                        "direction": direction,
                    }
                )

            # Create SHAP bar chart for this single prediction
            sorted_idx = top_idx[::-1]  # show highest impact at top
            sorted_values = shap_row[sorted_idx]
            sorted_names = [str(feature_names[i]) for i in sorted_idx]
            colors = ["#d62728" if v > 0 else "#1f77b4" for v in sorted_values]

            plt.figure(figsize=(8, 4))
            plt.barh(range(len(sorted_values)), sorted_values, color=colors)
            plt.yticks(range(len(sorted_values)), sorted_names)
            plt.xlabel("SHAP value (impact on fraud risk)")
            plt.title("Top Feature Impacts for This Claim")
            plt.tight_layout()
            shap_path = PLOTS_DIR / "shap_output.png"
            plt.savefig(shap_path, dpi=120)
            plt.close()
    except Exception:
        # If anything goes wrong with SHAP, continue without explanation
        top_features = []

    return render_template(
        "result.html",
        probability=f"{proba:.3f}",
        risk_level=risk_level,
        result_label=result_label,
        top_features=top_features,
    )


def _compute_dashboard_data():
    if not DATA_PATH.exists():
        return {}

    df = pd.read_csv(DATA_PATH)
    target_col = "fraud_reported"
    if target_col not in df.columns:
        return {}
        
    y_raw = df[target_col].astype(str).str.strip().str.lower()
    mapping = {"y": 1, "yes": 1, "true": 1, "1": 1, "n": 0, "no": 0, "false": 0, "0": 0}
    df[target_col] = y_raw.map(mapping)

    summary = {}

    # Fraud vs Non-Fraud distribution
    value_counts = df[target_col].value_counts(normalize=True).sort_index()
    summary["fraud_distribution"] = {
        "labels": ["Genuine (0)", "Fraudulent (1)"],
        "values": [float(value_counts.get(0, 0) * 100), float(value_counts.get(1, 0) * 100)],
    }

    # Fraud percentage by policy type
    if "incident_type" in df.columns:
        policy_stats = (
            df.groupby("incident_type")[target_col]
            .mean()
            .sort_values(ascending=False)
        )
        summary["fraud_by_policy_type"] = {
            "labels": policy_stats.index.tolist(),
            "values": [float(v * 100) for v in policy_stats.values],
        }

    # Claim amount distribution summary
    amount_col = "total_claim_amount" if "total_claim_amount" in df.columns else "claim_amount"
    if amount_col in df.columns:
        summary["claim_amount"] = {
            "min": float(df[amount_col].min()),
            "max": float(df[amount_col].max()),
            "mean": float(df[amount_col].mean()),
            "median": float(df[amount_col].median()),
        }

    return summary


@app.route("/dashboard")
def dashboard():
    dashboard_data = _compute_dashboard_data()
    return render_template("dashboard.html", dashboard_data=dashboard_data)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)

