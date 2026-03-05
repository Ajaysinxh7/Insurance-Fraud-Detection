import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
    f1_score,
    recall_score,
    precision_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "insurance_claims.csv"
MODELS_DIR = BASE_DIR / "models"
PLOTS_DIR = BASE_DIR / "static" / "plots"
MODELS_DIR.mkdir(exist_ok=True, parents=True)
PLOTS_DIR.mkdir(exist_ok=True, parents=True)


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            f"Place your insurance claims CSV there with the required columns."
        )
    df = pd.read_csv(DATA_PATH)
    return df


def preprocess_and_engineer_features(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    df = df.copy()

    # Basic cleansing
    df = df.drop_duplicates()

    # Standardize target column name (only required during training)
    if require_target and "fraud_reported" not in df.columns:
        raise ValueError("Dataset must contain 'fraud_reported' column as target (0/1).")

    # Handle missing values in obvious ID columns
    for col in ["claim_id", "customer_id"]:
        if col in df.columns:
            df[col] = df[col].fillna(f"unknown_{col}")

    # Parse dates if present
    for col in ["date_of_claim", "policy_start_date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # Feature engineering
    if "customer_id" in df.columns and "date_of_claim" in df.columns:
        df = df.sort_values(["customer_id", "date_of_claim"])
        df["claim_frequency_per_customer"] = (
            df.groupby("customer_id").cumcount() + 1
        )
        df["days_since_last_claim"] = (
            df.groupby("customer_id")["date_of_claim"].diff().dt.days
        )
        df["days_since_last_claim"] = df["days_since_last_claim"].fillna(
            df["days_since_last_claim"].median()
        )
    else:
        df["claim_frequency_per_customer"] = df.get("num_previous_claims", 0)
        df["days_since_last_claim"] = df.get("num_previous_claims", 0)

    if "policy_start_date" in df.columns and "date_of_claim" in df.columns:
        df["days_between_policy_and_claim"] = (
            (df["date_of_claim"] - df["policy_start_date"]).dt.days
        )
    else:
        df["days_between_policy_and_claim"] = np.nan

    if "claim_amount" in df.columns and "policy_coverage" in df.columns:
        df["claim_to_coverage_ratio"] = df["claim_amount"] / df["policy_coverage"].replace(
            {0: np.nan}
        )
    else:
        df["claim_to_coverage_ratio"] = np.nan

    # Risk score (simple heuristic)
    df["risk_score"] = 0
    if "num_previous_claims" in df.columns:
        df["risk_score"] += df["num_previous_claims"].fillna(0)
    if "claim_amount" in df.columns:
        df["risk_score"] += (df["claim_amount"].fillna(0) / (df["claim_amount"].median() or 1))
    if "police_report" in df.columns:
        df["risk_score"] += df["police_report"].astype(str).str.lower().isin(
            ["yes", "y", "true", "1"]
        ).astype(int)

    # Fill remaining numeric NaNs
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # Fill categorical NaNs
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    df[categorical_cols] = df[categorical_cols].fillna("Unknown")

    return df


def build_preprocessing_pipeline(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features


def evaluate_model(name, model, X_test, y_test, results):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n{name} Performance:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    results[name] = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }

    # ROC curve plot
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"roc_{name.lower().replace(' ', '_')}.png", dpi=120)
    plt.close()

    # Confusion matrix plot
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"cm_{name.lower().replace(' ', '_')}.png", dpi=120)
    plt.close()


def optimize_thresholds(pipeline, X, y, cv):
    print("\n--- Threshold Optimization for Best Model ---")
    thresholds = np.arange(0.1, 0.9, 0.01)
    
    fold_results = {thresh: {'f1': [], 'recall': [], 'precision': []} for thresh in thresholds}
    
    for train_idx, val_idx in cv.split(X, y):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        pipeline.fit(X_tr, y_tr)
        y_probs = pipeline.predict_proba(X_val)[:, 1]
        
        for thresh in thresholds:
            y_pred = (y_probs >= thresh).astype(int)
            fold_results[thresh]['f1'].append(f1_score(y_val, y_pred, zero_division=0))
            fold_results[thresh]['recall'].append(recall_score(y_val, y_pred, zero_division=0))
            fold_results[thresh]['precision'].append(precision_score(y_val, y_pred, zero_division=0))

    results_list = []
    for thresh in thresholds:
        results_list.append({
            'Threshold': thresh,
            'Mean F1': np.mean(fold_results[thresh]['f1']),
            'Mean Recall': np.mean(fold_results[thresh]['recall']),
            'Mean Precision': np.mean(fold_results[thresh]['precision'])
        })
        
    df_results = pd.DataFrame(results_list)
    
    best_f1_idx = df_results['Mean F1'].idxmax()
    best_f1_row = df_results.loc[best_f1_idx]
    
    recall_subset = df_results[df_results['Mean Recall'] >= 0.85]
    if not recall_subset.empty:
        best_recall_idx = recall_subset['Mean Precision'].idxmax()
        best_recall_row = recall_subset.loc[best_recall_idx]
    else:
        best_recall_row = best_f1_row

    print(f"\nOptimal Threshold (Max F1): {best_f1_row['Threshold']:.2f}")
    print(f"Mean F1       : {best_f1_row['Mean F1']:.2f}")
    print(f"Mean Recall   : {best_f1_row['Mean Recall']:.2f}")
    print(f"Mean Precision: {best_f1_row['Mean Precision']:.2f}")
    
    print(f"\nOptimal Threshold (Recall >= 0.85): {best_recall_row['Threshold']:.2f}")
    print(f"Mean F1       : {best_recall_row['Mean F1']:.2f}")
    print(f"Mean Recall   : {best_recall_row['Mean Recall']:.2f}")
    print(f"Mean Precision: {best_recall_row['Mean Precision']:.2f}")
    
    plt.figure(figsize=(8, 5))
    plt.plot(df_results['Threshold'], df_results['Mean F1'], label='Mean F1')
    plt.plot(df_results['Threshold'], df_results['Mean Recall'], label='Mean Recall')
    plt.plot(df_results['Threshold'], df_results['Mean Precision'], label='Mean Precision')
    plt.axvline(x=best_recall_row['Threshold'], color='r', linestyle='--', label=f'Optimal Thresh ({best_recall_row["Threshold"]:.2f})')
    plt.title('Threshold Optimization')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'threshold_optimization.png', dpi=120)
    plt.close()

    return best_recall_row['Threshold']


def main():
    df = load_data()
    df = preprocess_and_engineer_features(df)

    target_col = "fraud_reported"
    # Map common encodings (e.g. 'Y'/'N', 'Yes'/'No', 0/1) to integers 0/1
    y_raw = df[target_col]
    y_lower = y_raw.astype(str).str.strip().str.lower()
    mapping = {
        "y": 1,
        "yes": 1,
        "true": 1,
        "1": 1,
        "n": 0,
        "no": 0,
        "false": 0,
        "0": 0,
    }
    y_mapped = y_lower.map(mapping)
    if y_mapped.isna().any():
        raise ValueError(
            "Column 'fraud_reported' contains unexpected values. "
            "Expected values like Y/N, Yes/No, 0/1, True/False (case-insensitive). "
            f"Offending values: {sorted(y_raw[y_mapped.isna()].unique().tolist())}"
        )
    y = y_mapped.astype(int)

    # Drop target and any leakage IDs
    drop_cols = [target_col]
    for col in ["claim_id", "customer_id"]:
        if col in df.columns:
            drop_cols.append(col)
    X = df.drop(columns=drop_cols)

    # EDA plots
    plt.figure(figsize=(5, 4))
    sns.countplot(x=target_col, data=df)
    plt.title("Fraud vs Non-Fraud Distribution")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "fraud_distribution.png", dpi=120)
    plt.close()

    if "claim_amount" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.histplot(df["claim_amount"], kde=True)
        plt.title("Claim Amount Distribution")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "claim_amount_distribution.png", dpi=120)
        plt.close()

    plt.figure(figsize=(8, 6))
    corr = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr, cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=120)
    plt.close()

    if "policy_type" in df.columns:
        plt.figure(figsize=(8, 4))
        fraud_rates = df.groupby("policy_type")[target_col].mean().sort_values(ascending=False)
        sns.barplot(x=fraud_rates.index, y=fraud_rates.values)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Fraud Rate")
        plt.title("Fraud Percentage by Policy Type")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "fraud_by_policy_type.png", dpi=120)
        plt.close()

    preprocessor, numeric_features, categorical_features = build_preprocessing_pipeline(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # NOTE: SMOTE was disabled for robustness with datasets that still contain NaNs
    # or non-standard numeric types after preprocessing. The models below already
    # use class weights to handle class imbalance.
    X_train_res = X_train
    y_train_res = y_train

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=None,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "clf",
                    GradientBoostingClassifier(random_state=42),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        max_depth=4,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        scale_pos_weight=float(len(y_train) - y_train.sum())
                        / float(y_train.sum() + 1e-6),
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    results = {}
    best_model = None
    best_name = None
    best_f1 = -1
    best_roc_auc = -1

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1_means = []
    cv_model_names = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # 1. Cross Validation
        print(f"Running Cross-Validation for {name}...")
        f1_scores = cross_val_score(model, X, y, cv=skf, scoring='f1')
        recall_scores = cross_val_score(model, X, y, cv=skf, scoring='recall')
        precision_scores = cross_val_score(model, X, y, cv=skf, scoring='precision')
        roc_auc_scores = cross_val_score(model, X, y, cv=skf, scoring='roc_auc')

        print(f"\n{name} Cross Validation Results:")
        print(f"F1-score     : {f1_scores.mean():.2f} ± {f1_scores.std():.2f}")
        print(f"Recall       : {recall_scores.mean():.2f} ± {recall_scores.std():.2f}")
        print(f"Precision    : {precision_scores.mean():.2f} ± {precision_scores.std():.2f}")
        print(f"ROC-AUC      : {roc_auc_scores.mean():.2f} ± {roc_auc_scores.std():.2f}")

        cv_f1_means.append(f1_scores.mean())
        cv_model_names.append(name)

        # 2. Train on the full training split
        model.fit(X_train_res, y_train_res)
        
        # 3. Evaluate on test set
        evaluate_model(name, model, X_test, y_test, results)

        # Use cross-validation F1-score as main comparison metric
        f1_cv = f1_scores.mean()
        roc_auc_cv = roc_auc_scores.mean()
        
        if f1_cv > best_f1 or (np.isclose(f1_cv, best_f1) and roc_auc_cv > best_roc_auc):
            best_f1 = f1_cv
            best_roc_auc = roc_auc_cv
            best_model = model
            best_name = name

    print(f"\nBest model: {best_name} (CV F1={best_f1:.4f}, CV ROC-AUC={best_roc_auc:.4f})")

    # Threshold Optimization
    optimal_threshold = optimize_thresholds(best_model, X_train_res, y_train_res, skf)
    best_model.fit(X_train_res, y_train_res)

    # Generate a bar chart comparing Mean F1-score across models
    plt.figure(figsize=(8, 5))
    sns.barplot(x=cv_model_names, y=cv_f1_means, palette="viridis")
    plt.title("Cross-Validation Mean F1-Score Comparison")
    plt.ylabel("Mean F1-Score")
    plt.xlabel("Model")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "cross_validation_comparison.png", dpi=120)
    plt.close()

    # Save best model (preprocessing + classifier)
    model_path = MODELS_DIR / "fraud_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"Saved best model to {model_path}")
    
    thresh_path = MODELS_DIR / "optimal_threshold.txt"
    with open(thresh_path, "w") as f:
        f.write(f"{optimal_threshold:.4f}")
    print(f"Saved optimal threshold to {thresh_path}")

    # Save results to CSV for dashboard or analysis
    results_df = pd.DataFrame(results).T
    results_df.to_csv(MODELS_DIR / "model_performance_summary.csv", index=True)


if __name__ == "__main__":
    main()
