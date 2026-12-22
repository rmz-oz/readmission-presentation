"""Code listing from James (2026), pages 4 and 5, typed out from the article.

James, J. P. (2026). Employing AI-driven predictive analytics to enhance patient outcomes and
streamline healthcare processes. Frontiers in Artificial Intelligence, 9, 1947926.
https://doi.org/10.3389/frai.2026.1947926
Licensed under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

One change: the article prints the scikit-learn imports as "from DB1...", which cannot run.
They are "from sklearn..." here. Our own changes are in improved_pipeline.py.
"""
# ============================================================
# AI + Health Analytics: Predicting 30-day hospital readmission
# ============================================================
# Prereqs:
# pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn

import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, confusion_matrix, classification_report
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

# --------------------------
# 1) Load data
# --------------------------
# Expected CSV columns (example):
#   target: readmitted_30d (0/1)
#   demographics: age, sex
#   utilization: prior_admissions, length_of_stay
#   clinical: systolic_bp, diastolic_bp, hba1c, creatinine, diagnosis_code
#   social: smoker, housing_insecure
# Replace 'ehr_readmission.csv' with your dataset path.
csv_path = "ehr_readmission.csv"
if not os.path.exists(csv_path):
    # Create a small synthetic dataset for demo purposes
    np.random.seed(42)
    n = 1500
    df = pd.DataFrame({
        "age": np.random.randint(20, 90, size=n),
        "sex": np.random.choice(["M", "F"], size=n),
        "prior_admissions": np.random.poisson(1.2, size=n),
        "length_of_stay": np.random.gamma(2.0, 2.0, size=n).round(1),
        "systolic_bp": np.random.normal(125, 15, size=n).round(0),
        "diastolic_bp": np.random.normal(78, 10, size=n).round(0),
        "hba1c": np.random.normal(6.2, 1.0, size=n).round(1),
        "creatinine": np.random.normal(1.0, 0.3, size=n).round(2),
        "diagnosis_code": np.random.choice(["I10","E11","J44","N18","F32"], size=n),
        "smoker": np.random.choice([0,1], size=n, p=[0.7,0.3]),
        "housing_insecure": np.random.choice([0,1], size=n, p=[0.85,0.15]),
    })
    # Synthetic target with signal: higher prior admissions, longer LOS, elevated HBA1c -> higher risk
    logits = (
        0.02*df["age"] +
        0.8*df["prior_admissions"] +
        0.15*df["length_of_stay"] +
        0.25*(df["hba1c"] - 6) +
        0.3*df["housing_insecure"] +
        0.2*df["smoker"]
    )
    prob = 1 / (1 + np.exp(-(logits - logits.mean()) / logits.std()))
    df["readmitted_30d"] = (np.random.rand(n) < prob).astype(int)
else:
    df = pd.read_csv(csv_path)

target_col = "readmitted_30d"
feature_cols = [c for c in df.columns if c != target_col]

X = df[feature_cols]
y = df[target_col]

# --------------------------
# 2) Train/test split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# --------------------------
# 3) Preprocessing pipeline
# --------------------------
numeric_features = X_train.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# --------------------------
# 4) Model + calibration
# --------------------------
xgb = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    objective="binary:logistic",
    random_state=42,
    n_jobs=-1
)

# Calibrate probabilities for better decision thresholds
calibrated_clf = CalibratedClassifierCV(xgb, method="isotonic", cv=3)

model = Pipeline(steps=[
    ("preprocess", preprocess),
    ("clf", calibrated_clf)
])

# --------------------------
# 5) Train
# --------------------------
model.fit(X_train, y_train)

# --------------------------
# 6) Evaluate
# --------------------------
proba_test = model.predict_proba(X_test)[:, 1]
pred_test = (proba_test >= 0.5).astype(int)

roc = roc_auc_score(y_test, proba_test)
pr_auc = average_precision_score(y_test, proba_test)
cm = confusion_matrix(y_test, pred_test)

print(f"ROC-AUC: {roc:.3f}")
print(f"PR-AUC:  {pr_auc:.3f}")
print("Confusion Matrix:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, pred_test, digits=3))

# --------------------------
# 7) Visualization: calibration & distributions
# --------------------------
sns.set(style="whitegrid")
plt.figure(figsize=(8,4))
sns.histplot(proba_test, bins=30, color="#1f77b4")
plt.title("Predicted Readmission Risk Distribution")
plt.xlabel("Predicted probability (30-day readmission)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# --------------------------
# 8) Explainability with SHAP
# --------------------------
# Fit a separate, non-calibrated XGB on preprocessed data for SHAP (calibration wrappers complicate SHAP)
X_train_pp = preprocess.fit_transform(X_train)
X_test_pp = preprocess.transform(X_test)

xgb_for_shap = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    objective="binary:logistic",
    random_state=42,
    n_jobs=-1
)
xgb_for_shap.fit(X_train_pp, y_train)

explainer = shap.TreeExplainer(xgb_for_shap)
shap_values = explainer.shap_values(X_test_pp)

plt.figure(figsize=(9,5))
shap.summary_plot(shap_values, X_test_pp, feature_names=(
    list(preprocess.transformers_[0][2]) +  # numeric names
    list(xgb_for_shap.get_booster().feature_names[len(numeric_features):] or [])
), show=False)
plt.title("SHAP Summary: Global Feature Influence")
plt.tight_layout()
plt.show()

# Local explanation for a single patient
idx = 0
shap.initjs()
shap.force_plot(explainer.expected_value, shap_values[idx], matplotlib=True)
plt.show()

# --------------------------
# 9) Operational output: risk tiers & action flags
# --------------------------
output = X_test.copy()
output["risk_score"] = proba_test

# Define actionable tiers
def tier(p):
    if p >= 0.70: return "High"
    elif p >= 0.40: return "Medium"
    else: return "Low"

output["risk_tier"] = output["risk_score"].apply(tier)
output["care_management_flag"] = (output["risk_tier"] != "Low").astype(int)

# Export for dashboard ingestion (e.g., Power BI / Tableau)
output_path = "readmission_risk_scores.csv"
output.to_csv(output_path, index=False)
print(f"Saved risk scores to: {output_path}")

# --------------------------
# 10) Notes for production use
# --------------------------
# - Use k-fold CV and hyperparameter tuning (e.g., Optuna) for robust performance.
# - Add fairness checks (subgroup AUC/PPV) and monitor drift over time.
# - Log data lineage, model versioning, and approvals for governance.
# - Integrate with a BI dashboard and clinical workflow for real-world impact.
