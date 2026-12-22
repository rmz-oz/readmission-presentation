"""The pipeline from James (2026) on real hospital data, with our fixes added one commit at a time.

The model comes from paper_pipeline.py (CC BY 4.0, https://doi.org/10.3389/frai.2026.1947926), arranged
as functions. Data: Diabetes 130-US Hospitals (Strack et al., 2014), UCI id 296, CC BY 4.0.

Two choices are needed before the paper's code makes sense on this data: the row identifiers are not used
as features, and stays that end in death or hospice are removed because they cannot lead to a readmission.

Run: python improved_pipeline.py
"""
import io
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
DATA_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
EXPIRED_OR_HOSPICE = [11, 13, 14, 19, 20, 21]
ID_CODES = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def load_data(path="diabetic_data.csv"):
    if not os.path.exists(path):
        with urllib.request.urlopen(DATA_URL) as r, zipfile.ZipFile(io.BytesIO(r.read())) as z:
            with open(path, "wb") as f:
                f.write(z.read("diabetic_data.csv"))
    df = pd.read_csv(path, na_values="?", low_memory=False)
    df["readmitted_30d"] = (df["readmitted"] == "<30").astype(int)
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_OR_HOSPICE)]
    return df.drop(columns=["readmitted"]).reset_index(drop=True)


def split_by_stay(df):
    return train_test_split(df, test_size=0.25, random_state=SEED, stratify=df["readmitted_30d"])


def split_by_patient(df, test_size=0.25, seed=SEED):
    """All stays of one patient go to the same side, so no test patient was seen in training."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(splitter.split(df, groups=df["patient_nbr"]))
    return df.iloc[train], df.iloc[test]


def paper_features(df):
    return df.drop(columns=["readmitted_30d", "encounter_id", "patient_nbr"])


def icd9_chapter(code):
    """Group about 700 raw ICD-9 codes into the chapters used by Strack et al. (2014)."""
    if pd.isna(code):
        return np.nan
    if str(code).startswith(("V", "E")):
        return "external_or_supplementary"
    v = int(float(code))
    if 390 <= v <= 459 or v == 785:
        return "circulatory"
    if 460 <= v <= 519 or v == 786:
        return "respiratory"
    if 520 <= v <= 579 or v == 787:
        return "digestive"
    if v == 250:
        return "diabetes"
    if 800 <= v <= 999:
        return "injury"
    if 710 <= v <= 739:
        return "musculoskeletal"
    if 580 <= v <= 629 or v == 788:
        return "genitourinary"
    if 140 <= v <= 239:
        return "neoplasms"
    return "other"


def fixed_features(df):
    X = paper_features(df)
    for c in ID_CODES:  # labels such as "22 = rehabilitation", not quantities
        X[c] = X[c].astype(str)
    for c in ["diag_1", "diag_2", "diag_3"]:
        X[c] = X[c].map(icd9_chapter)
    return X


def make_xgb():
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                         reg_lambda=1.0, objective="binary:logistic", random_state=SEED, n_jobs=4)


def make_preprocess(X):
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])


def predict_risk(train, test, features):
    """Fit the paper's calibrated model on train and return the predicted risk for test."""
    X = features(train)
    model = Pipeline([("preprocess", make_preprocess(X)),
                      ("clf", CalibratedClassifierCV(make_xgb(), method="isotonic", cv=3))])
    model.fit(X, train["readmitted_30d"].to_numpy())
    return model.predict_proba(features(test))[:, 1]


def assign_tiers(risk, high=0.70, medium=0.40):
    return np.where(risk >= high, "High", np.where(risk >= medium, "Medium", "Low"))


def choose_cutoffs(train):
    """Pick the threshold and the tiers on validation patients held out of the training data."""
    fit, val = split_by_patient(train, test_size=0.2, seed=SEED + 1)
    risk, y = predict_risk(fit, val, fixed_features), val["readmitted_30d"].to_numpy()
    candidates = np.unique(np.quantile(risk, np.linspace(0.5, 0.99, 200)).round(4))
    threshold = max(candidates, key=lambda t: f1_score(y, risk >= t))
    high, medium = np.quantile(risk, [0.90, 0.70])  # top 10 % High, next 20 % Medium
    return float(threshold), float(high), float(medium)


def to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else X


def explain(train, test, features):
    """Mean absolute SHAP value per feature. The matrix is dense, because XGBoost reads the empty cells
    of a sparse matrix as missing, and the names come from the preprocessing step."""
    preprocess = make_preprocess(features(train))
    X_train = to_dense(preprocess.fit_transform(features(train)))
    X_test = to_dense(preprocess.transform(features(test)))
    xgb = make_xgb().fit(X_train, train["readmitted_30d"].to_numpy())
    shap_values = shap.TreeExplainer(xgb).shap_values(X_test)
    names = [name.split("__", 1)[1] for name in preprocess.get_feature_names_out()]
    return pd.Series(np.abs(shap_values).mean(axis=0), index=names).sort_values(ascending=False)


def evaluate(test, risk, threshold=0.5):
    y, flag = test["readmitted_30d"].to_numpy(), (risk >= threshold).astype(int)
    return {"ROC-AUC": roc_auc_score(y, risk), "PR-AUC": average_precision_score(y, risk), "Threshold": threshold,
            "Recall": recall_score(y, flag), "Precision": precision_score(y, flag), "F1": f1_score(y, flag)}


def auc_gain(test, risk_before, risk_after, n=1000):
    """Paired bootstrap on the same test stays: mean ROC-AUC gain and its 95 % interval."""
    y, rng, gains = test["readmitted_30d"].to_numpy(), np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        gains.append(roc_auc_score(y[i], risk_after[i]) - roc_auc_score(y[i], risk_before[i]))
    return np.mean(gains), *np.percentile(gains, [2.5, 97.5])


def main():
    df = load_data()
    results = {}

    train, test = split_by_stay(df)
    results["R0 paper code, random split"] = evaluate(test, predict_risk(train, test, paper_features))

    train, test = split_by_patient(df)
    risk_paper = predict_risk(train, test, paper_features)
    results["R1 paper code, patient split"] = evaluate(test, risk_paper)

    risk = predict_risk(train, test, fixed_features)
    results["R2 + feature fixes"] = evaluate(test, risk)

    threshold, high, medium = choose_cutoffs(train)
    results["R3 + decision layer"] = evaluate(test, risk, threshold)

    print(pd.DataFrame(results).T.round(3).to_string())
    print("ROC-AUC gain of R2 over R1: %.4f (95 %% interval %.4f to %.4f)" % auc_gain(test, risk_paper, risk))
    for name, tiers in [("Paper tiers", assign_tiers(risk)), ("Our tiers", assign_tiers(risk, high, medium))]:
        print(name, pd.Series(tiers).value_counts().to_dict())
    sample = test.iloc[np.random.default_rng(SEED).choice(len(test), 3000, replace=False)]
    print(explain(train, sample, fixed_features).head(5).round(2).to_string())


if __name__ == "__main__":
    main()
