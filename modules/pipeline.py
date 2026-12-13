"""Data prep, model comparison and evaluation for StaySignal."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
TARGET = "Attrition"
NON_FEATURES = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]   # IDs / constants
PROTECTED = ["Gender", "MaritalStatus", "Age"]                                   # excluded from the model by default
BANDS = [(0.0, 0.20, "Low"), (0.20, 0.40, "Medium"), (0.40, 1.01, "High")]       # illustrative cut points


def find_dataset():
    files = sorted(RAW.glob("*.csv"))
    return files[0] if files else None


def split_xy(df):
    if TARGET not in df.columns:
        raise ValueError(f"CSV needs an '{TARGET}' column (Yes/No).")
    y = df[TARGET].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
    X = df.drop(columns=[TARGET] + [c for c in NON_FEATURES if c in df.columns])
    return X.reset_index(drop=True), y.reset_index(drop=True)


def make_pre(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat)])


def model_zoo(seed):
    # Fixed, untuned hyper-parameters: a deliberate simplification.
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=0.5),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, random_state=seed),
    }


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / (pr + rc + 1e-12)
    return float(th[int(np.nanargmax(f1[:-1]))])


def band_of(p):
    return next(name for lo, hi, name in BANDS if lo <= p < hi)


def bootstrap_ci(y, p, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def run_pipeline(df, exclude_protected=True, seed=42):
    X, y = split_xy(df)
    feats = [c for c in X.columns if not (exclude_protected and c in PROTECTED)]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    Xtr, Xte, ytr, yte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True), ytr.reset_index(drop=True), yte.reset_index(drop=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    rows, fitted, thresholds = [], {}, {}
    for name, model in model_zoo(seed).items():
        pipe = Pipeline([("pre", make_pre(Xtr[feats])), ("model", model)])
        oof = np.zeros(len(ytr)); rocs, aps = [], []
        for tr_i, va_i in cv.split(Xtr, ytr):          # cross-validation on the TRAIN split only
            m = clone(pipe).fit(Xtr.loc[tr_i, feats], ytr[tr_i])
            p = m.predict_proba(Xtr.loc[va_i, feats])[:, 1]
            oof[va_i] = p
            rocs.append(roc_auc_score(ytr[va_i], p)); aps.append(average_precision_score(ytr[va_i], p))
        thr = best_f1_threshold(ytr, oof)               # threshold picked from train-only predictions
        pipe.fit(Xtr[feats], ytr)
        pte = pipe.predict_proba(Xte[feats])[:, 1]
        pr, rc, f1, _ = precision_recall_fscore_support(yte, pte >= thr, average="binary", zero_division=0)
        rows.append({"Model": name, "CV PR-AUC": np.mean(aps), "CV PR-AUC sd": np.std(aps),
                     "CV ROC-AUC": np.mean(rocs), "Test ROC-AUC": roc_auc_score(yte, pte),
                     "Test PR-AUC": average_precision_score(yte, pte), "Brier": brier_score_loss(yte, pte),
                     "Threshold": thr, "Precision": pr, "Recall": rc, "F1": f1})
        fitted[name] = (pipe, pte); thresholds[name] = thr

    table = pd.DataFrame(rows)
    selected = table.sort_values("CV PR-AUC", ascending=False).iloc[0]["Model"]   # chosen on CV, not on the test set
    pipe, pte = fitted[selected]; thr = thresholds[selected]
    pred = (pte >= thr).astype(int)
    return {
        "table": table, "selected": selected, "pipe": pipe, "feats": feats, "threshold": thr,
        "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte, "p_te": pte,
        "base_rate": float(y.mean()), "n": len(y),
        "confusion": confusion_matrix(yte, pred), "exclude_protected": exclude_protected,
        "roc_ci": bootstrap_ci(yte, pte, roc_auc_score), "pr_ci": bootstrap_ci(yte, pte, average_precision_score),
        "n_test_pos": int(yte.sum()),
    }
