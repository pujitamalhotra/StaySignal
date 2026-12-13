"""SHAP explanations, aggregated back to the original HR columns."""
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression


def _positive_class(sv):
    if isinstance(sv, list):
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def shap_by_column(result):
    """Returns a DataFrame (test rows x original columns) of SHAP contributions.
    Units: log-odds for Logistic Regression / Gradient Boosting, probability for Random Forest."""
    pipe, feats = result["pipe"], result["feats"]
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    A_tr, A_te = pre.transform(result["Xtr"][feats]), pre.transform(result["Xte"][feats])
    if isinstance(model, LogisticRegression):
        sv = shap.LinearExplainer(model, A_tr).shap_values(A_te)
    else:
        sv = shap.TreeExplainer(model).shap_values(A_te)
    sv = _positive_class(sv)
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    num_cols = set(result["Xtr"][feats].select_dtypes(include="number").columns)
    cat_cols = sorted([c for c in feats if c not in num_cols], key=len, reverse=True)
    def source(n):
        return next((c for c in cat_cols if n.startswith(c + "_")), n)
    src = [source(n) for n in names]
    return pd.DataFrame(sv, columns=names).T.groupby(src).sum().T   # additive: sum within each original column


def global_importance(sv_cols):
    return sv_cols.abs().mean().sort_values(ascending=False)
