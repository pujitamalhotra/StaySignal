"""Descriptive retention analytics, band validation, fairness slices. Associations only, never causal claims."""
import re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from modules.pipeline import BANDS, band_of

MIN_N = 30

def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

def add_bands(df):
    df = df.copy()
    if "YearsAtCompany" in df:
        df["TenureBand"] = pd.cut(df.YearsAtCompany, [-1, 2, 5, 10, 100], labels=["0-2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"])
    if "YearsSinceLastPromotion" in df:
        df["PromotionGap"] = pd.cut(df.YearsSinceLastPromotion, [-1, 1, 3, 7, 100], labels=["0-1 yrs", "2-3 yrs", "4-7 yrs", "8+ yrs"])
    if "DistanceFromHome" in df:
        df["CommuteBand"] = pd.cut(df.DistanceFromHome, [-1, 5, 10, 20, 1000], labels=["0-5", "6-10", "11-20", "20+"])
    if "Age" in df:
        df["AgeBand"] = pd.cut(df.Age, [0, 29, 39, 200], labels=["<30", "30-39", "40+"])
    return df

def rate_table(df, y, col):
    d = pd.DataFrame({"group": df[col].astype(str), "y": np.asarray(y)})
    g = d.groupby("group", observed=True).y.agg(["size", "sum"]).reset_index()
    g.columns = ["group", "n", "leavers"]
    g["rate"] = g.leavers / g.n
    ci = [wilson(k, n) for k, n in zip(g.leavers, g.n)]
    g["ci_low"], g["ci_high"] = [c[0] for c in ci], [c[1] for c in ci]
    g["note"] = np.where(g.n < MIN_N, "small group: interpret with caution", "")
    return g.sort_values("rate", ascending=False)

def band_validation(y, p):
    bands = pd.Series([band_of(x) for x in p])
    d = pd.DataFrame({"band": bands, "y": np.asarray(y)})
    out = d.groupby("band").y.agg(["size", "sum", "mean"]).reindex(["Low", "Medium", "High"]).reset_index()
    out.columns = ["Risk band", "Employees", "Actual leavers", "Observed attrition rate"]
    out[["Employees", "Actual leavers"]] = out[["Employees", "Actual leavers"]].fillna(0).astype(int)
    out["Observed attrition rate"] = out["Observed attrition rate"].map(lambda v: "n/a (no employees)" if pd.isna(v) else f"{float(v):.3f}")
    return out

def fairness_table(Xte, yte, p, thr, col):
    d = pd.DataFrame({"group": Xte[col].astype(str), "y": np.asarray(yte), "p": np.asarray(p)})
    d["flag"] = d.p >= thr
    rows = []
    for g, s in d.groupby("group", observed=True):
        pos = int(s.y.sum())
        rows.append({"group": g, "n": len(s), "leavers": pos, "observed rate": s.y.mean(),
                     "mean predicted risk": s.p.mean(), "flagged rate": s.flag.mean(),
                     "recall": (s.flag & (s.y == 1)).sum() / pos if pos else np.nan,
                     "ROC-AUC": roc_auc_score(s.y, s.p) if 0 < pos < len(s) else np.nan,
                     "note": "too small for reliable comparison" if len(s) < MIN_N or pos < 10 else ""})
    return pd.DataFrame(rows)

# Questions for HR to investigate, NOT recommendations proven to reduce attrition.
PROMPTS = {
    "OverTime": "How is overtime distributed? Is it concentrated in certain teams, roles or managers?",
    "YearsSinceLastPromotion": "Are promotion timelines clear and consistent for long-tenured employees?",
    "JobSatisfaction": "What drives low job satisfaction in this group (role content, manager, workload)?",
    "EnvironmentSatisfaction": "What do these employees say about the work environment in surveys or exit interviews?",
    "WorkLifeBalance": "Is workload or schedule flexibility different for this group?",
    "MonthlyIncome": "How does pay compare with market and with peers at the same level?",
    "DistanceFromHome": "Would remote or hybrid options matter for employees with long commutes?",
    "BusinessTravel": "Is frequent travel manageable for this group, and is it recognised?",
    "StockOptionLevel": "Are long-term incentives understood and accessible to this group?",
    "YearsInCurrentRole": "Are there visible next steps for people who have stayed long in one role?",
    "YearsWithCurrManager": "Does manager quality or manager change relate to exits in these teams?",
    "JobLevel": "Do career paths differ by level?",
    "TotalWorkingYears": "Do early-career and late-career employees need different support?",
    "NumCompaniesWorked": "Is job-hopping history a reason to improve onboarding and early engagement?",
    "TrainingTimesLastYear": "Do these employees have access to learning and development?",
    "JobRole": "Which roles have different market demand or working conditions?",
    "Department": "Are there department-level conditions worth reviewing?",
}
def prompt_for(col):
    return PROMPTS.get(col, f"Review how '{col}' relates to attrition in this group before acting.")


def band_stats(y, p):
    """Numeric version of the band check, used for the staircase chart."""
    bands = pd.Series([band_of(x) for x in p])
    d = pd.DataFrame({"band": bands, "y": np.asarray(y)})
    g = d.groupby("band").y.agg(["size", "sum"]).reindex(["Low", "Medium", "High"]).fillna(0)
    g.columns = ["n", "leavers"]
    g["rate"] = np.where(g.n > 0, g.leavers / g.n.where(g.n > 0, 1), np.nan)
    return g.reset_index().rename(columns={"band": "band"})

def _spaced(col):
    if col == "OverTime":
        return "overtime"
    return re.sub(r"(?<!^)(?=[A-Z])", " ", col).lower()

def phrase(dim, group):
    if dim == "OverTime":
        return "employees who work overtime" if str(group).lower() == "yes" else "employees who do not work overtime"
    return f"employees with {_spaced(dim)} {group}"

def label(dim, group):
    return f"{_spaced(dim).capitalize()}: {group}"

def hotspots(X, y, dims, top=6, min_n=MIN_N):
    """Groups with above-average attrition, ranked by the LOWER end of their 95% interval,
    so small groups with a lucky high rate do not dominate."""
    base = float(np.mean(y)); rows = []
    for d in dims:
        for _, r in rate_table(X, y, d).iterrows():
            if r.n >= min_n and r.rate > base:
                rows.append({"dimension": d, "group": r.group, "n": int(r.n), "leavers": int(r.leavers),
                             "rate": r.rate, "ci_low": r.ci_low, "ci_high": r.ci_high, "lift": r.rate / base})
    if not rows:
        return pd.DataFrame(columns=["dimension", "group", "n", "leavers", "rate", "ci_low", "ci_high", "lift"])
    return pd.DataFrame(rows).sort_values("ci_low", ascending=False).head(top).reset_index(drop=True)
