"""Synthetic stand-in data so the public demo works without the IBM file.
The patterns are PLANTED by this script. They demonstrate the dashboard, not any real workforce."""
import numpy as np
import pandas as pd


def make_demo(n=1470, seed=7):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({
        "Age": r.integers(18, 60, n),
        "BusinessTravel": r.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n, p=[.7, .2, .1]),
        "Department": r.choice(["Sales", "Research & Development", "Human Resources"], n, p=[.3, .65, .05]),
        "DistanceFromHome": r.integers(1, 30, n),
        "Education": r.integers(1, 6, n),
        "EducationField": r.choice(["Life Sciences", "Medical", "Marketing", "Other"], n),
        "EnvironmentSatisfaction": r.integers(1, 5, n),
        "Gender": r.choice(["Male", "Female"], n),
        "JobInvolvement": r.integers(1, 5, n),
        "JobLevel": r.integers(1, 6, n),
        "JobRole": r.choice(["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager"], n),
        "JobSatisfaction": r.integers(1, 5, n),
        "MaritalStatus": r.choice(["Single", "Married", "Divorced"], n),
        "MonthlyIncome": r.integers(1500, 20000, n),
        "NumCompaniesWorked": r.integers(0, 9, n),
        "OverTime": r.choice(["Yes", "No"], n, p=[.28, .72]),
        "PercentSalaryHike": r.integers(11, 25, n),
        "StockOptionLevel": r.integers(0, 4, n),
        "TotalWorkingYears": r.integers(0, 35, n),
        "TrainingTimesLastYear": r.integers(0, 7, n),
        "WorkLifeBalance": r.integers(1, 5, n),
        "YearsAtCompany": r.integers(0, 30, n),
        "YearsInCurrentRole": r.integers(0, 15, n),
        "YearsSinceLastPromotion": r.integers(0, 12, n),
        "YearsWithCurrManager": r.integers(0, 15, n),
    })
    z = (-1.5 + 1.3 * (d.OverTime == "Yes") - 0.45 * d.JobSatisfaction + 0.04 * d.DistanceFromHome
         - 0.00004 * d.MonthlyIncome - 0.2 * d.StockOptionLevel + r.normal(0, .7, n))
    d["Attrition"] = np.where(r.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
    return d
