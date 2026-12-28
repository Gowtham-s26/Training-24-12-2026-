import pandas as pd

DROP_COLS = ["Attrition", "EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]


def add_hr_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.drop(columns=[c for c in DROP_COLS if c in df.columns]).copy()

    if "YearsAtCompany" in out.columns:
        out["tenure_group"] = pd.cut(
            out["YearsAtCompany"],
            bins=[-1, 2, 5, 10, 50],
            labels=["0-2yr", "3-5yr", "6-10yr", "10yr+"],
        ).astype(str)

    if {"MonthlyIncome", "TotalWorkingYears"}.issubset(out.columns):
        out["income_per_career_year"] = out["MonthlyIncome"] / (
            out["TotalWorkingYears"].clip(lower=0) + 1.0
        )

    if {"MonthlyIncome", "Age"}.issubset(out.columns):
        out["income_to_age"] = out["MonthlyIncome"] / (out["Age"].clip(lower=18) + 1.0)

    mobility_cols = [
        c for c in ["NumCompaniesWorked", "TrainingTimesLastYear"] if c in out.columns
    ]
    if mobility_cols:
        out["mobility_training_count"] = out[mobility_cols].fillna(0).sum(axis=1)

    if "OverTime" in out.columns:
        out["overtime_flag"] = (
            out["OverTime"].astype(str).str.strip() == "Yes"
        ).astype(int)

    if {"YearsInCurrentRole", "YearsAtCompany"}.issubset(out.columns):
        out["role_tenure_ratio"] = out["YearsInCurrentRole"] / (
            out["YearsAtCompany"].clip(lower=0) + 1.0
        )

    return out