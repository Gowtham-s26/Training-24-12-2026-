import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.features import add_hr_features  # noqa: F401


def main() -> None:
    parser = argparse.ArgumentParser(description="Score new employees for attrition.")
    parser.add_argument("--input", type=Path, required=True, help="Input CSV path.")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument(
        "--model", type=Path, default=Path("artifacts/attrition_model.joblib")
    )
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    pipeline = bundle["pipeline"] if isinstance(bundle, dict) else bundle
    threshold = float(bundle.get("threshold", 0.5)) if isinstance(bundle, dict) else 0.5

    df_new = pd.read_csv(args.input)
    probs = pipeline.predict_proba(df_new)[:, 1]
    preds = (probs >= threshold).astype(int)

    cols = {}
    if "EmployeeNumber" in df_new.columns:
        cols["EmployeeNumber"] = df_new["EmployeeNumber"]
    cols["attrition_probability"] = probs.round(4)
    cols["predicted_attrition"] = preds

    result = pd.DataFrame(cols)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} rows to {args.output}")


if __name__ == "__main__":
    main()