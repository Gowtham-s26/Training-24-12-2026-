# IBM HR Attrition — Part 2 Task 2 Report

## Model & Threshold
- **Selected Model:** Logistic Regression (tuned, class-weighted, `FunctionTransformer` + `ColumnTransformer` backed by `src/features.py`)
- **Decision Threshold:** `0.4561` (selected on 5-fold out-of-fold probabilities targeting ~0.75 recall)
- **Artifacts:** `artifacts/attrition_model.joblib`, `artifacts/model_metadata.json`, `predictions.csv`

## Held-Out Test Performance
- **ROC-AUC:** `0.8150`
- **F1 Score:** `0.4789`
- **Recall:** `0.7234` (slightly below the ~0.75 OOF target on the held-out split)
- **Precision:** `0.3579`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[186, 61], [13, 34]]`
- **Visuals:** `reports/test_confusion_matrix.png`, `reports/part2_roc_comparison.png`, `reports/part2_feature_importance.png`

## Limitations & Risks
- Precision is moderate (`0.3579`, 61 false positives), so flagged employees should go into targeted HR review rather than automated action.
- Threshold calibration on a single dataset/split can shift under distribution drift; re-check calibration periodically.
- Batch inference requires matching raw IBM HR input columns and keeping `src/features.py` in sync with the serialized pipeline.

## Next Steps & Recommendations
- Partner with HR to review top-risk cohorts (`attrition_probability` from `predictions.csv`) alongside tenure, overtime, and compensation context.
- Track realized attrition vs. predicted probabilities after deployment to recalibrate the threshold and retrain if needed.
