import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --- Part A: Binary Logistic Regression (Breast Cancer) ---
bc = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(
    bc.data, bc.target, test_size=0.20, random_state=42, stratify=bc.target
)

clf_bc = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42),
).fit(X_tr, y_tr)

y_pred = clf_bc.predict(X_te)
probs = clf_bc.predict_proba(X_te)

print(f"Breast Cancer Test Accuracy: {accuracy_score(y_te, y_pred):.4f}")

comparison_df = pd.DataFrame({
    "row": np.arange(5),
    "actual": y_te[:5],
    "prob_class_0": probs[:5, 0],
    "prob_class_1": probs[:5, 1],
    "predict_0.5": y_pred[:5],
})
print("\nFirst 5 test rows (probabilities vs predict):")
print(comparison_df.to_string(index=False))

# Change decision threshold from 0.5 to 0.3 for positive class (class 1)
threshold = 0.3
y_pred_03 = (probs[:, 1] >= threshold).astype(int)

threshold_df = pd.DataFrame({
    "row": np.arange(5),
    "prob_class_1": probs[:5, 1],
    "pred_at_0.5": y_pred[:5],
    "pred_at_0.3": y_pred_03[:5],
    "changed": y_pred[:5] != y_pred_03[:5],
})
print("\nThreshold comparison (0.5 vs 0.3) for first 5 rows:")
print(threshold_df.to_string(index=False))
print(f"Total test rows changed: {int(np.sum(y_pred != y_pred_03))}")

# --- Part B: Multi-Class Logistic Regression (Iris) ---
iris = load_iris()
X_itr, X_ite, y_itr, y_ite = train_test_split(
    iris.data, iris.target, test_size=0.20, random_state=42, stratify=iris.target
)

clf_iris = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42),
).fit(X_itr, y_itr)

iris_probs = clf_iris.predict_proba(X_ite[:3])
iris_preds = clf_iris.predict(X_ite[:3])

iris_table = pd.DataFrame(iris_probs, columns=iris.target_names)
iris_table.insert(0, "flower", [1, 2, 3])
iris_table["predicted_class"] = iris.target_names[iris_preds]
iris_table["actual_class"] = iris.target_names[y_ite[:3]]

print("\nIris probability table for 3 flowers:")
print(iris_table.to_string(index=False))