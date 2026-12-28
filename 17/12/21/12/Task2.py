from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

Path("reports").mkdir(exist_ok=True)


wine = load_wine()
X, y = wine.data, wine.target
feature_names = list(wine.feature_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
tree_acc = accuracy_score(y_test, tree.predict(X_test))


rf = RandomForestClassifier(
    n_estimators=200,
    oob_score=True,
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))

print(
    f"Single tree test accuracy: {tree_acc:.2f} | "
    f"Random forest: {rf_acc:.2f} | "
    f"OOB score: {rf.oob_score_:.2f}"
)


n_values = [10, 50, 100, 200, 300]
train_accs, oob_scores, test_accs = [], [], []

for n in n_values:
    m = RandomForestClassifier(
        n_estimators=n,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )
    m.fit(X_train, y_train)
    train_accs.append(accuracy_score(y_train, m.predict(X_train)))
    oob_scores.append(m.oob_score_)
    test_accs.append(accuracy_score(y_test, m.predict(X_test)))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(n_values, train_accs, marker="o", label="Train Accuracy")
ax.plot(n_values, oob_scores, marker="s", label="OOB Score")
ax.plot(n_values, test_accs, marker="^", label="Test Accuracy")
ax.set_xlabel("n_estimators")
ax.set_ylabel("Accuracy / Score")
ax.set_title("Random Forest Accuracy vs. Number of Trees (Wine)")
ax.set_ylim(0.85, 1.03)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend()
plt.tight_layout()
n_plot_path = Path("reports/wine_rf_estimators_accuracy.png")
plt.savefig(n_plot_path, dpi=200)
print(f"Saved estimator sweep plot to {n_plot_path}")


imp_df = (
    pd.DataFrame({"feature": feature_names, "importance": rf.feature_importances_})
    .sort_values("importance", ascending=True)
)

fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.barh(imp_df["feature"], imp_df["importance"], color="#2b6cb0")
ax.set_xlabel("Mean Decrease in Impurity (Feature Importance)")
ax.set_title("Random Forest Feature Importances (n_estimators=200)")
plt.tight_layout()
imp_plot_path = Path("reports/wine_rf_feature_importances.png")
plt.savefig(imp_plot_path, dpi=200)
print(f"Saved feature importance chart to {imp_plot_path}")