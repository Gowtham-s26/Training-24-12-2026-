from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

Path("reports").mkdir(exist_ok=True)


wine = load_wine()
X, y = wine.data, wine.target
feature_names = list(wine.feature_names)
class_names = list(wine.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


for crit in ["gini", "entropy"]:
    clf = DecisionTreeClassifier(criterion=crit, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"criterion={crit:7s} -> test accuracy: {acc:.4f}")


X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)

results = []
for crit in ["gini", "entropy"]:
    for depth in [1, 2, 3, 4, 5, None]:
        for leaf in [1, 2, 3, 5, 10]:
            model = DecisionTreeClassifier(
                criterion=crit,
                max_depth=depth,
                min_samples_leaf=leaf,
                random_state=42,
            )
            model.fit(X_tr, y_tr)
            val_acc = accuracy_score(y_val, model.predict(X_val))
            results.append({
                "criterion": crit,
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "val_acc": val_acc,
            })

tuning_df = pd.DataFrame(results).sort_values(
    by=["val_acc", "min_samples_leaf"], ascending=[False, True]
)
best = tuning_df.iloc[0]
print("\nBest combination (by validation accuracy):")
print(best.to_dict())

best_clf = DecisionTreeClassifier(
    criterion=best["criterion"],
    max_depth=None if pd.isna(best["max_depth"]) else int(best["max_depth"]),
    min_samples_leaf=int(best["min_samples_leaf"]),
    random_state=42,
)
best_clf.fit(X_train, y_train)
best_test_acc = accuracy_score(y_test, best_clf.predict(X_test))
print(f"Best model test accuracy: {best_test_acc:.4f}")


viz_clf = DecisionTreeClassifier(
    criterion=best["criterion"],
    max_depth=3,
    min_samples_leaf=int(best["min_samples_leaf"]),
    random_state=42,
)
viz_clf.fit(X_train, y_train)

fig, ax = plt.subplots(figsize=(18, 9))
plot_tree(
    viz_clf,
    feature_names=feature_names,
    class_names=class_names,
    filled=True,
    rounded=True,
    fontsize=9,
    ax=ax,
)
ax.set_title("Decision Tree on Wine Dataset (max_depth=3)")
plt.tight_layout()
tree_path = Path("reports/wine_decision_tree_depth3.png")
plt.savefig(tree_path, dpi=200)
print(f"Saved tree image to {tree_path}")


imp_df = pd.DataFrame({
    "feature": feature_names,
    "importance": best_clf.feature_importances_,
}).sort_values("importance", ascending=False)

print("\nTop 5 most important features:")
print(imp_df.head(5).to_string(index=False))