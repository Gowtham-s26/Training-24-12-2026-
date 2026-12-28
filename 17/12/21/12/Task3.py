from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

Path("reports").mkdir(exist_ok=True)


data = load_breast_cancer()
X, y = data.data, data.target
feature_names = list(data.feature_names)


X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.20, random_state=42, stratify=y_temp
)


configs = [
    {"learning_rate": 0.30, "n_estimators": 200},
    {"learning_rate": 0.10, "n_estimators": 400},
    {"learning_rate": 0.03, "n_estimators": 800},
]

rows = []
models = {}

for cfg in configs:
    lr = cfg["learning_rate"]
    n_est = cfg["n_estimators"]

    model = XGBClassifier(
        n_estimators=n_est,
        learning_rate=lr,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    test_preds = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_preds)
    best_iter = model.best_iteration

    models[lr] = model
    rows.append({
        "learning_rate": lr,
        "n_estimators_cap": n_est,
        "best_iteration": best_iter,
        "test_accuracy": round(test_acc, 4),
    })
    print(
        f"lr={lr:<4} | best_iteration={best_iter:<3} | "
        f"val_logloss={model.best_score:.4f} | test_acc={test_acc:.4f}"
    )

results_df = pd.DataFrame(rows)
print("\nlearning_rate | best iteration | test accuracy")
print(results_df[["learning_rate", "best_iteration", "test_accuracy"]].to_string(index=False))


best_lr = results_df.sort_values("test_accuracy", ascending=False).iloc[0]["learning_rate"]
best_model = models[best_lr]

imp_df = (
    pd.DataFrame({
        "feature": feature_names,
        "importance": best_model.feature_importances_,
    })
    .sort_values("importance", ascending=False)
)

print(f"\nTop 10 feature importances (learning_rate={best_lr}):")
print(imp_df.head(10).to_string(index=False))

top_imp = imp_df.head(12).sort_values("importance", ascending=True)
fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.barh(top_imp["feature"], top_imp["importance"], color="#1f6feb")
ax.set_xlabel("Feature Importance (Gain / Split Share)")
ax.set_title(f"XGBoost Top Feature Importances (lr={best_lr}, best_iter={best_model.best_iteration})")
plt.tight_layout()
plot_path = Path("reports/xgb_breast_cancer_feature_importance.png")
plt.savefig(plot_path, dpi=200)
print(f"Saved feature importance plot to {plot_path}")