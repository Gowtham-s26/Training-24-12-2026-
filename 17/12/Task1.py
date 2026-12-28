from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

Path("reports").mkdir(exist_ok=True)

# --- Task 1: Splits & Overfitting ---
data = load_breast_cancer()
X, y = data.data, data.target

print(f"Dataset shape: {X.shape}")
classes, counts = np.unique(y, return_counts=True)
for c, cnt in zip(classes, counts):
    print(f"  Class {c} ({data.target_names[c]}): {cnt} ({cnt / len(y):.2%})")

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

depths = [1, 3, 5, 10, None]
train_accs, val_accs = [], []

print("\nDepth | Train accuracy | Validation accuracy")
print("-" * 46)
for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    tr_acc = accuracy_score(y_train, clf.predict(X_train))
    va_acc = accuracy_score(y_val, clf.predict(X_val))
    train_accs.append(tr_acc)
    val_accs.append(va_acc)
    print(f"{str(d):5} | {tr_acc:14.4f} | {va_acc:19.4f}")

x_pos = np.arange(len(depths))
labels = [str(d) for d in depths]
best_idx = int(np.argmax(val_accs))
overfit_idx = min(best_idx + 1, len(depths) - 1)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(x_pos, train_accs, marker="o", label="Train Accuracy")
ax.plot(x_pos, val_accs, marker="s", label="Validation Accuracy")
ax.axvline(overfit_idx, color="red", linestyle="--", label="Overfitting begins")
ax.set_xticks(x_pos)
ax.set_xticklabels(labels)
ax.set_xlabel("max_depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision Tree Depth vs. Accuracy (Breast Cancer)")
ax.set_ylim(0.80, 1.03)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend()
plt.tight_layout()
plot_path = Path("reports/week2_day1_depth_vs_accuracy.png")
plt.savefig(plot_path, dpi=200)
print(f"\nSaved plot to {plot_path}")

# --- Task 2: Cross-Validation & Data Leakage ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pipe = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=42),
)
scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
print(
    f"\nCV scores: {np.round(scores, 2)} "
    f"mean {scores.mean():.2f} std {scores.std():.2f}"
)

# Leaky: fit scaler on full X before split
X_leaky_scaled = StandardScaler().fit_transform(X)
X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(
    X_leaky_scaled, y, test_size=0.20, random_state=42, stratify=y
)
leaky_acc = accuracy_score(
    y_te_l,
    LogisticRegression(max_iter=5000, random_state=42)
    .fit(X_tr_l, y_tr_l)
    .predict(X_te_l),
)

# Clean: split first, fit scaler on train only
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
scaler = StandardScaler()
X_tr_c_s = scaler.fit_transform(X_tr_c)
X_te_c_s = scaler.transform(X_te_c)
clean_acc = accuracy_score(
    y_te_c,
    LogisticRegression(max_iter=5000, random_state=42)
    .fit(X_tr_c_s, y_tr_c)
    .predict(X_te_c_s),
)

print(f"Leaky holdout accuracy: {leaky_acc:.4f}")
print(f"Clean holdout accuracy: {clean_acc:.4f}")