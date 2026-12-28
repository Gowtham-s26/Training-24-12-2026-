from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

Path("reports").mkdir(exist_ok=True)

# --- Part A: Synthetic Blobs (300 points, 4 centers) ---
X_blobs, _ = make_blobs(n_samples=300, centers=4, random_state=7)

k_values = list(range(2, 9))
inertias = []
silhouettes = []

for k in k_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_blobs)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_blobs, labels))

best_idx = int(np.argmax(silhouettes))
best_k = k_values[best_idx]
best_sil = silhouettes[best_idx]

print("k | inertia   | silhouette_score")
for k, iner, sil in zip(k_values, inertias, silhouettes):
    marker = " <-- best" if k == best_k else ""
    print(f"{k} | {iner:9.2f} | {sil:.4f}{marker}")

print(f"\nBest k by silhouette: {best_k} (score about {best_sil:.2f})")

# Plot 1: Elbow curve (inertia) + Silhouette side-by-side
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(k_values, inertias, marker="o", color="#1f6feb")
axes[0].set_title("Elbow Curve (Inertia vs. k)")
axes[0].set_xlabel("Number of clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].set_xticks(k_values)
axes[0].grid(True, linestyle=":", alpha=0.6)

axes[1].plot(k_values, silhouettes, marker="s", color="#0f766e")
axes[1].axvline(best_k, color="red", linestyle="--", label=f"Best k={best_k}")
axes[1].set_title("Silhouette Score vs. k")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(k_values)
axes[1].grid(True, linestyle=":", alpha=0.6)
axes[1].legend()

plt.tight_layout()
elbow_path = Path("reports/kmeans_blobs_elbow_silhouette.png")
plt.savefig(elbow_path, dpi=200)
print(f"Saved elbow/silhouette plot to {elbow_path}")

# Plot 2: Final clusters with centroids
final_km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
final_labels = final_km.fit_predict(X_blobs)

fig, ax = plt.subplots(figsize=(7.5, 5.5))
scatter = ax.scatter(
    X_blobs[:, 0], X_blobs[:, 1], c=final_labels, cmap="tab10", alpha=0.8, edgecolors="none"
)
ax.scatter(
    final_km.cluster_centers_[:, 0],
    final_km.cluster_centers_[:, 1],
    c="black",
    marker="X",
    s=220,
    edgecolors="white",
    linewidths=1.2,
    label="Centroids",
)
ax.set_title(f"K-Means Clusters on Blobs (k={best_k})")
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.legend()
ax.grid(True, linestyle=":", alpha=0.5)
plt.tight_layout()
clusters_path = Path("reports/kmeans_blobs_clusters.png")
plt.savefig(clusters_path, dpi=200)
print(f"Saved cluster plot to {clusters_path}")

# --- Part B: Mall Customers-Style Segmentation (Annual Income, Spending Score) ---
rng = np.random.default_rng(42)
segment_specs = [
    (40, 25, 45),   # low income, low spend
    (40, 80, 45),   # low income, high spend
    (70, 50, 50),   # mid income, mid spend
    (105, 22, 45),  # high income, low spend (savers)
    (105, 82, 45),  # high income, high spend (targets)
]
mall_rows = []
for inc_mean, spd_mean, n in segment_specs:
    inc = np.clip(rng.normal(inc_mean, 8, n), 15, 140)
    spd = np.clip(rng.normal(spd_mean, 8, n), 1, 99)
    mall_rows.append(np.column_stack([inc, spd]))

mall_df = pd.DataFrame(
    np.vstack(mall_rows),
    columns=["annual_income_k", "spending_score"],
)

scaler = StandardScaler()
X_mall_scaled = scaler.fit_transform(mall_df)

mall_k = 5
mall_km = KMeans(n_clusters=mall_k, n_init=10, random_state=42)
mall_df["cluster"] = mall_km.fit_predict(X_mall_scaled)

centers_orig = scaler.inverse_transform(mall_km.cluster_centers_)
summary = (
    mall_df.groupby("cluster")[["annual_income_k", "spending_score"]]
    .agg(["count", "mean"])
    .round(1)
)
print("\nMall Customers segment summary:")
print(summary.to_string())

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(
    mall_df["annual_income_k"],
    mall_df["spending_score"],
    c=mall_df["cluster"],
    cmap="tab10",
    alpha=0.8,
)
ax.scatter(
    centers_orig[:, 0],
    centers_orig[:, 1],
    c="black",
    marker="X",
    s=220,
    edgecolors="white",
    linewidths=1.2,
    label="Centroids",
)
ax.set_title("Mall Customers Segmentation (k=5)")
ax.set_xlabel("Annual Income ($k)")
ax.set_ylabel("Spending Score (1-100)")
ax.legend()
ax.grid(True, linestyle=":", alpha=0.5)
plt.tight_layout()
mall_path = Path("reports/kmeans_mall_segments.png")
plt.savefig(mall_path, dpi=200)
print(f"Saved Mall Customers plot to {mall_path}")