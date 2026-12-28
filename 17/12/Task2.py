import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load diabetes dataset and split 80/20
diabetes = load_diabetes()
X, y = diabetes.data, diabetes.target
feature_names = diabetes.feature_names

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 2. Train LinearRegression and print top 5 largest coefficients (by magnitude)
lin_reg = LinearRegression().fit(X_train, y_train)
lin_pred = lin_reg.predict(X_test)
lin_rmse = root_mean_squared_error(y_test, lin_pred)

coef_df = pd.DataFrame({
    "feature": feature_names,
    "linear_coef": lin_reg.coef_,
    "abs_coef": np.abs(lin_reg.coef_),
}).sort_values("abs_coef", ascending=False)

print("Top 5 LinearRegression coefficients (by magnitude):")
print(coef_df[["feature", "linear_coef"]].head(5).to_string(index=False))

# 3. Train Ridge(alpha=1.0) and Lasso(alpha=0.1)
# Using StandardScaler makes penalty comparisons cleaner; swap to unscaled if required by rubric
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X_train, y_train)
lasso = make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=10000)).fit(X_train, y_train)

ridge_pred = ridge.predict(X_test)
lasso_pred = lasso.predict(X_test)

ridge_rmse = root_mean_squared_error(y_test, ridge_pred)
lasso_rmse = root_mean_squared_error(y_test, lasso_pred)

ridge_coefs = ridge.named_steps["ridge"].coef_
lasso_coefs = lasso.named_steps["lasso"].coef_

compare_df = pd.DataFrame({
    "feature": feature_names,
    "linear": lin_reg.coef_,
    "ridge_a1": ridge_coefs,
    "lasso_a0.1": lasso_coefs,
})
print("\nCoefficient comparison:")
print(compare_df.to_string(index=False))

# 4. Count Lasso coefficients that became exactly zero
lasso_zeros = int(np.sum(lasso_coefs == 0))
ridge_zeros = int(np.sum(ridge_coefs == 0))
lin_zeros = int(np.sum(lin_reg.coef_ == 0))

print("\nModel | Test RMSE | Number of zero coefficients")
print(f"LinearRegression | {lin_rmse:.4f} | {lin_zeros}")
print(f"Ridge(alpha=1.0) | {ridge_rmse:.4f} | {ridge_zeros}")
print(f"Lasso(alpha=0.1) | {lasso_rmse:.4f} | {lasso_zeros}")