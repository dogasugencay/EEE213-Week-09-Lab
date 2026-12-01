"""EEE213 Week 10 lab - k-nearest neighbours regression on the CCPP power-plant data.

Reproduces every number reported in Sections 3-4 of the Week 10 form and on
the Week 10 slides (slides/knn_week10.pdf).
Run from the repository folder:   python lab/w10_knn.py
Expects the data at data/ccpp.csv (relative to the repository folder).
Requirements: pandas, scikit-learn   (pip install pandas scikit-learn)

Task: predict PE (net electrical output, MW) from AT (degC), V (cm Hg),
AP (mbar) and RH (%).
Split as in Week 09: training = first 7,654 rows, test = last 1,914 rows,
no shuffling of the split itself.
Hyperparameter k (n_neighbors) is chosen by 5-fold cross-validation
(GridSearchCV, KFold with a fixed random seed) on the training rows only.
StandardScaler sits inside the Pipeline, so in every fold it is fitted on
that fold's training part only, and for the final model on all training rows.
The test set is used once, at the end. Metric: mean absolute error (MAE), MW.
"""
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent.parent / "data" / "ccpp.csv"
N_TRAIN = 7654
FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
K_VALUES = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]
N_FOLDS = 5
SEED = 0

df = pd.read_csv(DATA)
train, test = df.iloc[:N_TRAIN], df.iloc[N_TRAIN:]
X_tr, y_tr = train[FEATURES], train[TARGET]
X_te, y_te = test[FEATURES], test[TARGET]

print(f"Python {platform.python_version()}, pandas {pd.__version__}, "
      f"scikit-learn {sklearn.__version__}")
print(f"Data: {len(df)} rows, train {len(train)}, test {len(test)}")
print(f"Features: {', '.join(FEATURES)} | target: {TARGET} (MW)")

# ---------------- 5-fold cross-validation on the training rows ----------------
model = Pipeline([
    ("scale", StandardScaler()),
    ("knn", KNeighborsRegressor()),   # Euclidean distance, uniform weights
])
cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
search = GridSearchCV(model, {"knn__n_neighbors": K_VALUES}, cv=cv,
                      scoring="neg_mean_absolute_error")
search.fit(X_tr, y_tr)

sizes = [len(val) for _, val in cv.split(X_tr)]
print(f"\n[3.3] {N_FOLDS}-fold CV, seed {SEED}, validation fold sizes (rows): "
      f"{', '.join(map(str, sizes))}")

res = search.cv_results_
fold_mae = -np.array([res[f"split{i}_test_score"] for i in range(N_FOLDS)])
means, stds = fold_mae.mean(axis=0), fold_mae.std(axis=0, ddof=1)
print("[3.3] validation (CV) MAE per k, mean +/- sample std over 5 folds:")
for k, m, s in zip(K_VALUES, means, stds):
    print(f"      k = {k:>2}: {m:.3f} +/- {s:.3f} MW")
best = search.best_index_
k_best = search.best_params_["knn__n_neighbors"]
print(f"[3.3] chosen k = {k_best}: validation MAE {means[best]:.3f} +/- {stds[best]:.3f} MW")

# ---------------- final model: all training rows, test set used once ----------------
final = search.best_estimator_   # refitted on all 7,654 training rows
print(f"\n[final] k = {k_best}, fitted on all {N_TRAIN} training rows")
print(f"[final] training MAE {mean_absolute_error(y_tr, final.predict(X_tr)):.3f} MW "
      f"(each training row is its own nearest neighbour)")
print(f"[final] test MAE {mean_absolute_error(y_te, final.predict(X_te)):.3f} MW")

# ---------------- extra numbers shown on the slides ----------------
k1 = Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor(1))]).fit(X_tr, y_tr)
print(f"\n[slides] k = 1: training MAE {mean_absolute_error(y_tr, k1.predict(X_tr)):.2f} MW "
      f"(memorises every row)")
raw = KNeighborsRegressor(k_best).fit(X_tr, y_tr)   # same k, no scaling
print(f"[slides] k = {k_best} without scaling: test MAE "
      f"{mean_absolute_error(y_te, raw.predict(X_te)):.2f} MW")
x0 = X_te.iloc[[0]]                                   # first test row = file line 7656
_, nb = final.named_steps["knn"].kneighbors(final.named_steps["scale"].transform(x0))
print(f"[slides] first test row (file line {N_TRAIN + 2}): true PE {y_te.iloc[0]:.2f} MW")
for j in nb[0]:
    print(f"         neighbour file line {j + 2}: "
          + ", ".join(f"{c} {X_tr.iloc[j][c]:.2f}" for c in FEATURES)
          + f", PE {y_tr.iloc[j]:.2f} MW")
pred0 = final.predict(x0)[0]
print(f"[slides] prediction (mean of {k_best}) {pred0:.2f} MW, "
      f"abs error {abs(y_te.iloc[0] - pred0):.2f} MW")

# ---------------- references for Section 4 (same split, same metric) ----------------
base = mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))
lin = LinearRegression().fit(X_tr, y_tr)
print(f"\n[4.1] baseline (training mean PE {y_tr.mean():.2f} MW) test MAE {base:.2f} MW")
print(f"[4.3] linear regression on AT, V, AP, RH: training MAE "
      f"{mean_absolute_error(y_tr, lin.predict(X_tr)):.3f} MW, test MAE "
      f"{mean_absolute_error(y_te, lin.predict(X_te)):.3f} MW")
