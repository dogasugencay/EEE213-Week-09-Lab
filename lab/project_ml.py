"""EEE213 term project - three models compared on the Airfoil Self-Noise data (UCI).

Run from the repository folder:   python3 lab/project_ml.py
Task: predict the scaled sound pressure level (dB) of an airfoil from frequency (Hz),
angle of attack (deg), chord length (m), free-stream velocity (m/s) and
suction-side displacement thickness (m).

A "run" is one wind-tunnel condition (angle, chord, velocity). Its rows differ only in
frequency, so whole runs are kept together: no run is in both training and test, or in
both parts of a cross-validation fold. Hyperparameters are chosen by 5-fold
cross-validation on the training runs only. The diagnostics (learning curve, residuals,
permutation importance) also use only the validation folds of the training runs.
The test runs are used once, at the end. Writes three figures to figures/.
"""
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit, KFold,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 0
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "airfoil_self_noise.csv"
FIGURES = ROOT / "figures"
FEATURES = ["frequency_Hz", "angle_deg", "chord_m", "velocity_m_s", "thickness_m"]
TARGET = "level_dB"
SCORE = "neg_mean_absolute_error"

df = pd.read_csv(DATA)
run = df.groupby(["angle_deg", "chord_m", "velocity_m_s"]).ngroup().to_numpy()
X, y = df[FEATURES], df[TARGET]
print(f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, "
      f"scikit-learn {sklearn.__version__}; seed {SEED}")
print(f"[data] {len(df)} rows, {run.max() + 1} runs, missing values {int(df.isna().sum().sum())}, "
      f"duplicate rows {int(df.duplicated().sum())}")
print(f"[data] {TARGET}: mean {y.mean():.2f}, std {y.std():.2f}, min {y.min():.2f}, max {y.max():.2f} dB")

tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, run))
X_tr, y_tr, g_tr = X.iloc[tr], y.iloc[tr], run[tr]
X_te, y_te, g_te = X.iloc[te], y.iloc[te], run[te]
print(f"[split] training {len(tr)} rows / {len(set(g_tr))} runs, test {len(te)} rows / {len(set(g_te))} runs, "
      f"runs in both: {len(set(g_tr) & set(g_te))}")

bands = np.sort(X_tr["frequency_Hz"].unique())
print(f"[EDA, training rows] {len(bands)} frequency bands from {bands[0]} to {bands[-1]} Hz, "
      f"each {(bands[1:] / bands[:-1]).min():.2f} to {(bands[1:] / bands[:-1]).max():.2f} times the previous one")
print(f"[EDA, training rows] correlation of angle and thickness: "
      f"{X_tr['angle_deg'].corr(X_tr['thickness_m']):.2f}")


def make(model):
    """log10(frequency), then scaling fitted on the training part only, then the model."""
    log_f = ColumnTransformer([("log", FunctionTransformer(np.log10), ["frequency_Hz"])],
                              remainder="passthrough")
    return Pipeline([("log_f", log_f), ("scale", StandardScaler()), ("model", model)])


candidates = {
    "dummy (training mean)": (DummyRegressor(), {}),
    "linear regression": (LinearRegression(), {}),
    "k-nearest neighbours": (KNeighborsRegressor(),
                             {"model__n_neighbors": [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]}),
    "random forest": (RandomForestRegressor(n_estimators=300, random_state=SEED),
                      {"model__max_features": [1, 2, 3, 5], "model__min_samples_leaf": [1, 3, 5]}),
}
print("[CV] 5 folds of whole runs, seed 0; random forest uses 300 trees")
cv = GroupKFold(5, shuffle=True, random_state=SEED)
fitted, cv_mean = {}, {}
for name, (model, grid) in candidates.items():
    s = GridSearchCV(make(model), grid, cv=cv, scoring=SCORE).fit(X_tr, y_tr, groups=g_tr)
    folds = -np.array([s.cv_results_[f"split{i}_test_score"] for i in range(5)])
    fitted[name], cv_mean[name] = s.best_estimator_, folds[:, s.best_index_].mean()
    best = {k.replace("model__", ""): v for k, v in s.best_params_.items()}
    print(f"[CV] {name}: chosen {best or 'no hyperparameter'}, validation MAE "
          f"{cv_mean[name]:.3f} +/- {folds[:, s.best_index_].std(ddof=1):.3f} dB")
    if name == "k-nearest neighbours":
        for k, mae in zip(grid["model__n_neighbors"], folds.mean(axis=0)):
            print(f"       k = {k:>3}: {mae:.3f} dB")
chosen = min(cv_mean, key=cv_mean.get)
print(f"[CV] lowest validation MAE: {chosen}")

for name, m in list(fitted.items())[1:]:
    r = -cross_val_score(m, X_tr, y_tr, cv=KFold(5, shuffle=True, random_state=SEED), scoring=SCORE)
    print(f"[leak] {name}: MAE {r.mean():.3f} dB if rows, not runs, are shuffled into folds "
          f"(optimistic; run-wise {cv_mean[name]:.3f} dB)")

# ---------------- diagnostics of the chosen model, training runs only ----------------
folds = list(cv.split(X_tr, y_tr, g_tr))
model = fitted[chosen]

# Learning curve: fit on a growing number of whole runs, score on the held-out fold.
rng = np.random.RandomState(SEED)
orders = [rng.permutation(np.unique(g_tr[a])) for a, _ in folds]
FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]
curve = []
for frac in FRACTIONS:
    n_runs, e_tr, e_va = [], [], []
    for (a, b), order in zip(folds, orders):
        keep = order[:max(1, round(frac * len(order)))]
        rows = a[np.isin(g_tr[a], keep)]
        m = clone(model).fit(X_tr.iloc[rows], y_tr.iloc[rows])
        n_runs.append(len(keep))
        e_tr.append(mean_absolute_error(y_tr.iloc[rows], m.predict(X_tr.iloc[rows])))
        e_va.append(mean_absolute_error(y_tr.iloc[b], m.predict(X_tr.iloc[b])))
    curve.append((np.mean(n_runs), np.mean(e_tr), np.mean(e_va)))
    print(f"[learning curve] {curve[-1][0]:5.1f} runs: training MAE {curve[-1][1]:.3f} dB, "
          f"validation MAE {curve[-1][2]:.3f} dB")

# Residuals and permutation importance on the held-out folds.
resid = np.empty(len(y_tr))
drops = []
for a, b in folds:
    m = clone(model).fit(X_tr.iloc[a], y_tr.iloc[a])
    resid[b] = y_tr.iloc[b] - m.predict(X_tr.iloc[b])
    drops.append(permutation_importance(m, X_tr.iloc[b], y_tr.iloc[b], scoring=SCORE,
                                        n_repeats=10, random_state=SEED).importances_mean)
print(f"[residuals] measured minus predicted, validation folds: mean {resid.mean():.2f} dB, "
      f"std {resid.std(ddof=1):.2f} dB, largest absolute {np.abs(resid).max():.2f} dB")
angle = X_tr["angle_deg"].to_numpy()
for label, mask in [("angle up to 4 deg", angle <= 4), ("angle 4 to 12 deg", (angle > 4) & (angle <= 12)),
                    ("angle above 12 deg", angle > 12)]:
    print(f"[residuals] {label}: {mask.sum()} rows, mean {resid[mask].mean():.2f} dB, "
          f"std {resid[mask].std(ddof=1):.2f} dB, MAE {np.abs(resid[mask]).mean():.2f} dB")
q1, q4 = y_tr.quantile([0.25, 0.75])
print(f"[residuals] quietest quarter (below {q1:.1f} dB): mean {resid[(y_tr < q1).to_numpy()].mean():.2f} dB; "
      f"loudest quarter (above {q4:.1f} dB): mean {resid[(y_tr > q4).to_numpy()].mean():.2f} dB")
importance = pd.Series(np.mean(drops, axis=0), index=FEATURES).sort_values(ascending=False)
for name, v in importance.items():
    print(f"[importance] {name}: MAE rises by {v:.2f} dB when shuffled")

# ---------------- figures ----------------
INK, MUTED, GRID, BLUE, ORANGE = "#0b0b0b", "#52514e", "#e1e0d9", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "savefig.dpi": 160, "savefig.bbox": "tight"})
FIGURES.mkdir(exist_ok=True)
n, e_tr, e_va = np.array(curve).T
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(n, e_va, "o-", color=BLUE, lw=2, ms=7, label="validation")
ax.plot(n, e_tr, "s-", color=ORANGE, lw=2, ms=7, label="training")
ax.set(xlabel="Training runs (count)", ylabel="Mean absolute error (dB)", ylim=(0, None))
ax.legend(frameon=False)
fig.savefig(FIGURES / "ml_learning_curve.png")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.scatter(angle, resid, s=14, color=BLUE, alpha=0.35, linewidths=0)
ax.axhline(0, color=INK, lw=1)
ax.set(xlabel="Angle of attack (deg)", ylabel="Residual: measured - predicted (dB)")
fig.savefig(FIGURES / "ml_residuals.png")

NAMES = {"frequency_Hz": "Frequency", "angle_deg": "Angle of attack", "chord_m": "Chord length",
         "velocity_m_s": "Free-stream velocity", "thickness_m": "Displacement thickness"}
fig, ax = plt.subplots(figsize=(6.4, 3.0))
bars = ax.barh([NAMES[c] for c in importance.index[::-1]], importance.to_numpy()[::-1], height=0.55, color=BLUE)
ax.bar_label(bars, fmt="%.2f", padding=4, color=INK)
ax.grid(axis="y", visible=False)
ax.set(xlabel="Rise in validation MAE when shuffled (dB)")
fig.savefig(FIGURES / "ml_importance.png")

# ---------------- test runs, used once, after every choice above ----------------
print("[test] test set used once")
pred = {n: (m.predict(X_tr), m.predict(X_te)) for n, m in fitted.items()}
run_mae = {}
for name, (p_tr, p_te) in pred.items():
    run_mae[name] = pd.Series(np.abs(y_te.to_numpy() - p_te)).groupby(g_te).mean()
    print(f"[test] {name}: training MAE {mean_absolute_error(y_tr, p_tr):.3f} dB, "
          f"test MAE {mean_absolute_error(y_te, p_te):.3f} dB, "
          f"test RMSE {mean_squared_error(y_te, p_te) ** 0.5:.3f} dB, "
          f"worst test run {run_mae[name].max():.2f} dB")
for name in fitted:
    if name != chosen:
        print(f"[test] {chosen} beats {name} in "
              f"{int((run_mae[chosen] < run_mae[name]).sum())} of {len(run_mae[name])} test runs")
