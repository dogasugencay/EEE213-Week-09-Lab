# EEE213 term project: solar-cell maximum power point and airfoil-noise prediction

Site: https://dogasugencay.github.io/EEE213-Week-09-Lab/

Run from the repository folder (Python 3.9.6, versions in `requirements.txt`):

```
pip3 install -r requirements.txt
python3 lab/w11_mpp.py
python3 lab/project_ml.py
```

**Project files**

- `lab/w11_mpp.py` — solar-cell maximum power point with Newton's method (hand-derived derivative, finite-difference check, grid-search check); prints every number on the numerical page. Output: `lab/w11_mpp_output.txt`, figure: `figures/w11_iv_pv.png`.
- `lab/project_ml.py` — linear regression, k-nearest neighbours and random forest compared on the Airfoil Self-Noise data; prints every number on the data and model page. Output: `lab/project_ml_output.txt`, figures: `figures/ml_*.png`.
- `data/airfoil_self_noise.csv` — the project's dataset (1,503 rows; source, licence and units in `data/README.md`).
- `requirements.txt` — package versions.

Random seed: 0, set as `SEED` in `lab/project_ml.py` (split, folds, random forest, learning curve, permutation importance) and in `lab/w10_knn.py` (folds). `lab/w09.py` and `lab/w11_mpp.py` use no randomness.

**Earlier lab weeks (power-plant data, not used in the project's model comparison)**

- `lab/w09.py`, `lab/w09_output.txt` — Week 9 lab numbers.
- `lab/w10_knn.py`, `lab/w10_knn_output.txt` — Week 10 k-nearest neighbours; prints every number on `slides/knn_week10.pdf`.
- `data/ccpp.csv` — Combined Cycle Power Plant data (9,568 rows; AT °C, V cm Hg, AP mbar, RH %, PE MW). Split: first 7,654 rows training, last 1,914 rows test, no shuffling.
