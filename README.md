# EEE213 — machine learning on the CCPP data (Week 09 and Week 10 labs)

Run from the repository folder:

```
python lab/w09.py
python lab/w10_knn.py
```

Requirements: Python 3, NumPy, pandas, scikit-learn (`pip install numpy pandas scikit-learn`; Week 09 needs only NumPy and pandas).

- `data/ccpp.csv` — Combined Cycle Power Plant data (9,568 rows; AT °C, V cm Hg, AP mbar, RH %, PE MW).
- `lab/w09.py` — reproduces every number in Sections 2.5 and 3–5 of the Week 09 form.
- `lab/w09_output.txt` — complete console output of the script.
- `lab/w10_knn.py` — Week 10: k-nearest neighbours regression; reproduces every number in Sections 3–4 of the Week 10 form and on the Week 10 slides.
- `lab/w10_knn_output.txt` — complete console output of the Week 10 script.
- `slides/knn_week10.pdf` — Week 10 method presentation (k-nearest neighbours).

Split: training = first 7,654 rows, test = last 1,914 rows, no shuffling; the code is deterministic, so no random seed is used.

Week 10: k (number of neighbours) is chosen by 5-fold cross-validation on the 7,654 training rows only (KFold, shuffle, random seed 0); features are standardised inside a scikit-learn Pipeline, so the scaler is fitted on training data only. The test set is used once, at the end.
