# Dataset 1 (term project): Airfoil Self-Noise

- **File:** `airfoil_self_noise.csv` — 1,503 rows (count), 6 columns, no missing values. Header names were added; the values are unchanged.
- **Source:** T. Brooks, D. Pope and M. Marcolini, *Airfoil Self-Noise* [Dataset], UCI Machine Learning Repository, 1989. https://archive.ics.uci.edu/dataset/291/airfoil+self+noise — DOI: https://doi.org/10.24432/C5VW2C
- **Copy used:** the UCI data as redistributed in the CRAN package LIC; it is identical to the copy in the CRAN package piRF.
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Content:** NASA wind-tunnel tests of NACA 0012 airfoil sections.

| Column | Meaning | Unit | Role |
|---|---|---|---|
| frequency_Hz | frequency | Hz | feature |
| angle_deg | angle of attack | deg | feature |
| chord_m | chord length | m | feature |
| velocity_m_s | free-stream velocity | m/s | feature |
| thickness_m | suction-side displacement thickness | m | feature |
| level_dB | scaled sound pressure level | dB | **target** |

Used by `lab/project_ml.py`. The Week 9 data below is not used in the project's model comparison.

# Dataset 2 (Weeks 09–10): Combined Cycle Power Plant (CCPP)

- **File:** `ccpp.csv` — 9,568 rows (counts), 5 columns, no missing values.
- **Source:** P. Tüfekci and H. Kaya, *Combined Cycle Power Plant* [Dataset], UCI Machine Learning Repository, 2014. https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant — DOI: https://doi.org/10.24432/C5002N
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Content:** hourly averages from a combined cycle power plant working at full load, 2006–2011.

| Column | Meaning | Unit | Role |
|---|---|---|---|
| AT | ambient temperature | °C | feature |
| V | exhaust vacuum | cm Hg | feature |
| AP | ambient pressure | mbar | feature |
| RH | relative humidity | % | feature |
| PE | net hourly electrical energy output | MW | **target** |

**Target:** PE (MW), predicted from AT, V, AP and RH.

**Split used in this project (Weeks 09–10):** training = first 7,654 rows, test = last 1,914 rows, no shuffling.

**Related paper:** P. Tüfekci, "Prediction of full load electrical power output of a base load operated combined cycle power plant using machine learning methods," *Int. J. Elect. Power Energy Syst.*, vol. 60, pp. 126–140, 2014.
