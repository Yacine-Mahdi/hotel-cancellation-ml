# OverbookIQ — Hotel booking cancellation prediction

> 🇫🇷 Version française : [README.fr.md](README.fr.md)

Machine Learning course project — ENET'Com Sfax, Prof. B. Ben Hamed, 2026–2027
Team: _Name 1, Name 2, Name 3, Name 4_

> **Status: project started.** This README describes the problem, the objectives and the
> plan. Results will be added as the work progresses.

## The problem

A large share of hotel bookings are cancelled. If a hotel knew in advance which ones,
it could resell those rooms (overbooking); if it guesses wrong, it has to relocate a
guest and compensate them.

**Goal:** estimate, **at the moment a booking is made**, the probability that it will be
cancelled, then turn that probability into a **decision** (overbook or not) that
minimises the expected cost for the hotel.

## Dataset

**Hotel Booking Demand** — N. Antonio, A. de Almeida, L. Nunes (2019), *Data in Brief* 22, 41–49
(CC BY 4.0). 119,390 bookings from two Portuguese hotels (a city hotel and a resort),
arrivals from July 2015 to August 2017, 32 columns: lead time, stay length, guests,
meal plan, market segment, distribution channel, deposit type, agent, price, special
requests, and the target `is_canceled`.

Copy used: [`rfordatascience/tidytuesday` — 2020-02-11](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-02-11),
stored in `data/hotel_bookings.csv`.

Why this dataset: it is real and messy (duplicates, missing values, high-cardinality
categories, columns recorded after the booking), it spans time, and the prediction leads
to a business decision with real costs.

## Questions we want to answer

1. Which columns are actually known at booking time, and which ones **leak** the answer?
2. How well can cancellations be predicted **on future bookings**, not just on a random split?
3. Are the differences between models **statistically significant**?
4. Are the predicted probabilities **reliable** (calibrated)?
5. Which **decision threshold** minimises the cost for the hotel — and is 0.5 a good choice?
6. Which booking characteristics drive cancellations?
7. Are there natural **segments** of bookings, and do they cancel differently?

## Planned approach

| Step | What we will do | Course link |
|---|---|---|
| 1. Data audit | Data quality (duplicates, missing values, outliers), evolution of the cancellation rate over time | Ch. 2 — preprocessing |
| 2. Leakage audit | Classify every column as known / unknown at booking time; measure the effect of each suspect column | Ch. 2 — generalisation |
| 3. Preprocessing | One scikit-learn `Pipeline`: feature engineering, imputation, encoding (one-hot, target encoding), scaling | Ch. 2 — preprocessing |
| 4. From-scratch algorithms | Logistic regression (gradient descent), PCA and K-means in NumPy, validated against scikit-learn | Ch. 2 §4, Ch. 3 §2, §4 |
| 5. Model selection | Logistic regression, KNN, decision tree, Random Forest, gradient boosting / XGBoost, tuned with **nested cross-validation** | Ch. 2 §3–10 |
| 6. Statistical comparison | Corrected resampled t-test (Nadeau–Bengio), McNemar, bootstrap confidence intervals | Ch. 2 §11 |
| 7. Temporal evaluation | Train on 2015–2016, test on 2017; monitor drift month by month | Ch. 2 — validation |
| 8. Calibration & decision | Reliability diagrams, Platt / isotonic calibration, cost-based threshold, Bayes decision rule | Ch. 2 §11 |
| 9. Interpretation | Permutation importance, partial dependence | Ch. 2 |
| 10. Bias–variance | Measured decomposition, learning and validation curves | Ch. 2 §1 |
| 11. Segmentation | PCA, K-means, hierarchical clustering, GMM; choice of k and cluster stability | Ch. 3 |
| 12. Deployment | FastAPI service, Streamlit app, Docker, automated tests | — |

## Deliverables

- [ ] Reproducible pipeline (`scripts/run_all.py`) producing every table and figure
- [ ] From-scratch implementations with tests against scikit-learn
- [ ] Trained model + REST API (FastAPI)
- [ ] Interactive app (Streamlit)
- [ ] Docker Compose setup
- [ ] Written report and oral presentation

## Tech stack

Python · NumPy · pandas · scikit-learn · SciPy · matplotlib · XGBoost (optional) ·
FastAPI · Pydantic · Streamlit · Docker · pytest

## Planned structure

```
.
├── data/                 # dataset + data dictionary
├── src/hotelml/          # ML code (data, features, models, evaluation, decision, scratch/)
├── scripts/              # end-to-end pipeline
├── reports/              # generated tables and figures
├── models/               # trained model
├── api/                  # FastAPI service
├── app/                  # Streamlit app
├── tests/                # pytest
└── docs/                 # report and presentation material
```

## Getting started

Python 3.10 or newer.

```bash
git clone https://github.com/Yacine-Mahdi/hotel-cancellation-ml.git
cd hotel-cancellation-ml
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## References

- N. Antonio, A. de Almeida, L. Nunes (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49.
- C. Nadeau, Y. Bengio (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
- P. Domingos (2000). A unified bias-variance decomposition. *ICML*.
- C. Elkan (2001). The foundations of cost-sensitive learning. *IJCAI*.
- S. Kaufman, S. Rosset, C. Perlich (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD*, 6(4).
- B. Ben Hamed, *Machine Learning*, chapters 2 (supervised) and 3 (unsupervised), ENET'Com, 2026–2027.
