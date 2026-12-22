# OverbookIQ — Hotel booking cancellation prediction

Machine Learning course project — ENET'Com Sfax, Prof. B. Ben Hamed, 2026–2027
Team: Eya MOUSII, Ilef LATRACH, Hanen FKI, Yacine MAHDI

A large share of hotel bookings are cancelled. If a hotel knew in advance which ones,
it could resell those rooms (overbooking); if it guesses wrong, it has to relocate a
guest and compensate them.

**Goal:** estimate, **at the moment a booking is made**, the probability that it will be
cancelled, then turn that probability into a **decision** (overbook or not) that
minimises the expected cost for the hotel.

## Key results

| Question | Answer | Where |
|---|---|---|
| Which columns leak the answer? | `reservation_status(_date)`, `assigned_room_type`, `booking_changes`, `days_in_waiting_list`; `country` is suspect. With every column the 2017 AUC is **1.00**; with the safe set it is **0.81**. | 02 |
| Do duplicates matter? | 31,994 exact duplicates. A deep tree scores **0.84** AUC in random CV with them, **0.71** without: the gain is artificial. | 02 |
| Is the past like the future? | No: the cancellation rate goes from **25%** (2015–2016) to **32%** (2017). | 01, 06 |
| Does our NumPy logistic regression match scikit-learn? | Yes: coefficients within **2·10⁻⁴**, same 2017 AUC (**0.8036**). With weak regularisation they diverge because of quasi-separation: **0 cancellations among 5,134 bookings with a parking request**. | 04 |
| Which model wins in cross-validation? | Nested CV: Random Forest **0.846**, gradient boosting 0.844, logistic regression 0.824, ours 0.822, tree 0.818, KNN 0.796. Random Forest beats logistic regression (corrected t-test, p < 0.001). | 05, 06 |
| …and on 2017? | **The ranking flips.** Logistic regression **0.803** vs Random Forest **0.794**; difference −0.009, 95% bootstrap CI **[−0.013 ; −0.006]**; McNemar p < 0.001. Under drift, the simpler model generalises better. | 06 |
| How fast does it degrade? | Monthly AUC falls from **0.85** (January 2017) to **0.75–0.78** (summer): the model must be retrained regularly. | 06 |
| What is it worth in euros? | 2017 cost without overbooking: **€5.47M**. With the per-booking **Bayes rule** on the logistic regression: about **€2.0–2.1M (−62%)**, against about €3.0M (−44%) with a 0.5 threshold. The Random Forest costs more than the logistic regression under the same rule. | 07 |
| What drives cancellations? | Lead time, travel agent, parking requests, special requests, previous cancellations. | 08 |
| Bias or variance? | Logistic regression: tiny train–validation gap (≈0.005) → no overfitting; more data helps only slightly. Trees: error is lowest around depth 6. | 09 |
| Are there natural segments? | **4 stable bookings segments** (bootstrap ARI ≈ 0.84) built without the label, with cancellation rates from **8%** (repeated guests) to **32%** (families / long-stay adults). Silhouette ≈ 0.2, so the segments overlap. | 10 |
| What is deployed? | One calibrated logistic regression (`models/model.joblib`): 2017 AUC **0.8036**, Bayes-rule cost **€2.07M**. Served by a FastAPI service, a Streamlit app and Docker Compose. | 11, `api/`, `app/` |

All tables are in `reports/results/`, all figures in `reports/figures/`.

## Dataset

**Hotel Booking Demand** — N. Antonio, A. de Almeida, L. Nunes (2019), *Data in Brief* 22, 41–49
(CC BY 4.0). 119,390 bookings from two Portuguese hotels, arrivals from July 2015 to
August 2017, 32 columns. Copy used:
[`rfordatascience/tidytuesday` — 2020-02-11](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-02-11),
stored in `data/hotel_bookings.csv`.

## Notebooks

Run them **in order**: each one reads the files written by the previous ones.

| # | Notebook | What it does | Main outputs |
|---|---|---|---|
| 01 | `01_data_audit` | Data quality, cleaning, temporal split (train 2015–2016 / test 2017) | `data/processed/train_clean.csv`, `test_clean.csv` |
| 02 | `02_leakage_audit` | Column-by-column leakage audit, proved with models; effect of duplicates | list of dropped columns |
| 03 | `03_preprocessing` | Feature engineering + preprocessing pipeline, baseline logistic regression | `train.csv`, `test.csv`, `features.json`, `models/preprocessor.joblib` (unfitted) |
| 04 | `04_logistic_scratch` | Logistic regression in NumPy (stable sigmoid, gradient check, gradient descent) vs scikit-learn; quasi-separation; learning rate | figures |
| 05 | `05_model_selection` | 6 model families tuned and scored with nested cross-validation | `models/tuned_params.json`, `05_nested_cv_*` |
| 06 | `06_tests_and_2017` | Nadeau–Bengio corrected t-test, 2017 evaluation, bootstrap CI, McNemar, monthly drift | `data/processed/test_predictions.csv`, `06_*` |
| 07 | `07_calibration_decision` | Calibration (Platt / isotonic), cost-based thresholds, Bayes decision rule, cost of each model in euros | `07_*` |
| 08 | `08_interpretability` | Permutation importance, coefficients, partial dependence, Random Forest MDI vs permutation | `08_*` |
| 09 | `09_bias_variance` | Learning and regularisation curves, Domingos bias–variance decomposition | `09_*` |
| 10 | `10_segmentation` | PCA and K-means from scratch, choice of k (elbow, silhouette, GMM BIC, bootstrap ARI), Ward and GMM comparison, segment profiles | `10_choose_k.csv`, `10_segment_profiles.csv`, `10_*.png` |
| 11 | `11_final_model` | Final calibrated logistic regression, verified against notebook 07 | `models/model.joblib` |

## Method — the choices that matter

| Choice | Why |
|---|---|
| Columns known only after booking are removed | Otherwise the model reads the answer (AUC 1.00) and is useless in practice. |
| Exact duplicates removed | Otherwise identical copies end up in both training and validation folds. |
| Temporal split: train 2015–2016, test 2017 | A deployed model predicts the future; this split also reveals the drift. |
| All preprocessing inside one `Pipeline`, saved **unfitted** | Imputation, encoding, target encoding and scaling are re-fitted on the training part of every fold: no leakage. |
| Cross-fitted target encoding for `agent`, `company` | Hundreds of levels; cross-fitting stops a row from contributing to its own encoding. |
| Nested cross-validation | Tuning and scoring on the same folds would make the score optimistic. |
| Corrected t-test, bootstrap, McNemar | Differences between models are tested, not eyeballed. |
| Thresholds and calibration chosen on training-period out-of-fold predictions | The 2017 test set is never used to choose anything. |
| Costs: €200 per relocated guest, stay value (rate × nights) for an empty room | Business assumptions, explicit in notebook 07. |
| Fixed seed `42` everywhere | Same results on every machine. |

## Getting started

Python 3.10 or newer.

```bash
git clone https://github.com/Yacine-Mahdi/hotel-cancellation-ml.git
cd hotel-cancellation-ml
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Then open `notebooks/` and run 01 → 11 (Run All in each). Notebook 05 takes about 7 minutes,
the others a few seconds to two minutes.

`models/preprocessor.joblib` was saved with scikit-learn 1.10: `requirements.txt` pins
that version so that every notebook can load it.

## Service

`src/predict.py` shares the feature engineering of notebook 03 and the Bayes decision rule of
notebook 11 between the API, the app and the tests. All three load `models/model.joblib`.

```bash
python -m pytest -q                     # 4 tests
uvicorn api.main:app --port 8000        # API: http://localhost:8000/docs
streamlit run app/streamlit_app.py      # app: http://localhost:8501
docker compose up --build               # API :8000 + app :8501
```

The Streamlit app loads the model locally by default; with `OVERBOOKIQ_API_URL=http://localhost:8000`
it calls the API instead (as in `docker-compose.yml`).

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "hotel": "City Hotel", "lead_time": 120, "arrival_date_year": 2017,
  "arrival_date_month": "July", "arrival_date_day_of_month": 12,
  "stays_in_weekend_nights": 1, "stays_in_week_nights": 3, "adults": 2,
  "meal": "BB", "market_segment": "Online TA", "distribution_channel": "TA/TO",
  "reserved_room_type": "A", "deposit_type": "No Deposit", "agent": 9,
  "customer_type": "Transient", "adr": 110.0, "total_of_special_requests": 1 }'
```

Response: calibrated cancellation probability, stay value, per-booking Bayes threshold,
`overbook` decision and the expected cost of each option. Other routes: `GET /health`,
`GET /model`, `POST /predict/batch` (up to 1,000 bookings, custom `fp_cost`).
Invalid inputs return a detailed 422 error.

## Next steps

- [x] Segmentation of bookings (PCA, K-means, hierarchical clustering, GMM; cluster stability)
- [x] Deployment: FastAPI service, Streamlit app, Docker

## References

- N. Antonio, A. de Almeida, L. Nunes (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49.
- C. Nadeau, Y. Bengio (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281.
- P. Domingos (2000). A unified bias-variance decomposition. *ICML*.
- J. Platt (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
- C. Elkan (2001). The foundations of cost-sensitive learning. *IJCAI*.
- S. Kaufman, S. Rosset, C. Perlich (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD*, 6(4).
- B. Ben Hamed, *Machine Learning*, chapters 2 (supervised) and 3 (unsupervised), ENET'Com, 2026–2027.
