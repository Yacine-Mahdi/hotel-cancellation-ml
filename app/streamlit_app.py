"""Streamlit interface for OverbookIQ.

Run from the project root:
    streamlit run app/streamlit_app.py

By default the app loads models/model.joblib locally. Set OVERBOOKIQ_API_URL
(e.g. http://localhost:8000) to query the FastAPI service instead.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import example_booking, load_artifact, predict_bookings, records, to_frame  # noqa: E402

RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
API_URL = os.environ.get("OVERBOOKIQ_API_URL")
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

st.set_page_config(page_title="OverbookIQ", layout="wide")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
plt.close("all")


@st.cache_resource
def artifact():
    return load_artifact()


@st.cache_data
def test_data():
    art = artifact()
    raw = pd.read_csv(ROOT / "data" / "processed" / "test_clean.csv")
    y = pd.read_csv(ROOT / "data" / "processed" / "test.csv")["is_canceled"].to_numpy()
    out = predict_bookings(art, to_frame(raw.to_dict("records")))
    return y, out["probability"].to_numpy(), out["stay_value"].to_numpy()


def table(name: str) -> pd.DataFrame | None:
    p = RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def figure(name: str, caption: str | None = None):
    p = FIGURES / name
    if p.exists():
        st.image(str(p), caption=caption)
    else:
        st.caption(f"Missing figure: {name}")


def predict_one(booking: dict, fp_cost: float) -> dict:
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/predict", json=booking, params={"fp_cost": fp_cost}, timeout=30)
        r.raise_for_status()
        return r.json()
    return records(predict_bookings(artifact(), to_frame([booking]), fp_cost))[0]


def total_cost(y: np.ndarray, flag: np.ndarray, value: np.ndarray, fp_cost: float) -> float:
    return float((flag & (y == 0)).sum() * fp_cost + value[~flag & (y == 1)].sum())


def page_predict():
    st.header("Predict the cancellation of a booking")
    st.caption("Only information known at booking time. Source: "
               + (f"API {API_URL}" if API_URL else "local model (models/model.joblib)"))
    ex = example_booking()
    with st.form("booking"):
        c1, c2, c3 = st.columns(3)
        with c1:
            hotel = st.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
            lead = st.number_input("Lead time (days)", 0, 800, ex["lead_time"])
            month = st.selectbox("Arrival month", MONTHS, index=6)
            day = st.number_input("Arrival day of month", 1, 31, ex["arrival_date_day_of_month"])
            we = st.number_input("Weekend nights", 0, 20, ex["stays_in_weekend_nights"])
            wk = st.number_input("Week nights", 0, 40, ex["stays_in_week_nights"])
        with c2:
            adults = st.number_input("Adults", 0, 10, ex["adults"])
            children = st.number_input("Children", 0, 10, ex["children"])
            babies = st.number_input("Babies", 0, 5, ex["babies"])
            adr = st.number_input("Average daily rate (EUR)", 0.0, 1000.0, ex["adr"])
            meal = st.selectbox("Meal", ["BB", "HB", "FB", "SC"])
            room = st.selectbox("Reserved room type", list("ABCDEFGH"))
        with c3:
            segment = st.selectbox("Market segment", ["Online TA", "Offline TA/TO", "Groups", "Direct",
                                                       "Corporate", "Complementary", "Aviation"])
            channel = st.selectbox("Distribution channel", ["TA/TO", "Direct", "Corporate", "GDS"])
            deposit = st.selectbox("Deposit type", ["No Deposit", "Non Refund", "Refundable"])
            customer = st.selectbox("Customer type", ["Transient", "Transient-Party", "Contract", "Group"])
            requests_ = st.number_input("Special requests", 0, 5, ex["total_of_special_requests"])
            parking = st.number_input("Parking spaces", 0, 3, ex["required_car_parking_spaces"])
        c4, c5, c6 = st.columns(3)
        repeated = c4.checkbox("Repeated guest")
        prev_c = c5.number_input("Previous cancellations", 0, 30, ex["previous_cancellations"])
        agent = c6.number_input("Agent id (0 = none)", 0, 600, ex["agent"] or 0)
        fp_cost = st.slider("Cost of relocating a guest (false positive, EUR)", 50, 600,
                            int(artifact()["fp_cost"]), 25)
        submitted = st.form_submit_button("Predict", type="primary")
    if not submitted:
        return
    booking = {**ex, "hotel": hotel, "lead_time": int(lead), "arrival_date_month": month,
               "arrival_date_day_of_month": int(day), "stays_in_weekend_nights": int(we),
               "stays_in_week_nights": int(wk), "adults": int(adults), "children": int(children),
               "babies": int(babies), "adr": float(adr), "meal": meal, "reserved_room_type": room,
               "market_segment": segment, "distribution_channel": channel, "deposit_type": deposit,
               "customer_type": customer, "total_of_special_requests": int(requests_),
               "required_car_parking_spaces": int(parking), "is_repeated_guest": int(repeated),
               "previous_cancellations": int(prev_c), "agent": int(agent) or None}
    try:
        r = predict_one(booking, fp_cost)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        return
    a, b, c = st.columns(3)
    a.metric("Cancellation probability", f"{r['probability']:.0%}")
    b.metric("Stay value", f"{r['stay_value']:.0f} EUR")
    c.metric("Decision threshold for this stay", f"{r['decision_threshold']:.0%}")
    if r["overbook"]:
        st.success(f"**Overbook this room.** Expected cost: {r['expected_cost_if_overbook']:.0f} EUR "
                   f"if overbooking vs {r['expected_cost_if_not']:.0f} EUR if not.")
    else:
        st.info(f"**Do not overbook.** Expected cost: {r['expected_cost_if_not']:.0f} EUR "
                f"if not overbooking vs {r['expected_cost_if_overbook']:.0f} EUR if overbooking.")
    st.caption("Bayes rule: overbook when P(cancel) > C_FP / (C_FP + stay value).")


def page_costs():
    st.header("From probability to decision: threshold and costs")
    y, p, v = test_data()
    st.caption(f"{len(y):,} bookings from 2017 (temporal test set, never used for training).")
    c1, c2 = st.columns([1, 2])
    with c1:
        fp = st.slider("Cost of a false positive (relocated guest, EUR)", 50, 600,
                       int(artifact()["fp_cost"]), 25)
        t = st.slider("Global threshold", 0.05, 0.95, 0.5, 0.01)
    never = total_cost(y, np.zeros(len(y), bool), v, fp)
    glob = total_cost(y, p >= t, v, fp)
    bayes = total_cost(y, p > fp / (fp + v), v, fp)
    with c1:
        st.metric("Cost without overbooking", f"{never / 1e6:.2f} M EUR")
        st.metric("Cost with the global threshold", f"{glob / 1e6:.2f} M EUR",
                  f"{(glob - never) / 1e6:+.2f} M EUR", delta_color="inverse")
        st.metric("Cost with the Bayes rule", f"{bayes / 1e6:.2f} M EUR",
                  f"{(bayes - never) / 1e6:+.2f} M EUR", delta_color="inverse")
        policies = table("07_decision_policies.csv")
        if policies is not None:
            st.caption("Notebook 07 reference (C_FP = 200 EUR):")
            st.dataframe(policies, hide_index=True)
    with c2:
        grid = np.linspace(0.05, 0.95, 91)
        curve = [total_cost(y, p >= s, v, fp) / 1e6 for s in grid]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(grid, curve, label="global threshold")
        ax.axhline(bayes / 1e6, color="tab:green", ls="--", label="Bayes rule (per booking)")
        ax.axvline(t, color="tab:red", alpha=0.5)
        ax.set_xlabel("threshold")
        ax.set_ylabel("total cost (M EUR)")
        ax.legend()
        st.pyplot(fig)
        flags = p >= t
        cm = pd.DataFrame([[int(np.sum(~flags & (y == 0))), int(np.sum(flags & (y == 0)))],
                           [int(np.sum(~flags & (y == 1))), int(np.sum(flags & (y == 1)))]],
                          index=["showed up", "cancelled"], columns=["not flagged", "flagged"])
        st.dataframe(cm)


def page_results():
    st.header("Project results")
    tabs = st.tabs(["Key numbers", "Leakage & drift", "Models & tests", "Calibration & decision",
                    "Interpretability", "Bias–variance"])
    with tabs[0]:
        for name in ["07_model_costs.csv", "07_decision_policies.csv"]:
            t = table(name)
            if t is not None:
                st.subheader(name)
                st.dataframe(t, hide_index=True)
    with tabs[1]:
        figure("06_monthly_drift.png")
        t = table("06_monthly_drift.csv")
        if t is not None:
            st.dataframe(t, hide_index=True)
    with tabs[2]:
        figure("05_nested_cv_boxplot.png")
        for name in ["05_nested_cv_summary.csv", "06_significance_tests.csv"]:
            t = table(name)
            if t is not None:
                st.dataframe(t, hide_index=True)
    with tabs[3]:
        figure("07_reliability.png")
        figure("07_cost_curve.png")
        t = table("07_calibration.csv")
        if t is not None:
            st.dataframe(t, hide_index=True)
    with tabs[4]:
        figure("08_permutation_importance.png")
        figure("08_logreg_coefficients.png")
        figure("08_partial_dependence.png")
    with tabs[5]:
        figure("09_learning_curve.png")
        figure("09_regularization_curve.png")
        figure("09_bias_variance.png")


def page_segments():
    st.header("Booking segments (unsupervised)")
    st.caption("Built without `is_canceled`; the cancellation rate is only used to describe the segments.")
    figure("10_segments_pca.png", "Four segments in the PCA plane")
    c1, c2 = st.columns(2)
    with c1:
        t = table("10_segment_profiles.csv")
        if t is not None:
            st.subheader("Segment profiles")
            st.dataframe(t)
    with c2:
        t = table("10_choose_k.csv")
        if t is not None:
            st.subheader("Choosing k (inertia, silhouette, GMM BIC, bootstrap ARI)")
            st.dataframe(t, hide_index=True)
    figure("10_choose_k.png")
    figure("10_pca_variance.png")
    figure("10_dendrogram.png")
    t = table("10_pca_loadings.csv")
    if t is not None:
        st.subheader("PCA loadings")
        st.dataframe(t)


PAGES = {
    "Predict": page_predict,
    "Threshold & costs": page_costs,
    "Results": page_results,
    "Segments": page_segments,
}

choice = st.sidebar.radio("Page", list(PAGES))
st.sidebar.markdown("---")
try:
    a = artifact()
    st.sidebar.caption(f"Model: {a['name']} | C_FP = {a['fp_cost']:.0f} EUR")
except FileNotFoundError as e:
    st.sidebar.caption(str(e))
PAGES[choice]()
