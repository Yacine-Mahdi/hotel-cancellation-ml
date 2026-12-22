"""Shared prediction logic for the API, the Streamlit app and the tests."""
from __future__ import annotations

import calendar
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
LEAKS = ["reservation_status", "reservation_status_date", "assigned_room_type",
         "booking_changes", "days_in_waiting_list", "country"]
DATE_COLS = ["arrival_date", "arrival_date_year", "arrival_date_month",
             "arrival_date_week_number", "arrival_date_day_of_month"]


@lru_cache(maxsize=2)
def load_artifact(path: str | Path | None = None) -> dict:
    p = Path(path or MODEL_PATH)
    if not p.exists():
        raise FileNotFoundError(f"Model not found at {p}. Run notebook 11_final_model.ipynb first.")
    return joblib.load(p)


def to_frame(bookings) -> pd.DataFrame:
    rows = [b.model_dump() if hasattr(b, "model_dump") else dict(b) for b in bookings]
    df = pd.DataFrame(rows)
    year = df["arrival_date_year"].astype(int)
    month = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    day = np.minimum(df["arrival_date_day_of_month"].astype(int),
                     [calendar.monthrange(y, m)[1] for y, m in zip(year, month)])
    date = pd.to_datetime(dict(year=year, month=month, day=day))
    df["arrival_date"] = date.dt.strftime("%Y-%m-%d")
    df["arrival_date_week_number"] = date.dt.strftime("%U").astype(int)
    return df


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.drop(columns=[c for c in LEAKS if c in data.columns]).copy()

    nights = data["stays_in_weekend_nights"] + data["stays_in_week_nights"]
    guests = data["adults"] + data["children"] + data["babies"]
    data["total_nights"] = nights
    data["weekend_share"] = np.where(nights > 0, data["stays_in_weekend_nights"] / nights.replace(0, 1), 0)
    data["has_children"] = ((data["children"] + data["babies"]) > 0).astype(int)
    data["log_lead_time"] = np.log1p(data["lead_time"])
    data["adr_per_person"] = data["adr"] / guests

    month = data["arrival_date_month"].map({m: i for i, m in enumerate(MONTHS)})
    data["month_sin"] = np.sin(2 * np.pi * month / 12)
    data["month_cos"] = np.cos(2 * np.pi * month / 12)
    data["week_sin"] = np.sin(2 * np.pi * data["arrival_date_week_number"] / 53)
    data["week_cos"] = np.cos(2 * np.pi * data["arrival_date_week_number"] / 53)
    data["arrival_weekday"] = pd.to_datetime(data["arrival_date"]).dt.day_of_week

    data["has_agent"] = data["agent"].notna().astype(int)
    data["has_company"] = data["company"].notna().astype(int)
    for col in ["agent", "company"]:
        data[col] = data[col].apply(lambda v: "none" if pd.isna(v) else str(int(v)))

    return data.drop(columns=DATE_COLS + ["stays_in_weekend_nights", "stays_in_week_nights"])


def stay_value(bookings: pd.DataFrame, fallback: float) -> np.ndarray:
    value = (bookings["adr"].astype(float)
             * (bookings["stays_in_weekend_nights"].astype(float)
                + bookings["stays_in_week_nights"].astype(float))).to_numpy(float)
    return np.where(value > 0, value, fallback)


def predict_bookings(artifact: dict, bookings: pd.DataFrame, fp_cost: float | None = None) -> pd.DataFrame:
    fp_cost = float(fp_cost if fp_cost is not None else artifact["fp_cost"])
    X = add_features(bookings).reindex(columns=artifact["input_columns"])
    proba = artifact["model"].predict_proba(X)[:, 1]
    value = stay_value(bookings, artifact["fallback_fn_cost"])
    threshold = fp_cost / (fp_cost + value)
    overbook = proba > threshold
    return pd.DataFrame({
        "probability": proba,
        "stay_value": value,
        "decision_threshold": threshold,
        "overbook": overbook,
        "expected_cost_if_overbook": (1 - proba) * fp_cost,
        "expected_cost_if_not": proba * value,
    }, index=bookings.index)


def records(out: pd.DataFrame) -> list[dict]:
    return out.to_dict(orient="records")


def example_booking() -> dict:
    return {
        "hotel": "City Hotel",
        "lead_time": 120,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_day_of_month": 12,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 3,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "deposit_type": "No Deposit",
        "agent": 9,
        "company": None,
        "customer_type": "Transient",
        "adr": 110.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
    }
