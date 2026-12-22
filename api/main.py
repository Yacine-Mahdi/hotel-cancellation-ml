"""REST API for the cancellation model.

Run from the project root:
    uvicorn api.main:app --reload --port 8000
Interactive documentation: http://localhost:8000/docs
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import example_booking, load_artifact, predict_bookings, records, to_frame  # noqa: E402

Month = Literal["January", "February", "March", "April", "May", "June", "July",
                "August", "September", "October", "November", "December"]


class Booking(BaseModel):
    """A booking, with only the information known when it is made."""
    model_config = ConfigDict(json_schema_extra={"example": example_booking()})

    hotel: Literal["City Hotel", "Resort Hotel"]
    lead_time: int = Field(ge=0, le=800, description="days between booking and arrival")
    arrival_date_year: int = Field(2017, ge=2015, le=2100)
    arrival_date_month: Month
    arrival_date_day_of_month: int = Field(12, ge=1, le=31)
    stays_in_weekend_nights: int = Field(1, ge=0, le=30)
    stays_in_week_nights: int = Field(3, ge=0, le=60)
    adults: int = Field(2, ge=0, le=60)
    children: int = Field(0, ge=0, le=10)
    babies: int = Field(0, ge=0, le=10)
    meal: Literal["BB", "HB", "FB", "SC"] = "BB"
    market_segment: str = Field("Online TA", min_length=1)
    distribution_channel: str = Field("TA/TO", min_length=1)
    is_repeated_guest: Literal[0, 1] = 0
    previous_cancellations: int = Field(0, ge=0)
    previous_bookings_not_canceled: int = Field(0, ge=0)
    reserved_room_type: str = Field("A", min_length=1, max_length=1)
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"] = "No Deposit"
    agent: Optional[int] = Field(None, description="travel agent id, null if none")
    company: Optional[int] = Field(None, description="company id, null if none")
    customer_type: Literal["Transient", "Transient-Party", "Contract", "Group"] = "Transient"
    adr: float = Field(110.0, ge=0, le=1000, description="average daily rate (EUR)")
    required_car_parking_spaces: int = Field(0, ge=0, le=8)
    total_of_special_requests: int = Field(1, ge=0, le=5)


class Prediction(BaseModel):
    probability: float = Field(description="calibrated probability of cancellation")
    stay_value: float = Field(description="adr x nights: revenue lost if the room stays empty")
    decision_threshold: float = Field(description="C_FP / (C_FP + stay_value)")
    overbook: bool = Field(description="True = safe to resell this room")
    expected_cost_if_overbook: float
    expected_cost_if_not: float


class BatchRequest(BaseModel):
    bookings: list[Booking] = Field(min_length=1, max_length=1000)
    fp_cost: Optional[float] = Field(None, gt=0, description="cost of relocating a guest (EUR)")


STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        STATE["artifact"] = load_artifact()
    except FileNotFoundError as e:
        STATE["error"] = str(e)
    yield
    STATE.clear()


app = FastAPI(
    title="OverbookIQ — Hotel cancellation API",
    version="1.0.0",
    lifespan=lifespan,
    description="Estimates the probability that a booking is cancelled and recommends "
                "whether to overbook by minimising the expected cost.",
)


def _artifact() -> dict:
    if "artifact" not in STATE:
        raise HTTPException(503, STATE.get("error", "model not loaded"))
    return STATE["artifact"]


@app.get("/health")
def health():
    a = STATE.get("artifact")
    return {"status": "ok" if a else "no-model", "name": a and a["name"]}


@app.get("/model")
def model_info():
    a = _artifact()
    return {k: v for k, v in a.items() if k != "model"}


@app.post("/predict", response_model=Prediction)
def predict_one(booking: Booking, fp_cost: Optional[float] = None):
    if fp_cost is not None and fp_cost <= 0:
        raise HTTPException(422, "fp_cost must be positive")
    out = predict_bookings(_artifact(), to_frame([booking.model_dump()]), fp_cost)
    return records(out)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    out = predict_bookings(_artifact(), to_frame([b.model_dump() for b in req.bookings]), req.fp_cost)
    return records(out)
