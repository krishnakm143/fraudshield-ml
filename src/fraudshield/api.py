"""FastAPI service: real-time scoring, batch scoring, model metadata and drift report."""

from __future__ import annotations

import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from . import __version__
from .data import CATEGORIES
from .service import FraudService, ReplayConflict

log = logging.getLogger(__name__)

# The model is trained on USD amounts only; converting other currencies needs an FX feed that this
# service does not have, so they are rejected rather than silently scored as if they were dollars.
SUPPORTED_CURRENCIES = frozenset({"USD"})
MAX_AMOUNT = 1_000_000.0  # card transactions above this are out of scope (max in the training data: ~$7k)
MIN_TIMESTAMP = datetime(2000, 1, 1)
_IDENT = r"^[A-Za-z0-9_\-:.]+$"  # ids are opaque tokens, never free text (they reach the LLM prompt)

Ident = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=_IDENT)]


def max_clock_skew() -> timedelta:
    """How far in the future a transaction timestamp may be (clock skew, time-zone mistakes)."""
    return timedelta(seconds=float(os.getenv("FRAUDSHIELD_MAX_CLOCK_SKEW_S", "86400")))


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    txn_id: Ident | None = Field(None, description="Idempotency key: a replay returns the original decision")
    card_id: Ident = Field(examples=["C00042"])
    timestamp: datetime = Field(examples=["2026-03-31T02:14:00"], description="Naive = UTC; offsets are converted")
    amount: float = Field(gt=0, le=MAX_AMOUNT, examples=[899.0])
    currency: str = Field("USD", description="ISO 4217 code; only USD is supported by the current model")
    merchant_id: Ident | None = None
    merchant_category: str = Field(examples=["electronics"])
    channel: Literal["online", "pos"] = "pos"
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    country: str = Field(examples=["US"], description="ISO 3166-1 alpha-2")
    device_id: Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=_IDENT)] = "card_present"

    @field_validator("timestamp")
    @classmethod
    def _timestamp_in_range(cls, v: datetime) -> datetime:
        if v.tzinfo is not None:  # convert to UTC before dropping the offset (the store is UTC-naive)
            v = v.astimezone(UTC).replace(tzinfo=None)
        if v < MIN_TIMESTAMP:
            raise ValueError(f"timestamp before {MIN_TIMESTAMP:%Y-%m-%d} is not a plausible card transaction")
        limit = datetime.now(UTC).replace(tzinfo=None) + max_clock_skew()
        if v > limit:
            raise ValueError(f"timestamp is in the future (more than {max_clock_skew()} ahead of the server clock)")
        return v

    @field_validator("currency", mode="before")
    @classmethod
    def _currency_supported(cls, v: object) -> str:
        if not isinstance(v, str):
            raise ValueError("currency must be a 3-letter ISO 4217 code")
        code = v.strip().upper()
        if code not in SUPPORTED_CURRENCIES:
            raise ValueError(
                f"unsupported currency {v!r}: the model is trained on {sorted(SUPPORTED_CURRENCIES)} amounts; "
                "convert upstream"
            )
        return code

    @field_validator("country", mode="before")
    @classmethod
    def _country_code(cls, v: object) -> str:
        if not isinstance(v, str) or len(v.strip()) != 2 or not v.strip().isascii() or not v.strip().isalpha():
            raise ValueError("country must be an ISO 3166-1 alpha-2 code such as 'US'")
        return v.strip().upper()

    @field_validator("merchant_category")
    @classmethod
    def _known_category(cls, v: str) -> str:
        if v not in CATEGORIES:
            raise ValueError(f"merchant_category must be one of {CATEGORIES}")
        return v

    def as_record(self) -> dict:
        return self.model_dump()


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transactions: list[Transaction] = Field(min_length=1, max_length=5000)
    explain: bool = False
    commit: bool = True


_state: dict = {"service": None, "error": None}


def get_service() -> FraudService:
    if _state["service"] is None:
        try:
            _state["service"] = FraudService()
            _state["error"] = None
        except FileNotFoundError as exc:
            _state["error"] = f"no model available: {exc}"
            raise HTTPException(503, f"{_state['error']}. Run `fraudshield train` first.") from exc
        except Exception as exc:  # corrupt/tampered artefact, bad metadata, incompatible pickle ...
            log.exception("model registry could not be loaded")
            _state["error"] = f"model could not be loaded ({type(exc).__name__}: {exc})"
            raise HTTPException(503, f"{_state['error']}. Retrain with `fraudshield train`.") from exc
    return _state["service"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_service()
    except HTTPException as exc:  # start anyway; /health reports the problem
        log.warning(exc.detail)
    yield


app = FastAPI(
    title="FraudShield",
    version=__version__,
    description="Real-time card fraud scoring with explanations and drift monitoring.",
    lifespan=lifespan,
)


def _json_safe(obj):
    """Validation errors echo the input back; NaN/Infinity would crash the JSON encoder (HTTP 500)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, str) and len(obj) > 120:
        return obj[:120] + "..."
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))})


@app.get("/health")
def health() -> dict:
    svc = _state["service"]
    return {
        "status": "ok" if svc else "degraded",
        "model_loaded": svc is not None,
        "model_version": svc.metadata["version"] if svc else None,
        "error": None if svc else _state["error"],
        "version": __version__,
    }


@app.post("/score")
def score(
    txn: Transaction,
    explain: bool = Query(True, description="Include per-feature contributions"),
    summary: bool = Query(False, description="Include analyst summary (Claude, or offline template)"),
    commit: bool = Query(True, description="Update the card's online feature state with this transaction"),
) -> dict:
    try:
        return get_service().score(txn.as_record(), explain=explain, summary=summary, commit=commit)
    except ReplayConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/score/batch")
def score_batch(req: BatchRequest) -> dict:
    svc = get_service()
    try:
        results = svc.score_batch([t.as_record() for t in req.transactions], explain=req.explain, commit=req.commit)
    except ReplayConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    n_review = sum(r["decision"] == "review" for r in results)
    return {"n": len(results), "n_review": n_review, "model_version": svc.metadata["version"], "results": results}


@app.get("/model")
def model() -> dict:
    return get_service().model_info()


@app.get("/drift")
def drift(refresh: bool = False) -> dict:
    try:
        return get_service().drift(refresh=refresh)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
