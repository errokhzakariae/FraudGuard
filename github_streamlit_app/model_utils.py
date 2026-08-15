from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_TRANSACTION_COLUMNS = [
    "transaction_id",
    "customer_id",
    "card_id",
    "transaction_datetime",
    "amount",
    "currency",
    "merchant_category",
    "merchant_country",
    "customer_country",
    "channel",
    "device_type",
    "card_present",
    "entry_mode",
    "merchant_risk_score",
    "customer_age",
    "account_age_days",
    "avg_transaction_amount_30d",
    "txn_count_1h",
    "txn_count_24h",
    "amount_to_avg_ratio",
    "is_foreign_transaction",
    "is_high_risk_country",
    "distance_from_home_km",
    "previous_fraud_flag",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "failed_login_attempts_24h",
    "chargeback_count_12m",
    "velocity_amount_24h",
    "ip_risk_score",
    "email_domain_age_days",
    "billing_shipping_mismatch",
]


DROP_FOR_MODEL = ["transaction_id", "customer_id", "card_id", "transaction_datetime", "is_fraud"]


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(values, -40, 40)))


def load_model_bundle(model_dir: str | Path) -> dict[str, Any]:
    model_dir = Path(model_dir)
    metadata_path = model_dir / "preprocessing.json"
    weights_path = model_dir / "fraud_logistic_model.npz"
    if not metadata_path.exists() or not weights_path.exists():
        raise FileNotFoundError(
            "Artefacts modele introuvables. Verifiez que `models/preprocessing.json` "
            "et `models/fraud_logistic_model.npz` sont presents."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    weights = np.load(weights_path)
    metadata["weights"] = weights["w"]
    metadata["bias"] = float(weights["b"][0])
    return metadata


def validate_transactions(df: pd.DataFrame) -> list[str]:
    return [column for column in REQUIRED_TRANSACTION_COLUMNS if column not in df.columns]


def prepare_features(df: pd.DataFrame, model: dict[str, Any]) -> pd.DataFrame:
    working = df.copy()
    working["transaction_datetime"] = pd.to_datetime(working["transaction_datetime"], errors="coerce")
    working["transaction_month"] = working["transaction_datetime"].dt.month.fillna(0).astype(int)
    working["transaction_day"] = working["transaction_datetime"].dt.day.fillna(0).astype(int)
    working = working.drop(columns=[column for column in DROP_FOR_MODEL if column in working.columns])

    for column in working.columns:
        if working[column].dtype == "object":
            working[column] = working[column].fillna("unknown")
        else:
            working[column] = pd.to_numeric(working[column], errors="coerce").fillna(0)

    encoded = pd.get_dummies(working, drop_first=False, dtype=float)
    feature_names = model["feature_names"]
    encoded = encoded.reindex(columns=feature_names, fill_value=0.0)

    means = pd.Series(model["means"])
    stds = pd.Series(model["stds"]).replace(0, 1)
    return (encoded - means) / stds


def risk_label(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "Alerte"
    if probability >= threshold * 0.75:
        return "Surveillance"
    return "Normal"


def score_transactions(df: pd.DataFrame, model: dict[str, Any], threshold: float | None = None) -> pd.DataFrame:
    threshold = float(model["threshold"] if threshold is None else threshold)
    features = prepare_features(df, model).to_numpy(dtype=np.float64)
    probabilities = sigmoid(features @ model["weights"] + model["bias"])
    scored = df.copy()
    scored["fraud_probability"] = probabilities
    scored["fraud_alert"] = scored["fraud_probability"] >= threshold
    scored["risk_level"] = [risk_label(float(prob), threshold) for prob in scored["fraud_probability"]]
    return scored
