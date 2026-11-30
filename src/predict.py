"""
Prediction utilities for the AI/ML Hackathon 2026 projects.

Run from the repository root:
    python src/predict.py --task gridvolt --input path/to/input.csv --output outputs/gridvolt_predictions.csv
    python src/predict.py --task payshield --input path/to/input.csv --output outputs/payshield_predictions.csv
    python src/predict.py --task shopsphere --input path/to/input.csv --output outputs/shopsphere_predictions.csv

Input CSVs should contain the original raw feature columns used during training.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT

GRIDVOLT_MODEL = MODEL_DIR / "GridVolt_Load_Forecasting_Model.pkl"
PAYSHIELD_PACKAGE = MODEL_DIR / "PayShield_Transaction_Risk_Model.pkl"
SHOPSPHERE_MODEL = MODEL_DIR / "ShopSphere_Customer_Segmentation_Model.pkl"

GRIDVOLT_FEATURES = [
    "substation_zone",
    "ambient_temp_c",
    "relative_humidity_pct",
    "solar_irradiance_wm2",
    "industrial_activity_index",
    "voltage_kv",
    "power_factor",
    "hour_of_day",
    "is_weekend",
]

PAYSHIELD_FEATURES = [
    "merchant_category",
    "txn_amount_usd",
    "txn_velocity_1h",
    "txn_velocity_24h",
    "geo_distance_km",
    "device_trust_score",
    "ip_proxy_risk_index",
    "account_age_days",
    "failed_auth_attempts",
    "is_cross_border",
]

SHOPSPHERE_FEATURES = [
    "preferred_channel",
    "loyalty_tier",
    "annual_spend_usd",
    "purchase_frequency_yr",
    "avg_basket_size_usd",
    "days_since_last_order",
    "discount_affinity_pct",
    "return_rate_pct",
    "app_session_mins_wk",
]


def require_columns(frame: pd.DataFrame, required: list[str], task: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{task}: input CSV is missing required columns: {missing}"
        )


def clean_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def load_payshield_model(package):
    """Accept the saved model package, or a directly saved estimator/pipeline."""
    if hasattr(package, "predict_proba") or hasattr(package, "predict"):
        return package, 0.80, {"high_review": 0.05, "medium_review": 0.02}

    if not isinstance(package, dict):
        raise TypeError("PayShield model package is not a dictionary or estimator.")

    model = None
    for key in ("model", "pipeline", "final_model", "classifier", "estimator"):
        candidate = package.get(key)
        if hasattr(candidate, "predict_proba") or hasattr(candidate, "predict"):
            model = candidate
            break

    if model is None:
        raise KeyError(
            "Could not find the trained estimator in PayShield package. "
            "Expected a key such as 'model' or 'pipeline'."
        )

    threshold = float(package.get("classification_threshold", 0.80))
    risk_bands = package.get(
        "risk_bands",
        {"high_review": 0.05, "medium_review": 0.02},
    )
    return model, threshold, risk_bands


def predict_gridvolt(input_path: Path, output_path: Path) -> None:
    data = pd.read_csv(input_path)
    require_columns(data, GRIDVOLT_FEATURES, "GridVolt")

    X = data[GRIDVOLT_FEATURES].copy()
    X = clean_numeric(
        X,
        [
            "ambient_temp_c",
            "relative_humidity_pct",
            "solar_irradiance_wm2",
            "industrial_activity_index",
            "voltage_kv",
            "power_factor",
            "hour_of_day",
            "is_weekend",
        ],
    )

    model = joblib.load(GRIDVOLT_MODEL)
    predictions = model.predict(X)

    result = data.copy()
    result["predicted_peak_load_mw"] = predictions
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"GridVolt predictions saved: {output_path}")


def predict_payshield(input_path: Path, output_path: Path) -> None:
    data = pd.read_csv(input_path)
    require_columns(data, PAYSHIELD_FEATURES, "PayShield")

    X = data[PAYSHIELD_FEATURES].copy()
    numeric_columns = [
        "txn_amount_usd",
        "txn_velocity_1h",
        "txn_velocity_24h",
        "geo_distance_km",
        "device_trust_score",
        "ip_proxy_risk_index",
        "account_age_days",
        "failed_auth_attempts",
    ]
    X = clean_numeric(X, numeric_columns)

    nonnegative_columns = [
        "txn_amount_usd",
        "txn_velocity_1h",
        "txn_velocity_24h",
        "geo_distance_km",
        "account_age_days",
        "failed_auth_attempts",
    ]
    for column in nonnegative_columns:
        X.loc[X[column] < 0, column] = np.nan

    X.loc[~X["device_trust_score"].between(0, 100), "device_trust_score"] = np.nan
    X.loc[~X["ip_proxy_risk_index"].between(0, 1), "ip_proxy_risk_index"] = np.nan

    cross_border = (
        X["is_cross_border"].astype("string").str.strip().str.lower()
    )
    X["is_cross_border"] = cross_border.replace(
        {
            "yes": 1,
            "true": 1,
            "no": 0,
            "false": 0,
        }
    )

    package = joblib.load(PAYSHIELD_PACKAGE)
    model, threshold, risk_bands = load_payshield_model(package)

    if not hasattr(model, "predict_proba"):
        raise TypeError("PayShield estimator must support predict_proba().")

    probabilities = model.predict_proba(X)[:, 1]
    high_review = float(risk_bands.get("high_review", 0.05))
    medium_review = float(risk_bands.get("medium_review", 0.02))

    result = data.copy()
    result["fraud_probability"] = probabilities
    result["risk_prediction"] = (probabilities >= threshold).astype(int)
    result["risk_status"] = np.where(
        probabilities >= threshold,
        "Flagged by classification threshold",
        "Below classification threshold",
    )
    result["risk_review_band"] = np.select(
        [probabilities >= high_review, probabilities >= medium_review],
        ["High Review", "Medium Review"],
        default="Low Review",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"PayShield predictions saved: {output_path}")
    print(f"Classification threshold: {threshold:.2f}")


def predict_shopsphere(input_path: Path, output_path: Path) -> None:
    data = pd.read_csv(input_path)
    require_columns(data, SHOPSPHERE_FEATURES, "ShopSphere")

    X = data[SHOPSPHERE_FEATURES].copy()
    numeric_columns = [
        "annual_spend_usd",
        "purchase_frequency_yr",
        "avg_basket_size_usd",
        "days_since_last_order",
        "discount_affinity_pct",
        "return_rate_pct",
        "app_session_mins_wk",
    ]
    X = clean_numeric(X, numeric_columns)

    for column in numeric_columns:
        X.loc[X[column] < 0, column] = np.nan

    for column in ("discount_affinity_pct", "return_rate_pct"):
        X.loc[~X[column].between(0, 100), column] = np.nan

    model = joblib.load(SHOPSPHERE_MODEL)
    clusters = model.predict(X)

    result = data.copy()
    result["customer_cluster"] = clusters

    cluster_names = {
        0: "Low Engagement Customers",
        1: "Regular Active Customers",
        2: "Dormant Customers",
        3: "Very High Spending Customers",
        4: "High Basket Value Customers",
    }
    result["customer_segment"] = result["customer_cluster"].map(cluster_names)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"ShopSphere predictions saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hackathon ML predictions.")
    parser.add_argument(
        "--task",
        required=True,
        choices=("gridvolt", "payshield", "shopsphere"),
    )
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = ROOT / input_path

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path

    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    if args.task == "gridvolt":
        predict_gridvolt(input_path, output_path)
    elif args.task == "payshield":
        predict_payshield(input_path, output_path)
    else:
        predict_shopsphere(input_path, output_path)


if __name__ == "__main__":
    main()
