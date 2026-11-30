
"""
AI/ML Hackathon 2026 - Prediction Script

Tasks:
1. GridVolt - Load Forecasting
2. PayShield - Transaction Risk Assessment
3. ShopSphere - Customer Segmentation

Run from project root (or any working directory):

python src/predict.py --task gridvolt --input datasets/gridvolt_substation_load.csv --output datasets/outputs/gridvolt_predictions.csv

python src/predict.py --task payshield --input datasets/payshield_transaction_risk.csv --output datasets/outputs/payshield_predictions.csv

python src/predict.py --task shopsphere --input datasets/shopsphere_shopper_profiles.csv --output datasets/outputs/shopsphere_predictions.csv
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DATASETS_DIR = PROJECT_ROOT / "datasets"
OUTPUTS_DIR = DATASETS_DIR / "outputs"

GRIDVOLT_MODEL = MODELS_DIR / "GridVolt_Load_Forecasting_Model.pkl"
PAYSHIELD_MODEL = MODELS_DIR / "PayShield_Transaction_Risk_Model.pkl"
SHOPSPHERE_MODEL = MODELS_DIR / "ShopSphere_Customer_Segmentation_Model.pkl"

GRIDVOLT_DATASET = DATASETS_DIR / "gridvolt_substation_load.csv"
PAYSHIELD_DATASET = DATASETS_DIR / "payshield_transaction_risk.csv"
SHOPSPHERE_DATASET = DATASETS_DIR / "shopsphere_shopper_profiles.csv"

TASK_DEFAULTS = {
    "gridvolt": {
        "input": GRIDVOLT_DATASET,
        "output": OUTPUTS_DIR / "gridvolt_predictions.csv"
    },
    "payshield": {
        "input": PAYSHIELD_DATASET,
        "output": OUTPUTS_DIR / "payshield_predictions.csv"
    },
    "shopsphere": {
        "input": SHOPSPHERE_DATASET,
        "output": OUTPUTS_DIR / "shopsphere_predictions.csv"
    }
}


# --------------------------------------------------
# 2. FEATURE COLUMNS
# --------------------------------------------------

GRIDVOLT_FEATURES = [
    "substation_zone",
    "ambient_temp_c",
    "relative_humidity_pct",
    "solar_irradiance_wm2",
    "industrial_activity_index",
    "voltage_kv",
    "power_factor",
    "hour_of_day",
    "is_weekend"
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
    "is_cross_border"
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
    "app_session_mins_wk"
]


# --------------------------------------------------
# 3. COMMON FUNCTIONS
# --------------------------------------------------

def check_columns(data, required, task):

    missing = []

    for column in required:
        if column not in data.columns:
            missing.append(column)

    if missing:
        raise ValueError(
            task + " missing columns: " + str(missing)
        )


def clean_numeric(data, columns):

    for column in columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    return data


def load_model_artifact(model_path, task_name):

    if not model_path.exists():
        raise FileNotFoundError(
            f"{task_name} model file not found: {model_path}. "
            f"Expected trained model artifact inside '{MODELS_DIR}'."
        )

    return joblib.load(model_path)


def save_output(result, output_path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        output_path,
        index=False
    )

    print("\nPredictions saved successfully!")
    print("File:", output_path)
    print("Total records:", len(result))


# --------------------------------------------------
# 4. GRIDVOLT PREDICTION
# --------------------------------------------------

def predict_gridvolt(input_path, output_path):

    print("\nLoading GridVolt dataset...")

    data = pd.read_csv(input_path)

    check_columns(
        data,
        GRIDVOLT_FEATURES,
        "GridVolt"
    )

    X = data[GRIDVOLT_FEATURES].copy()

    numeric_columns = [
        "ambient_temp_c",
        "relative_humidity_pct",
        "solar_irradiance_wm2",
        "industrial_activity_index",
        "voltage_kv",
        "power_factor",
        "hour_of_day",
        "is_weekend"
    ]

    X = clean_numeric(X, numeric_columns)

    print("Loading GridVolt model...")

    model = load_model_artifact(GRIDVOLT_MODEL, "GridVolt")

    predictions = model.predict(X)

    result = data.copy()

    result["predicted_peak_load_mw"] = predictions

    save_output(result, output_path)


# --------------------------------------------------
# 5. PAYSHIELD MODEL LOADER
# --------------------------------------------------

def load_payshield_model(package):

    # Directly saved model
    if hasattr(package, "predict_proba"):

        return (
            package,
            0.80,
            {
                "high_review": 0.05,
                "medium_review": 0.02
            }
        )

    if not isinstance(package, dict):

        raise TypeError(
            "Invalid PayShield model package."
        )

    model = None

    possible_keys = [
        "model",
        "pipeline",
        "final_model",
        "classifier",
        "estimator"
    ]

    # Search known model keys
    for key in possible_keys:

        candidate = package.get(key)

        if hasattr(candidate, "predict_proba"):

            model = candidate
            break

    # Search remaining package values
    if model is None:

        for value in package.values():

            if hasattr(value, "predict_proba"):

                model = value
                break

    if model is None:

        raise KeyError(
            "No predict_proba estimator found in PayShield package."
        )

    threshold = float(
        package.get(
            "classification_threshold",
            package.get("threshold", 0.80)
        )
    )

    risk_bands = package.get(
        "risk_bands",
        {
            "high_review": 0.05,
            "medium_review": 0.02
        }
    )

    return model, threshold, risk_bands


# --------------------------------------------------
# 6. PAYSHIELD PREDICTION
# --------------------------------------------------

def predict_payshield(input_path, output_path):

    print("\nLoading PayShield dataset...")

    data = pd.read_csv(input_path)

    check_columns(
        data,
        PAYSHIELD_FEATURES,
        "PayShield"
    )

    X = data[PAYSHIELD_FEATURES].copy()

    numeric_columns = [
        "txn_amount_usd",
        "txn_velocity_1h",
        "txn_velocity_24h",
        "geo_distance_km",
        "device_trust_score",
        "ip_proxy_risk_index",
        "account_age_days",
        "failed_auth_attempts"
    ]

    X = clean_numeric(X, numeric_columns)

    # Remove invalid negative values
    nonnegative_columns = [
        "txn_amount_usd",
        "txn_velocity_1h",
        "txn_velocity_24h",
        "geo_distance_km",
        "account_age_days",
        "failed_auth_attempts"
    ]

    for column in nonnegative_columns:

        X.loc[X[column] < 0, column] = np.nan

    # Validate score ranges
    X.loc[
        ~X["device_trust_score"].between(0, 100),
        "device_trust_score"
    ] = np.nan

    X.loc[
        ~X["ip_proxy_risk_index"].between(0, 1),
        "ip_proxy_risk_index"
    ] = np.nan

    # Convert cross-border values
    cross_border = (
        X["is_cross_border"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    X["is_cross_border"] = cross_border.replace({
        "yes": 1,
        "true": 1,
        "no": 0,
        "false": 0
    })

    print("Loading PayShield model...")

    package = load_model_artifact(PAYSHIELD_MODEL, "PayShield")

    model, threshold, risk_bands = load_payshield_model(
        package
    )

    if not hasattr(model, "predict_proba"):

        raise TypeError(
            "PayShield model must support predict_proba()."
        )

    probabilities = model.predict_proba(X)[:, 1]

    high_review = float(
        risk_bands.get("high_review", 0.05)
    )

    medium_review = float(
        risk_bands.get("medium_review", 0.02)
    )

    result = data.copy()

    result["fraud_probability"] = probabilities

    result["risk_prediction"] = (
        probabilities >= threshold
    ).astype(int)

    result["risk_status"] = np.where(
        probabilities >= threshold,
        "Flagged for review",
        "Below classification threshold"
    )

    result["risk_review_band"] = np.select(
        [
            probabilities >= high_review,
            probabilities >= medium_review
        ],
        [
            "High Review",
            "Medium Review"
        ],
        default="Low Review"
    )

    save_output(result, output_path)

    print("Classification threshold:", threshold)


# --------------------------------------------------
# 7. SHOPSPHERE PREDICTION
# --------------------------------------------------

def predict_shopsphere(input_path, output_path):

    print("\nLoading ShopSphere dataset...")

    data = pd.read_csv(input_path)

    check_columns(
        data,
        SHOPSPHERE_FEATURES,
        "ShopSphere"
    )

    X = data[SHOPSPHERE_FEATURES].copy()

    numeric_columns = [
        "annual_spend_usd",
        "purchase_frequency_yr",
        "avg_basket_size_usd",
        "days_since_last_order",
        "discount_affinity_pct",
        "return_rate_pct",
        "app_session_mins_wk"
    ]

    X = clean_numeric(X, numeric_columns)

    # Remove invalid negative values
    for column in numeric_columns:

        X.loc[X[column] < 0, column] = np.nan

    # Validate percentage columns
    for column in [
        "discount_affinity_pct",
        "return_rate_pct"
    ]:

        X.loc[
            ~X[column].between(0, 100),
            column
        ] = np.nan

    print("Loading ShopSphere model...")

    model = load_model_artifact(SHOPSPHERE_MODEL, "ShopSphere")

    clusters = model.predict(X)

    result = data.copy()

    result["customer_cluster"] = clusters

    cluster_names = {
        0: "Low Engagement Customers",
        1: "Regular Active Customers",
        2: "Dormant Customers",
        3: "Very High Spending Customers",
        4: "High Basket Value Customers"
    }

    result["customer_segment"] = (
        result["customer_cluster"].map(cluster_names)
    )

    save_output(result, output_path)


# --------------------------------------------------
# 8. MAIN FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="AI/ML Hackathon Prediction System"
    )

    parser.add_argument(
        "--task",
        required=True,
        choices=[
            "gridvolt",
            "payshield",
            "shopsphere"
        ]
    )

    parser.add_argument(
        "--input",
        default=None,
        help="Path to input CSV dataset (defaults to datasets/<task_dataset>.csv)"
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Path to output CSV file (defaults to datasets/outputs/<task>_predictions.csv)"
    )

    args = parser.parse_args()

    defaults = TASK_DEFAULTS[args.task]

    if args.input is None:
        input_path = defaults["input"]
    else:
        raw_input = Path(args.input)
        if raw_input.is_absolute():
            input_path = raw_input
        elif (PROJECT_ROOT / raw_input).exists():
            input_path = PROJECT_ROOT / raw_input
        elif (Path.cwd() / raw_input).exists():
            input_path = (Path.cwd() / raw_input).resolve()
        else:
            input_path = PROJECT_ROOT / raw_input

    if args.output is None:
        output_path = defaults["output"]
    else:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path

    if not input_path.exists():

        raise FileNotFoundError(
            f"Input dataset not found: {input_path}. "
            f"Expected a valid CSV dataset (default for '{args.task}': '{defaults['input']}')."
        )

    if args.task == "gridvolt":

        predict_gridvolt(
            input_path,
            output_path
        )

    elif args.task == "payshield":

        predict_payshield(
            input_path,
            output_path
        )

    elif args.task == "shopsphere":

        predict_shopsphere(
            input_path,
            output_path
        )


# --------------------------------------------------
# 9. PROGRAM START
# --------------------------------------------------

if __name__ == "__main__":

    main()
