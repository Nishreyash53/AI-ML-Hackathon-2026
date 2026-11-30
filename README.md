# AI/ML Hackathon 2026

## 1. Project Overview

**AI/ML Hackathon 2026** is an end-to-end machine learning repository containing three distinct applied ML solutions—**GridVolt**, **PayShield**, and **ShopSphere**—covering regression, imbalanced classification for risk review, and unsupervised customer segmentation.

The repository is structured for reproducible experimentation and inference, separating trained model artifacts (`models/`), raw datasets and generated outputs (`datasets/` and `datasets/outputs/`), documentation (`problem_statement/`), and reusable CLI prediction code (`src/predict.py`).

## 2. Three ML Projects

### GridVolt – Substation Load Forecasting
A regression-based solution designed to estimate substation peak load (`peak_load_mw`) using environmental, operational, and time-based features.
- **Model**: Histogram Gradient Boosting Regressor
- **Target**: `peak_load_mw`

### PayShield – Transaction Risk Assessment
A classification-based solution that estimates transaction risk using transaction behaviour, device trust, location, and account-related features.
- **Model**: Gradient Boosting Classifier
- **Classification threshold**: `0.80` (with `High Review` >= `0.05` and `Medium Review` >= `0.02` review bands)
- **Purpose**: Risk review support. Predictions are risk estimates and must not be treated as confirmed fraud.

### ShopSphere – Customer Segmentation
An unsupervised learning solution that groups shoppers based on purchasing behaviour, spending patterns, engagement, and preferences.
- **Model**: K-Means Clustering
- **Number of clusters**: `5` (`Low Engagement Customers`, `Regular Active Customers`, `Dormant Customers`, `Very High Spending Customers`, and `High Basket Value Customers`)

## 3. Project Architecture

```text
AI-ML-Hackathon-2026/
│
├── models/
│   ├── GridVolt_Load_Forecasting_Model.pkl
│   ├── PayShield_Transaction_Risk_Model.pkl
│   └── ShopSphere_Customer_Segmentation_Model.pkl
│
├── datasets/
│   ├── gridvolt_substation_load.csv
│   ├── payshield_transaction_risk.csv
│   ├── shopsphere_shopper_profiles.csv
│   │
│   └── outputs/
│       ├── payshield_v2_predictions.csv
│       ├── shopsphere_cluster_profiles.csv
│       └── shopsphere_clustered_customers.csv
│
├── problem_statement/
│   └── ML_Hackathon_Problem_Statement.docx
│
├── src/
│   └── predict.py
│
├── ML_hackathon.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```

- **`models/`**: Contains all three trained ML model artifacts serialized as `.pkl` files with Joblib.
- **`datasets/`**: Contains the original hackathon input datasets.
- **`datasets/outputs/`**: Contains generated prediction and analysis CSV files.
- **`problem_statement/`**: Contains the official hackathon problem statement document.
- **`src/`**: Contains reusable, working-directory-independent prediction scripts (`src/predict.py`).
- **`ML_hackathon.ipynb`**: Main notebook containing data exploration, preprocessing, model training, and evaluation.
- **`requirements.txt`**: Python dependencies required to run the notebook and inference scripts.

## 4. Dataset Description

All three datasets reside in `datasets/` and contain `52,200` records each:

| Dataset | File | Shape | Key Features / Target |
| :--- | :--- | :--- | :--- |
| **GridVolt** | `datasets/gridvolt_substation_load.csv` | `(52200, 11)` | `record_id`, `substation_zone`, `ambient_temp_c`, `relative_humidity_pct`, `solar_irradiance_wm2`, `industrial_activity_index`, `voltage_kv`, `power_factor`, `hour_of_day`, `is_weekend`, and target `peak_load_mw` |
| **PayShield** | `datasets/payshield_transaction_risk.csv` | `(52200, 12)` | `txn_id`, `merchant_category`, `txn_amount_usd`, `txn_velocity_1h`, `txn_velocity_24h`, `geo_distance_km`, `device_trust_score`, `ip_proxy_risk_index`, `account_age_days`, `failed_auth_attempts`, `is_cross_border`, and target `risk_flag` |
| **ShopSphere** | `datasets/shopsphere_shopper_profiles.csv` | `(52200, 10)` | `shopper_id`, `preferred_channel`, `loyalty_tier`, `annual_spend_usd`, `purchase_frequency_yr`, `avg_basket_size_usd`, `days_since_last_order`, `discount_affinity_pct`, `return_rate_pct`, `app_session_mins_wk` |

## 5. Models and Evaluation Metrics

### GridVolt – Substation Load Forecasting
- **Model**: Histogram Gradient Boosting Regressor (`models/GridVolt_Load_Forecasting_Model.pkl`)
- **MAE**: `7.7726`
- **RMSE**: `14.6864`
- **R²**: `0.9487`

### PayShield – Transaction Risk Assessment
- **Model**: Gradient Boosting Classifier (`models/PayShield_Transaction_Risk_Model.pkl`)
- **Classification threshold**: `0.80`
- **Evaluation metrics used**: Precision, Recall, F1-score, PR-AUC, and ROC-AUC

### ShopSphere – Customer Segmentation
- **Model**: K-Means Clustering (`models/ShopSphere_Customer_Segmentation_Model.pkl`)
- **Clusters**: `5`
- **Silhouette Score**: `0.5007`
- **Davies-Bouldin Index**: `0.5321`

## 6. Tech Stack

- **Language**: Python
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn (`1.6.1`)
- **Model Serialization**: Joblib
- **Visualization**: Matplotlib, Seaborn
- **Environment**: Jupyter Notebook

## 7. Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Nishreyash53/AI-ML-Hackathon-2026.git
cd AI-ML-Hackathon-2026
```

### 2. Create a virtual environment

Use Python 3.12 for the saved model artifacts.

```bash
py -3.12 -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Compatibility note:** The saved scikit-learn models were created using `scikit-learn==1.6.1`. Use the pinned version in `requirements.txt` when loading these artifacts.

### 4. Open the notebook

Open `ML_hackathon.ipynb` in VS Code or Jupyter Notebook and run the cells in order. The notebook reads datasets from `datasets/`, saves trained artifacts to `models/`, and writes analysis outputs to `datasets/outputs/`.

## 8. How to Run Predictions

Run any of the commands below from the repository root (or from any working directory, as `src/predict.py` resolves paths relative to the project root):

### GridVolt

```powershell
python src/predict.py --task gridvolt --input datasets/gridvolt_substation_load.csv --output datasets/outputs/gridvolt_predictions.csv
```

### PayShield

```powershell
python src/predict.py --task payshield --input datasets/payshield_transaction_risk.csv --output datasets/outputs/payshield_predictions.csv
```

### ShopSphere

```powershell
python src/predict.py --task shopsphere --input datasets/shopsphere_shopper_profiles.csv --output datasets/outputs/shopsphere_predictions.csv
```

`src/predict.py` expects the original raw feature columns used during model training and automatically creates parent directories for `--output`. Using the original training datasets above serves as a smoke test for the saved model pipeline rather than an independent evaluation on unseen data.

## 9. Project Limitations

- Reported metrics reflect the provided hackathon datasets and validation split used during development.
- PayShield predictions are risk estimates for manual review support, not proof of fraudulent activity.
- ShopSphere cluster labels are descriptive interpretations of discovered customer groups.
- Model performance may vary on new, shifted, or unseen production data; test prediction scripts on fresh input data before practical deployment.
- Verify dataset licensing and sharing permissions before redistributing raw datasets.

## 10. Author Information

**Nishreyash Tripathi**  
B.Tech – Artificial Intelligence & Machine Learning

---

Developed as part of the AI/ML Hackathon 2026.
