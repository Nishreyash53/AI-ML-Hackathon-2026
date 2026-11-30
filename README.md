# AI/ML Hackathon 2026

An AI/ML Hackathon project featuring three machine learning solutions: **GridVolt, PayShield, and ShopSphere**.

## Projects

### 1. GridVolt – Substation Load Forecasting

A regression-based solution designed to estimate substation peak load using environmental, operational, and time-based features.

- Model: Histogram Gradient Boosting Regressor
- Target: `peak_load_mw`
- MAE: 7.7726
- RMSE: 14.6864
- R²: 0.9487

### 2. PayShield – Transaction Risk Assessment

A classification-based solution that estimates transaction risk using transaction behaviour, device trust, location, and account-related features.

- Model: Gradient Boosting Classifier
- Classification threshold: 0.80
- Evaluation: Precision, Recall, F1-score, PR-AUC and ROC-AUC
- Purpose: Risk review support. Predictions are estimates and must not be treated as confirmed fraud.

### 3. ShopSphere – Customer Segmentation

An unsupervised learning solution that groups shoppers based on purchasing behaviour, spending patterns, engagement, and preferences.

- Model: K-Means Clustering
- Number of clusters: 5
- Silhouette Score: 0.5007
- Davies-Bouldin Index: 0.5321

## Project Architecture

The repository separates experimentation, serialized model artifacts, and production inference code into clear layers:

- **`models/`**: Stores the finalized, serialized `.pkl` model artifacts produced during training (`GridVolt_Load_Forecasting_Model.pkl`, `PayShield_Transaction_Risk_Model.pkl`, and `ShopSphere_Customer_Segmentation_Model.pkl`).
- **`src/`**: Contains modular inference code (`src/predict.py`) that resolves paths relative to the project root, validates input schemas and feature ranges, loads models from `models/`, and exports formatted predictions.
- **`ML_hackathon.ipynb`**: The main experimentation and training notebook containing exploratory data analysis, preprocessing pipelines, model training, hyperparameter tuning, evaluation metrics, and artifact export workflows.

## Repository Structure

```text
AI-ML-Hackathon-2026/
│
├── models/
│   ├── GridVolt_Load_Forecasting_Model.pkl
│   ├── PayShield_Transaction_Risk_Model.pkl
│   └── ShopSphere_Customer_Segmentation_Model.pkl
│
├── src/
│   └── predict.py
│
├── ML_hackathon.ipynb
│
├── gridvolt_substation_load.csv
├── payshield_transaction_risk.csv
├── shopsphere_shopper_profiles.csv
│
├── payshield_v2_predictions.csv
├── shopsphere_cluster_profiles.csv
├── shopsphere_clustered_customers.csv
│
├── ML_Hackathon_Problem_Statement.docx
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Jupyter Notebook
- Joblib

## Getting Started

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

**Compatibility note:** The saved scikit-learn models were created using scikit-learn 1.6.1. Use the pinned version in `requirements.txt` when loading these artifacts.

### 4. Open the notebook

Open `ML_hackathon.ipynb` in VS Code or Jupyter Notebook.

Run the notebook cells in order. Update file paths if you move the datasets.

## Running Prediction Scripts

Run the following commands from the repository root (or any directory, as `src/predict.py` resolves paths relative to the project root and loads models from `models/`):

### GridVolt

```bash
python src/predict.py --task gridvolt --input gridvolt_substation_load.csv --output outputs/gridvolt_predictions.csv
```

### PayShield

```bash
python src/predict.py --task payshield --input payshield_transaction_risk.csv --output outputs/payshield_predictions.csv
```

### ShopSphere

```bash
python src/predict.py --task shopsphere --input shopsphere_shopper_profiles.csv --output outputs/shopsphere_predictions.csv
```

The prediction script expects the original raw feature columns used during model training. Output directories are created automatically.

These commands are intended for testing the saved models. Using the original training datasets is a smoke test, not an independent evaluation on unseen data.

## Model Artifacts

The trained models are stored in the `models/` directory as `.pkl` files and loaded using Joblib.

Model files:

- `models/GridVolt_Load_Forecasting_Model.pkl`
- `models/PayShield_Transaction_Risk_Model.pkl`
- `models/ShopSphere_Customer_Segmentation_Model.pkl`

Use compatible Python and Scikit-learn versions when loading saved model artifacts.

## Notes and Limitations

- Metrics are based on the available hackathon datasets and validation approach.
- PayShield predictions are risk estimates, not proof of fraudulent activity.
- ShopSphere cluster labels are descriptive interpretations of discovered customer groups.
- Model performance may vary on new or unseen data.
- Prediction scripts should be tested with fresh input data before practical use.
- Check dataset licensing and sharing permissions before redistributing datasets.

## Author

**Nishreyash Tripathi**

B.Tech – Artificial Intelligence & Machine Learning

---

Developed as part of the ML Hackathon 2026.