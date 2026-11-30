# AI/ML Hackathon 2026

An AI/ML project repository featuring three machine learning solutions developed for the 2026 ML Hackathon: **GridVolt, PayShield, and ShopSphere**.

## Projects

### 1. GridVolt – Substation Load Forecasting
A regression-based machine learning solution designed to estimate substation peak load using environmental, operational, and time-based features.

- **Model:** Histogram Gradient Boosting Regressor
- **Target:** `peak_load_mw`
- **Evaluation:** MAE, RMSE, and R²
- **Best recorded validation R²:** 0.9487

### 2. PayShield – Transaction Risk Assessment
A classification-based solution that estimates transaction risk using transaction behaviour, device trust, location, and account-related features.

- **Model:** Gradient Boosting Classifier
- **Evaluation:** Precision, Recall, F1-score, PR-AUC, and ROC-AUC
- **Classification threshold:** 0.80
- **Purpose:** Risk review support; predictions should not be treated as confirmed fraud.

### 3. ShopSphere – Customer Segmentation
An unsupervised machine learning solution that groups shoppers based on purchasing behaviour, spending patterns, engagement, and preferences.

- **Model:** K-Means Clustering
- **Number of clusters:** 5
- **Evaluation:** Silhouette Score and Davies-Bouldin Index
- **Purpose:** Customer behaviour analysis and segmentation.

## Repository Structure

```text
AI-ML-Hackathon-2026/
│
├── 2ndMl.ipynb
├── ML_Hackathon_Problem_Statement.docx
│
├── datasets/
│   ├── gridvolt_substation_load.csv
│   ├── payshield_transaction_risk.csv
│   └── shopsphere_shopper_profiles.csv
│
├── models/
│   ├── GridVolt_Load_Forecasting_Model.pkl
│   ├── PayShield_Transaction_Risk_Model.pkl
│   └── ShopSphere_Customer_Segmentation_Model.pkl
│
└── outputs/
    ├── payshield_v2_predictions.csv
    ├── shopsphere_cluster_profiles.csv
    └── shopsphere_clustered_customers.csv
```

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- XGBoost (model experimentation)
- Jupyter Notebook
- Joblib

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-ML-Hackathon-2026.git
cd AI-ML-Hackathon-2026
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost joblib python-docx
```

### 3. Open the notebook

Open `2ndMl.ipynb` in Jupyter Notebook or VS Code and run the project sections in order.

Update dataset paths if required.

## Model Artifacts

The trained models are saved as `.pkl` files and can be loaded using Joblib.

```python
import joblib

gridvolt_model = joblib.load(
    "models/GridVolt_Load_Forecasting_Model.pkl"
)

payshield_package = joblib.load(
    "models/PayShield_Transaction_Risk_Model.pkl"
)

shopsphere_model = joblib.load(
    "models/ShopSphere_Customer_Segmentation_Model.pkl"
)
```

The PayShield artifact is a model package containing the trained model and its associated decision threshold and risk-band configuration.

## Notes and Limitations

- Model metrics are based on the available hackathon datasets and validation approach.
- PayShield risk predictions are model estimates, not proof of fraudulent activity.
- ShopSphere cluster labels are descriptive interpretations of the discovered groups.
- Model performance may vary on new or unseen data.
- Use compatible Python and Scikit-learn versions when loading saved model artifacts.
- Check dataset licensing and sharing permissions before publishing datasets.

## Author

**Nishreyash Tripathi**  
B.Tech – Artificial Intelligence & Machine Learning

---

*Developed as part of the ML Hackathon 2026.*