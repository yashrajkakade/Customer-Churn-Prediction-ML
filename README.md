<div align="center">

# 📊 Customer Churn Prediction — Machine Learning Project

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-green)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](notebooks/churn_prediction.ipynb)

*Predict which telecom customers are likely to churn using ensemble machine learning models.*

</div>

---

## 📌 Project Overview

Customer churn — when customers stop using a company's service — is one of the most costly problems in the telecommunications industry. Acquiring a new customer costs **5–7× more** than retaining an existing one. This project builds a machine learning pipeline to **predict customer churn** from demographic and service-usage data, enabling proactive retention strategies.

The pipeline covers the full ML lifecycle: data cleaning, exploratory data analysis (EDA), feature engineering, handling class imbalance, model training, evaluation, and a ready-to-use prediction system.

---

## 🎯 Problem Statement

Given a Telco customer's demographic profile and subscription details, **predict whether the customer will churn** (leave the service) within the next month.

- **Type:** Binary Classification
- **Target Variable:** `Churn` (Yes / No)
- **Business Goal:** Identify at-risk customers early to enable targeted intervention

---

## 🗄️ Dataset Description

| Property | Value |
|---|---|
| **Source** | IBM Telco Customer Churn Dataset |
| **Records** | 7,043 customers |
| **Features** | 21 (20 input features + 1 target) |
| **Target** | `Churn` — binary (Yes/No) |
| **Class Distribution** | 73.5% No Churn (5,174) / 26.5% Churn (1,869) |

The dataset includes information about:
- **Customer demographics** — gender, age, partner/dependents
- **Services subscribed** — phone, internet, streaming, security add-ons
- **Account information** — contract type, payment method, tenure, charges

---

## 🔑 Features Used

| Feature | Type | Description |
|---|---|---|
| `gender` | Categorical | Customer gender (Male/Female) |
| `SeniorCitizen` | Numerical | Whether customer is a senior citizen (0/1) |
| `Partner` | Categorical | Whether customer has a partner (Yes/No) |
| `Dependents` | Categorical | Whether customer has dependents (Yes/No) |
| `tenure` | Numerical | Number of months with the company |
| `PhoneService` | Categorical | Whether customer has phone service |
| `MultipleLines` | Categorical | Whether customer has multiple lines |
| `InternetService` | Categorical | DSL / Fiber optic / No |
| `OnlineSecurity` | Categorical | Online security add-on (Yes/No/No internet) |
| `OnlineBackup` | Categorical | Online backup add-on |
| `DeviceProtection` | Categorical | Device protection add-on |
| `TechSupport` | Categorical | Tech support add-on |
| `StreamingTV` | Categorical | Streaming TV subscription |
| `StreamingMovies` | Categorical | Streaming movies subscription |
| `Contract` | Categorical | Month-to-month / One year / Two year |
| `PaperlessBilling` | Categorical | Whether customer uses paperless billing |
| `PaymentMethod` | Categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| `MonthlyCharges` | Numerical | Monthly charges in USD |
| `TotalCharges` | Numerical | Total charges to date in USD |

---

## 🔄 Project Workflow

```
Raw Data (CSV)
     │
     ▼
┌──────────────────┐
│  Data Loading    │  Load CSV → pandas DataFrame
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  Data Cleaning   │  Drop customerID, fix TotalCharges whitespace,
│                  │  convert types, check nulls
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  EDA             │  Distribution plots, churn analysis,
│                  │  correlation heatmap, categorical breakdowns
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  Preprocessing   │  LabelEncoder for all categorical features,
│                  │  save encoders.pkl for inference
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  Class Balance   │  SMOTE (Synthetic Minority Oversampling)
│                  │  Minority class 1,496 → 4,138 samples
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  Model Training  │  Compare: Decision Tree, Random Forest, XGBoost
│                  │  5-fold cross-validation on SMOTE-balanced data
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  Evaluation      │  Accuracy, Confusion Matrix, Classification Report
│                  │  on held-out test set (20%)
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  Model Saving    │  Save RandomForestClassifier + feature names
│                  │  → customer_churn_model.pkl
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  Prediction      │  Load model + encoders, transform new input,
│   Pipeline       │  predict churn + probability
└──────────────────┘
```

---

## 🤖 Machine Learning Models Used

| Model | Description |
|---|---|
| **Decision Tree** | Baseline tree model — fast, interpretable, prone to overfitting |
| **Random Forest** ✅ | Ensemble of 100 decision trees — best performance on this dataset |
| **XGBoost** | Gradient-boosted trees — competitive performance, slightly slower |

### Why Random Forest?

Random Forest achieved the **highest cross-validation accuracy (84%)** among all three models with default hyperparameters, while XGBoost came close at 83%. The ensemble approach of Random Forest reduces variance and handles the mixed feature types (numerical + label-encoded categoricals) well without additional feature scaling.

---

## 📈 Evaluation Metrics

| Metric | Value |
|---|---|
| **Test Accuracy** | **77.7%** |
| **Precision (No Churn)** | 85% |
| **Recall (No Churn)** | 85% |
| **F1-Score (No Churn)** | 85% |
| **Precision (Churn)** | 58% |
| **Recall (Churn)** | 58% |
| **F1-Score (Churn)** | 58% |
| **Macro Avg F1** | 71% |

> **Note:** The model was trained on SMOTE-balanced data (equal class distribution) but evaluated on the original imbalanced test set, which reflects real-world deployment conditions.

### Cross-Validation Results (5-fold on SMOTE data)

| Model | CV Accuracy |
|---|---|
| Decision Tree | 78% |
| **Random Forest** | **84%** ✅ |
| XGBoost | 83% |

---

## 🛠️ Technologies Used

| Technology | Version | Purpose |
|---|---|---|
| **Python** | 3.10+ | Core programming language |
| **pandas** | 2.2+ | Data manipulation and analysis |
| **NumPy** | 1.26+ | Numerical computing |
| **Matplotlib** | 3.9+ | Data visualization |
| **Seaborn** | 0.13+ | Statistical data visualization |
| **scikit-learn** | 1.5+ | ML models, preprocessing, metrics |
| **imbalanced-learn** | 0.12+ | SMOTE oversampling |
| **XGBoost** | 2.1+ | Gradient boosting classifier |
| **Jupyter Notebook** | 1.1+ | Interactive development environment |
| **pickle** | stdlib | Model serialization |

---

## 📁 Project Structure

```
Customer-Churn-Prediction-ML/
│
├── 📓 notebooks/
│   └── churn_prediction.ipynb      # Full ML pipeline notebook (cleaned)
│
├── 📊 data/
│   └── customer_churn_data.csv     # IBM Telco Customer Churn dataset
│
├── 🤖 models/
│   ├── customer_churn_model.pkl    # Trained RandomForestClassifier + feature names
│   └── encoders.pkl                # Fitted LabelEncoders for categorical features
│
├── 🖼️ images/
│   ├── class_distribution.png      # Target class distribution bar chart
│   ├── confusion_matrix.png        # Confusion matrix heatmap
│   ├── correlation_heatmap.png     # Feature correlation heatmap
│   ├── feature_importance.png      # Random Forest feature importances
│   ├── tenure_distribution.png     # Tenure histogram
│   ├── monthly_charges_dist.png    # MonthlyCharges histogram
│   └── total_charges_dist.png      # TotalCharges histogram
│
├── 📄 README.md                    # This file
├── 📋 requirements.txt             # Python dependencies
├── 🔒 .gitignore                   # Git ignore patterns
└── ⚖️  LICENSE                     # MIT License
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- `pip` or `conda` package manager

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yashr/Customer-Churn-Prediction-ML.git
cd Customer-Churn-Prediction-ML

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch Jupyter Notebook
jupyter notebook notebooks/churn_prediction.ipynb
```

### Making Predictions

The prediction system accepts customer data and returns churn prediction + probability:

```python
import pickle
import pandas as pd

# Load model and encoders
with open("models/customer_churn_model.pkl", "rb") as f:
    model_data = pickle.load(f)
    loaded_model = model_data["model"]
    feature_names = model_data["features_names"]

with open("models/encoders.pkl", "rb") as f:
    encoders = pickle.load(f)

# Prepare input data
input_data = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85
}

# Transform and predict
input_df = pd.DataFrame([input_data])
for column, encoder in encoders.items():
    input_df[column] = encoder.transform(input_df[column])

prediction = loaded_model.predict(input_df)
pred_prob = loaded_model.predict_proba(input_df)

print(f"Prediction: {'Churn' if prediction[0] == 1 else 'No Churn'}")
print(f"Churn Probability: {pred_prob[0][1]:.2%}")
```

---

## 💼 Business Impact

| Benefit | Description |
|---|---|
| **Cost Reduction** | Retaining 1 customer costs 5–7× less than acquiring a new one |
| **Proactive Retention** | Identify at-risk customers weeks before they leave |
| **Targeted Campaigns** | Focus marketing budget on customers with highest churn probability |
| **Revenue Protection** | Monthly churn reduction of even 1% can save thousands in MRR |
| **Customer Segmentation** | Understand which customer segments are most loyal vs. at-risk |

**Key Business Insights from EDA:**
- Customers on **Month-to-month contracts** churn far more than yearly contract holders
- **Fiber optic** internet users have significantly higher churn rates than DSL users
- **Long-tenure customers** (55+ months) are far less likely to churn
- **Higher monthly charges** correlate with increased churn probability
- Customers with **no online security or tech support** are more likely to churn

---

## 🔮 Future Improvements

- [ ] **Hyperparameter Tuning** — Grid search / Bayesian optimization for Random Forest
- [ ] **Feature Engineering** — Create interaction features (e.g., charges per tenure month)
- [ ] **Advanced Models** — Try LightGBM, CatBoost, or a stacking ensemble
- [ ] **Threshold Optimization** — Tune classification threshold for business-optimal precision/recall tradeoff
- [ ] **SHAP Explainability** — Add SHAP values for individual prediction explanations
- [ ] **Flask/FastAPI API** — Deploy model as a REST API for real-time predictions
- [ ] **Streamlit Dashboard** — Build an interactive churn prediction web app
- [ ] **Monitoring** — Add data drift detection for production deployment

---

## 📚 References

- [IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [SMOTE — Synthetic Minority Over-sampling Technique](https://arxiv.org/abs/1106.1813)
- [scikit-learn RandomForestClassifier Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [XGBoost Documentation](https://xgboost.readthedocs.io/en/stable/)

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

⭐ **If you found this project useful, please give it a star!** ⭐

*Made with ❤️ for the ML community*

</div>
