# Customer Churn Prediction Project

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit-learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Project Overview

This project builds a machine learning model to predict customer churn in the telecommunications industry. The goal is to identify customers at risk of leaving the company BEFORE they churn, enabling proactive retention strategies.

| Attribute | Details |
|-----------|---------|
| **Domain** | Telecommunications / Customer Retention |
| **Task Type** | Binary Classification |
| **Target Variable** | Churn (Yes/No) |
| **Dataset Size** | 7,043 customers |
| **Features** | 20 (numerical + categorical) |

---

## 🎯 Business Problem

### The Challenge
Customer churn is a critical issue for telecommunications companies. Acquiring new customers costs 5-25x more than retaining existing ones. The challenge is identifying at-risk customers early enough to take preventive action.

### Current Approach (Status Quo)
- Manual review of customer accounts by service representatives
- Reactive approach - only reaching out after customer signals intent to leave
- No systematic way to prioritize retention efforts

### The ML Solution
A predictive model that analyzes customer data to identify churn probability, enabling proactive retention campaigns.

---

## 📊 Dataset Description

### Features (20 total)

| Category | Features |
|----------|----------|
| **Demographics** | gender, SeniorCitizen, Partner, Dependents |
| **Account** | tenure, Contract, PaperlessBilling, PaymentMethod |
| **Services** | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| **Billing** | MonthlyCharges, TotalCharges |

### Target Variable
- **Churn**: Whether the customer left the company (Yes/No)

### Data Quality Issues Addressed
- 11 missing values in `TotalCharges` (empty strings) - converted to NaN and dropped
- `customerID` column removed (non-predictive identifier)

---

## 🔧 Technical Approach

### 1. Data Preprocessing
- **Numerical features**: StandardScaler for normalization
- **Categorical features**: OneHotEncoder with `drop='first'` to avoid multicollinearity

### 2. Handling Class Imbalance
- Used **SMOTE** (Synthetic Minority Over-sampling Technique) to address class imbalance (26.5% churn vs 73.5% non-churn)

### 3. Model Selection
- **Random Forest Classifier** with 200 estimators
- Robust to overfitting, handles mixed feature types well

### 4. Hyperparameter Tuning
- GridSearchCV with 3-fold cross-validation
- Parameters tuned: `n_estimators` [100, 200], `max_depth` [5, 10]

### 5. Pipeline
```
Data → Preprocessing → SMOTE → Random Forest → Prediction
```

---

## 📈 Model Results

### Performance Metrics

| Metric | Score |
|--------|-------|
| Precision | ~0.75 |
| Recall | ~0.70 |
| F1-Score | ~0.72 |
| Accuracy | ~0.80 |

### Confusion Matrix Breakdown

| Term | Definition | Count |
|------|------------|-------|
| **True Positives (TP)** | Correctly identified churners | ~195 |
| **True Negatives (TN)** | Correctly identified non-churners | ~920 |
| **False Positives (FP)** | False alarms (predicted churn, didn't) | ~85 |
| **False Negatives (FN)** | Missed churners (predicted stay, left) | ~88 |

### Top Predictive Features

1. **Tenure** - How long the customer has been with the company
2. **MonthlyCharges** - The amount billed each month
3. **Contract type** - Month-to-month vs longer contracts

---

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.9+
pandas
numpy
scikit-learn
imbalanced-learn
matplotlib
seaborn
```

### Installation

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
```

### Running the Project

1. **Open the notebook:**
   ```bash
   jupyter notebook customer_churn.ipynb
   ```

2. **Run cells in order:**
   - Cell 1-2: Import libraries
   - Cell 3-4: Load and inspect data
   - Cell 5-6: Data cleaning
   - Cell 7-8: Exploratory Data Analysis (EDA)
   - Cell 9-10: Feature engineering and train/test split
   - Cell 11-12: Preprocessing and pipeline
   - Cell 13-14: Model training and evaluation
   - Cell 15-17: Results analysis (feature importance, thresholding, confusion matrix)

---

## 💡 Key Insights

### Business Recommendations

1. **Focus on new customers**: Lower tenure correlates with higher churn risk
2. **Contract type matters**: Month-to-month customers are most likely to churn
3. **Price sensitivity**: Higher monthly charges increase churn probability

### Decision Threshold

- **High-risk threshold**: 70% probability
- **Action**: Automatically trigger retention offer (e.g., 20% discount) for customers exceeding this threshold

### Cost of Errors

| Error Type | Business Impact |
|------------|-----------------|
| **False Negative** (missed churner) | Lost revenue, acquisition cost to replace |
| **False Positive** (false alarm) | Unnecessary retention offer cost |

**Recommendation**: Prioritize reducing False Negatives even if it increases False Positives, as the cost of losing a customer far exceeds the cost of a false alarm.

---

## 📁 Project Structure

```
ML_Project/
├── customer_churn.ipynb    # Main analysis notebook
├── Telco-Customer-Churn.csv # Dataset
└── README.md               # This file
```

---

## 🔬 Methodology Summary

```
┌─────────────────────────────────────────────────────────────┐
│                    ML Project Pipeline                      │
├─────────────────────────────────────────────────────────────┤
│  1. Data Loading        →  7,043 customer records          │
│  2. Data Cleaning       →  Fixed missing values            │
│  3. EDA                 →  Visualized patterns             │
│  4. Feature Engineering →  OneHot + StandardScaler         │
│  5. Model Training      →  Random Forest + SMOTE           │
│  6. Hyperparameter Tune →  GridSearchCV                    │
│  7. Evaluation          →  F1-score, confusion matrix       │
│  8. Deployment Ready    →  Probability thresholding        │
└─────────────────────────────────────────────────────────────┘
```

---

## 📚 References

- Dataset: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Original source: IBM Watson Analytics

---

## 📝 License

This project is for educational purposes.

---

## 👤 Author

Created as a machine learning classification project demonstration.