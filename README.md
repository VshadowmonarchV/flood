# Flood Prediction System using Comparative Machine Learning Models

A Machine Learning based flood prediction system that compares multiple classification algorithms including:

- Support Vector Machine (SVM)
- XGBoost
- Random Forest
- Logistic Regression

The project analyzes flood-related environmental features and predicts whether a flood is likely to occur.

---

# Project Objective

The goal of this project is to:

- Build multiple ML classification models
- Compare their performance
- Analyze prediction accuracy
- Visualize confusion matrices and feature importance
- Understand how different algorithms behave on the same dataset

---

# Features Used

The models are trained using the following environmental parameters:

- Rainfall
- Temperature
- Humidity
- Water Level
- Elevation

Target Variable:

- `flood_occurred`
    - `1` → Flood likely
    - `0` → Flood not likely

---

# Machine Learning Models Implemented

| Model | Purpose |
|---|---|
| SVM | Classification using separating hyperplanes |
| XGBoost | Boosted ensemble classification |
| Random Forest | Tree-based ensemble classification |
| Logistic Regression | Probabilistic linear classification |

---

# Model Performance Comparison

| Model | Accuracy |
|---|---|
| SVM | 52.60% |
| XGBoost | 53.70% |
| Random Forest | 51.55% |
| Logistic Regression | 51.75% |

---

# Observations

- All models achieved accuracies in the range of 51–53%.
- This indicates weak correlation between input features and the target variable.
- The dataset may contain synthetic or weak predictive patterns.
- XGBoost performed slightly better than other models.

---

# Project Structure

```bash
FLOOD-PRED/
│
├── data/
│   └── flood.csv
│
├── models/
│   ├── svm_model.joblib
│   ├── svm_scaler.joblib
│   ├── xgboost_model.joblib
│   ├── xgboost_scaler.joblib
│   ├── random_forest_model.joblib
│   ├── random_forest_scaler.joblib
│   ├── logistic_regression_model.joblib
│   └── logistic_regression_scaler.joblib
│
├── outputs/
│   ├── svm/
│   ├── xgboost/
│   ├── random_forest/
│   └── logistic_regression/
│
├── scripts/
│   ├── svm/
│   ├── xgboost/
│   ├── random_forest/
│   └── logistic_regression/
│
├── notebooks/
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

# Visual Outputs

Each model generates:

- Confusion Matrix
- Feature Importance Graph
- Classification Report
- Accuracy Metrics

Saved inside:

```bash
outputs/
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/FLOOD-PRED.git
```

Move into the project folder:

```bash
cd FLOOD-PRED
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Models

## SVM

Training:

```bash
py scripts/svm/svm_training.py
```

Prediction:

```bash
py scripts/svm/svm_prediction.py
```

---

## XGBoost

Training:

```bash
py scripts/xgboost/xgboost_training.py
```

Prediction:

```bash
py scripts/xgboost/xgboost_prediction.py
```

---

## Random Forest

Training:

```bash
py scripts/random_forest/rf_training.py
```

Prediction:

```bash
py scripts/random_forest/rf_prediction.py
```

---

## Logistic Regression

Training:

```bash
py scripts/logistic_regression/lr_training.py
```

Prediction:

```bash
py scripts/logistic_regression/lr_prediction.py
```

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib

---

# Future Improvements

- Use real-world flood datasets
- Improve feature engineering
- Hyperparameter tuning
- Add deep learning models
- Build Flask/FastAPI deployment
- Create web dashboard for predictions

---

# Author

Varshith N

GitHub:
https://github.com/v4rshh

---

# License

This project is licensed under the MIT License.