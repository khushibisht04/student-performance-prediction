# Student Performance Prediction

## Project Overview
This project builds an end-to-end Machine Learning pipeline to predict whether a student will pass or fail based on demographic, social, and behavioral attributes.

The goal is to simulate an early-stage student risk detection system using non-grade features to avoid data leakage.

Dataset: UCI Student Performance Dataset  
Source: UCI Machine Learning Repository  

---

## Problem Statement
Can we predict student academic success using non-academic indicators such as:

- Study time  
- Past failures  
- Family support  
- Alcohol consumption  
- Absences  
- Social activity  

Instead of using prior grades (G1, G2), which would cause data leakage.

---

## Target Variable
- Pass (1) → Final grade (G3) ≥ 10  
- Fail (0) → Final grade (G3) < 10  

---

## Approach

### 1. Data Preprocessing
- Loaded dataset using Pandas  
- Created binary target variable from G3  
- Dropped G1, G2, G3 to prevent leakage  
- Applied OneHotEncoding to categorical features  
- Built preprocessing pipeline using ColumnTransformer  

### 2. Modeling
- Logistic Regression (baseline)  
- Random Forest Classifier  
- Hyperparameter tuning using GridSearchCV  
- Cross-validation for robust evaluation  

### 3. Evaluation Metrics
- Accuracy  
- Precision  
- Recall  
- F1-score  
- Confusion Matrix  

Baseline Accuracy: ~67%  
Best Model Cross-Validation Accuracy: ~71%  

---

## Tech Stack
- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Matplotlib / Seaborn  
- Joblib  

---

## Project Structure
```
student-performance-prediction/
│
├── data/
│   └── student-mat.csv
│
├── student_performance.ipynb
├── student_model.pkl
├── requirements.txt
└── README.md
```

---

## How to Run
1. Clone the repository  
2. Install dependencies  
   ```
   pip install -r requirements.txt
   ```
3. Open and run `student_performance.ipynb`  

---

## Key Insights
- Study time and past failures are strong predictors of performance.  
- Absences negatively impact passing probability.  
- Behavioral and social factors contribute meaningfully to classification performance.  

---

## Data Leakage Prevention
Prior grade columns (G1, G2) were intentionally removed to simulate realistic early intervention prediction scenarios.

---

## Model Serialization
The final trained pipeline is saved using:

```
joblib.dump(best_model, "student_model.pkl")
```

This ensures reproducibility and deployment readiness.
