# Data_Prep_ML

# Subjective Assignment – Data Preparation for Machine Learning

## Overview
This project demonstrates the complete **data preprocessing pipeline** for a **Used Car Price Prediction** regression model. The dataset contains missing values, duplicate records, numerical and categorical features. The main goal is to clean, encode, split, and scale the data properly before model training.

---

## Dataset
- **Source**: Used Cars Dataset
- **Problem Type**: Regression (Predict `selling_price`)
- **Challenges**: Missing values, duplicates, mixed data types, categorical features, and skewed numerical columns.

---

## Tasks Completed

### Task 1: Data Loading, Cleaning & Imputation
- Loaded the dataset using pandas
- Checked for missing values and duplicate rows
- Removed duplicate records
- Imputed missing values in numerical columns using:
  - **Median** for highly skewed columns
  - **Mean** for normally distributed columns

### Task 2: Encoding, Splitting & Scaling
- Applied **One-Hot Encoding** on categorical columns (`fuel_type`, `seller_type`, `transmission_type`, `owner_type`)
- Split the data into **80% Train** and **20% Test** sets
- Applied **StandardScaler** **only after splitting** to prevent **data leakage**

---

## Technologies Used
- **Python**
- **Pandas** – Data manipulation & cleaning
- **NumPy** – Numerical operations
- **Scikit-learn** – Train-test split & StandardScaler

---

## Key Learnings
- Importance of handling missing values based on skewness
- Proper use of `drop_duplicates()`
- Why we must **fit scaler only on training data**
- Avoiding data leakage by scaling **after** train-test split
- One-hot encoding for nominal categorical variables

---

## How to Run

1. Clone or download the notebook/script
2. Run all cells in Google Colab / Jupyter Notebook / VS Code
3. Make sure required libraries are installed:

```bash
pip install pandas numpy scikit-learn
