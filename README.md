## 💳 Credit Card Fraud Detection using Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-purple?logo=pandas)
![Status](https://img.shields.io/badge/Status-Completed-success)

A machine learning-based web application that detects potentially fraudulent credit card transactions using classification algorithms and provides an interactive Streamlit interface.

## 🚀 Project Overview

Credit card fraud is a major challenge in digital financial transactions. This project uses machine learning to classify transactions as:

- ✅ Legitimate
- 🚨 Fraudulent

Three machine learning algorithms were trained and evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest

After comparing the models, the **Decision Tree** was selected for the Streamlit application based on its strong fraud detection performance.

## 📊 Dataset

## 📊 Dataset

The project uses the **Credit Card Fraud Detection Dataset** from Kaggle.

**Dataset source:**  
https://www.kaggle.com/datasets/kartik2112/fraud-detection

The dataset contains two files:

- `fraudTrain.csv`
- `fraudTest.csv`

The dataset includes transaction information such as:

- Transaction amount
- Merchant
- Transaction category
- Customer location
- Merchant location
- Transaction date and time
- Customer demographic information
- Fraud label (`is_fraud`)

The dataset is intentionally **not included in this repository** because of its large size.
## 🧠 Machine Learning Workflow

```text
Kaggle Dataset
      ↓
Data Exploration
      ↓
Data Cleaning & Preprocessing
      ↓
Feature Engineering
      ↓
Model Training
      ↓
Model Evaluation
      ↓
Model Comparison
      ↓
Decision Tree Selection
      ↓
Streamlit Web Application
      ↓
Fraud Prediction