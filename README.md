# 💳 Credit Card Fraud Detection using Machine Learning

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

The project uses the **Credit Card Fraud Detection Dataset from Kaggle**.

The dataset contains transaction information such as:

- Transaction amount
- Transaction category
- Merchant
- Location
- Customer information
- Transaction date and time
- Fraud label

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