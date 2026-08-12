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
```
## 📊 Model Performance

Three machine learning models were trained and evaluated.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 92.76% | 2.74% | 51.38% | 5.20% | 78.48% |
| Decision Tree | **97.67%** | 13.55% | **93.57%** | **23.67%** | **95.43%** |
| Random Forest | 96.51% | 7.80% | 74.27% | 14.12% | 94.19% |

### 🏆 Selected Model

The **Decision Tree** model was selected for the final application because it achieved:

- Accuracy: **97.67%**
- Recall: **93.57%**
- F1 Score: **23.67%**
- ROC-AUC: **95.43%**

For fraud detection, recall is particularly important because missing a fraudulent transaction can be more problematic than incorrectly flagging a legitimate transaction.

## 📈 Evaluation Results

### Model Comparison

![Model Comparison](screenshots/model_comparison.png)

### Confusion Matrix

![Decision Tree Confusion Matrix](screenshots/confusion_matrix.png)

### ROC Curve

![Decision Tree ROC Curve](screenshots/roc_curve.png)

## 🚀 Run the Application

```bash
pip install -r requirements.txt
streamlit run app.py

