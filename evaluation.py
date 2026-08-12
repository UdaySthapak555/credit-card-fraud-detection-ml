import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)


# ==========================================
# 1. Load test dataset
# ==========================================

print("Loading test dataset...")

test_data = pd.read_csv("dataset/fraudTest.csv")


# ==========================================
# 2. Feature engineering
# ==========================================

test_data["trans_date_trans_time"] = pd.to_datetime(
    test_data["trans_date_trans_time"]
)

test_data["hour"] = test_data["trans_date_trans_time"].dt.hour
test_data["day"] = test_data["trans_date_trans_time"].dt.day
test_data["month"] = test_data["trans_date_trans_time"].dt.month
test_data["day_of_week"] = (
    test_data["trans_date_trans_time"].dt.dayofweek
)


# ==========================================
# 3. Remove unnecessary columns
# ==========================================

columns_to_drop = [
    "Unnamed: 0",
    "trans_date_trans_time",
    "first",
    "last",
    "street",
    "trans_num",
    "dob"
]

test_data.drop(
    columns=columns_to_drop,
    inplace=True
)


# ==========================================
# 4. Separate features and target
# ==========================================

X_test = test_data.drop(
    "is_fraud",
    axis=1
)

y_test = test_data["is_fraud"]


# ==========================================
# 5. Load Decision Tree model
# ==========================================

print("Loading Decision Tree model...")

model = joblib.load(
    "models/decision_tree_model.pkl"
)

preprocessor = joblib.load(
    "models/preprocessor.pkl"
)


# ==========================================
# 6. Preprocess test data
# ==========================================

print("Preprocessing test data...")

X_test_processed = preprocessor.transform(
    X_test
)

print("Preprocessing completed.")


# ==========================================
# 7. Make predictions
# ==========================================

print("Making predictions...")

y_pred = model.predict(
    X_test_processed
)

y_probability = model.predict_proba(
    X_test_processed
)[:, 1]


# ==========================================
# 8. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n========== CONFUSION MATRIX ==========")

print(cm)


disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Legitimate",
        "Fraudulent"
    ]
)

disp.plot()

plt.title(
    "Decision Tree - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "screenshots/confusion_matrix.png",
    dpi=300
)

plt.show()


# ==========================================
# 9. ROC Curve
# ==========================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    y_probability
)

roc_auc = auc(
    fpr,
    tpr
)

print(
    f"\nROC-AUC Score: {roc_auc:.4f}"
)


plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Decision Tree (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "Decision Tree - ROC Curve"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    "screenshots/roc_curve.png",
    dpi=300
)

plt.show()


print("\nEvaluation completed successfully!")

print(
    "Saved: screenshots/confusion_matrix.png"
)

print(
    "Saved: screenshots/roc_curve.png"
)