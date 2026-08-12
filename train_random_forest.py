import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. Load datasets
# ==========================================

print("Loading datasets...")

train_data = pd.read_csv("dataset/fraudTrain.csv")
test_data = pd.read_csv("dataset/fraudTest.csv")

print("Training data loaded.")
print("Testing data loaded.")


# ==========================================
# 2. Date feature engineering
# ==========================================

print("Processing date information...")

for df in [train_data, test_data]:

    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"]
    )

    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day"] = df["trans_date_trans_time"].dt.day
    df["month"] = df["trans_date_trans_time"].dt.month
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek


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

train_data.drop(columns=columns_to_drop, inplace=True)
test_data.drop(columns=columns_to_drop, inplace=True)


# ==========================================
# 4. Separate features and target
# ==========================================

X_train = train_data.drop("is_fraud", axis=1)
y_train = train_data["is_fraud"]

X_test = test_data.drop("is_fraud", axis=1)
y_test = test_data["is_fraud"]


# ==========================================
# 5. Define feature types
# ==========================================

categorical_features = [
    "merchant",
    "category",
    "gender",
    "city",
    "state",
    "job"
]

numerical_features = [
    "cc_num",
    "amt",
    "zip",
    "lat",
    "long",
    "city_pop",
    "unix_time",
    "merch_lat",
    "merch_long",
    "hour",
    "day",
    "month",
    "day_of_week"
]


# ==========================================
# 6. Create preprocessing pipeline
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            ),
            categorical_features
        )
    ]
)


# ==========================================
# 7. Transform data
# ==========================================

print("Preprocessing training data...")

X_train_processed = preprocessor.fit_transform(X_train)

print("Preprocessing testing data...")

X_test_processed = preprocessor.transform(X_test)

print("Preprocessing completed.")


# ==========================================
# 8. Train Random Forest
# ==========================================

print("\nTraining Random Forest...")
print("This may take some time because the dataset is large.")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_processed, y_train)

print("Random Forest training completed!")


# ==========================================
# 9. Predictions
# ==========================================

print("\nMaking predictions...")

y_pred = model.predict(X_test_processed)

y_probability = model.predict_proba(
    X_test_processed
)[:, 1]


# ==========================================
# 10. Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_probability
)


print("\n========== RANDOM FOREST RESULTS ==========")

print(f"Accuracy :  {accuracy:.4f}")
print(f"Precision:  {precision:.4f}")
print(f"Recall   :  {recall:.4f}")
print(f"F1 Score :  {f1:.4f}")
print(f"ROC-AUC  :  {roc_auc:.4f}")


# ==========================================
# 11. Classification Report
# ==========================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Legitimate",
            "Fraudulent"
        ],
        zero_division=0
    )
)


# ==========================================
# 12. Confusion Matrix
# ==========================================

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# ==========================================
# 13. Save model
# ==========================================

joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

joblib.dump(
    preprocessor,
    "models/random_forest_preprocessor.pkl"
)

print("\nModel saved successfully!")

print(
    "Saved as: models/random_forest_model.pkl"
)

print(
    "Preprocessor saved as: models/random_forest_preprocessor.pkl"
)