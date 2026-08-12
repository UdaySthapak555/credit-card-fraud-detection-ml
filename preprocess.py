import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


# ==========================================
# 1. Load the datasets
# ==========================================

train_data = pd.read_csv("dataset/fraudTrain.csv")
test_data = pd.read_csv("dataset/fraudTest.csv")


# ==========================================
# 2. Convert transaction date to datetime
# ==========================================

train_data["trans_date_trans_time"] = pd.to_datetime(
    train_data["trans_date_trans_time"]
)

test_data["trans_date_trans_time"] = pd.to_datetime(
    test_data["trans_date_trans_time"]
)


# ==========================================
# 3. Create time-based features
# ==========================================

for df in [train_data, test_data]:

    df["hour"] = df["trans_date_trans_time"].dt.hour
    df["day"] = df["trans_date_trans_time"].dt.day
    df["month"] = df["trans_date_trans_time"].dt.month
    df["day_of_week"] = df["trans_date_trans_time"].dt.dayofweek


# ==========================================
# 4. Remove unnecessary columns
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

train_data = train_data.drop(columns=columns_to_drop)
test_data = test_data.drop(columns=columns_to_drop)


# ==========================================
# 5. Separate features and target
# ==========================================

X_train = train_data.drop("is_fraud", axis=1)
y_train = train_data["is_fraud"]

X_test = test_data.drop("is_fraud", axis=1)
y_test = test_data["is_fraud"]


# ==========================================
# 6. Define feature types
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
# 7. Create preprocessing pipeline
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
# 8. Fit ONLY on training data
# ==========================================

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# ==========================================
# 9. Display results
# ==========================================

print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)

print("Original testing shape:", X_test.shape)
print("Processed testing shape:", X_test_processed.shape)

print("\nTraining fraud distribution:")
print(y_train.value_counts())

print("\nTesting fraud distribution:")
print(y_test.value_counts())