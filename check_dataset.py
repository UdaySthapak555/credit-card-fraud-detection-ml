import pandas as pd

# Load the datasets
train_data = pd.read_csv("dataset/fraudTrain.csv")
test_data = pd.read_csv("dataset/fraudTest.csv")

# ==============================
# TRAINING DATA
# ==============================

print("========== TRAINING DATA ==========")

print("Shape:", train_data.shape)

print("\nColumns:")
print(train_data.columns.tolist())

print("\nFirst 5 rows:")
print(train_data.head())

print("\nData Types:")
print(train_data.dtypes)

print("\nMissing Values:")
print(train_data.isnull().sum())

print("\nFraud Distribution:")
print(train_data["is_fraud"].value_counts())

# ==============================
# TESTING DATA
# ==============================

print("\n========== TESTING DATA ==========")

print("Shape:", test_data.shape)

print("\nFraud Distribution:")
print(test_data["is_fraud"].value_counts())