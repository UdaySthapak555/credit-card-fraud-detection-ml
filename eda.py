import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load training data
df = pd.read_csv("dataset/fraudTrain.csv")

print("Dataset Shape:", df.shape)

# ==============================
# 1. Fraud Distribution
# ==============================

print("\nFraud Distribution:")
print(df["is_fraud"].value_counts())

# Plot fraud distribution
plt.figure(figsize=(7, 5))

sns.countplot(x="is_fraud", data=df)

plt.title("Fraud vs Legitimate Transactions")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

plt.xticks(
    [0, 1],
    ["Legitimate", "Fraudulent"]
)

plt.tight_layout()
plt.show()


# ==============================
# 2. Fraud Percentage
# ==============================

fraud_percentage = df["is_fraud"].value_counts(normalize=True) * 100

print("\nFraud Percentage:")
print(fraud_percentage)


# ==============================
# 3. Transaction Amount
# ==============================

print("\nTransaction Amount Statistics:")
print(df["amt"].describe())


# ==============================
# 4. Fraud vs Transaction Amount
# ==============================

plt.figure(figsize=(8, 5))

sns.boxplot(
    x="is_fraud",
    y="amt",
    data=df
)

plt.title("Transaction Amount by Fraud Status")
plt.xlabel("Transaction Type")
plt.ylabel("Transaction Amount")

plt.xticks(
    [0, 1],
    ["Legitimate", "Fraudulent"]
)

plt.tight_layout()
plt.show()