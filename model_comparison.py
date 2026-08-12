import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# Model Performance Results
# ==========================================

results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        0.9276,
        0.9767,
        0.9651
    ],
    "Precision": [
        0.0274,
        0.1355,
        0.0780
    ],
    "Recall": [
        0.5138,
        0.9357,
        0.7427
    ],
    "F1 Score": [
        0.0520,
        0.2367,
        0.1412
    ],
    "ROC-AUC": [
        0.7848,
        0.9543,
        0.9419
    ]
}


# Create DataFrame
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========\n")
print(results_df.to_string(index=False))


# ==========================================
# Save comparison table
# ==========================================

results_df.to_csv(
    "model_results.csv",
    index=False
)

print("\nComparison table saved as: model_results.csv")


# ==========================================
# Create comparison chart
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

plt.figure(figsize=(12, 7))

x = range(len(results_df))

width = 0.25

for i, model in enumerate(results_df["Model"]):

    values = results_df.loc[
        i,
        metrics
    ].values

    positions = [
        j + (i - 1) * width
        for j in range(len(metrics))
    ]

    plt.bar(
        positions,
        values,
        width=width,
        label=model
    )


plt.xticks(
    range(len(metrics)),
    metrics
)

plt.ylabel("Score")
plt.xlabel("Evaluation Metrics")

plt.title(
    "Machine Learning Model Performance Comparison"
)

plt.ylim(0, 1.05)

plt.legend()

plt.tight_layout()

plt.savefig(
    "screenshots/model_comparison.png",
    dpi=300
)

plt.show()

print(
    "\nChart saved as: "
    "screenshots/model_comparison.png"
)