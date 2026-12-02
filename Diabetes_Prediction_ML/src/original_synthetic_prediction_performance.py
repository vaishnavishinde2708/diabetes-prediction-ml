
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split

# 1. Load datasets
original = pd.read_csv("diabetesdata.csv")
synthetic = pd.read_csv("synthetic_data_processed.csv")

# 2. Load trained model
model = joblib.load("diabetes_model.pkl")

# 3. Prepare original dataset
X = original.drop(columns=["Outcome"]).copy()
y = original["Outcome"]

# Replace invalid zero measurements with missing values
invalid_cols = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]
X[invalid_cols] = X[invalid_cols].replace(0, float("nan"))

# 4. Split original dataset
_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Prepare synthetic dataset
X_syn = synthetic.drop(columns=["Outcome"])
y_syn = synthetic["Outcome"]

# 6. Generate predictions
pred_original = model.predict(X_test)
pred_synthetic = model.predict(X_syn)

# 7. Calculate metrics as percentages
def get_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred) * 100,
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ) * 100,
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ) * 100,
        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ) * 100
    }

results = pd.DataFrame({
    "Original Test Data": get_metrics(y_test, pred_original),
    "Synthetic Data": get_metrics(y_syn, pred_synthetic)
})

# 8. Print percentage results
print("\nModel Performance Comparison (%)")
print(results.round(2).to_string())

# 9. Create bar graph
ax = results.plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 110),
    rot=0,
    width=0.75
)

plt.title("Original vs Synthetic Data Prediction Performance")
plt.ylabel("Score (%)")
plt.xlabel("Evaluation Metric")

# Display percentage labels above every bar
for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

plt.legend(loc="upper right")
plt.tight_layout()

# 10. Save and display graph
plt.savefig(
    "original_vs_synthetic_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nCode executed successfully!")
