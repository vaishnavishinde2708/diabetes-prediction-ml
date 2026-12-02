
# Diabetes Prediction: Model Evaluation Graphs


# model_evaluation_graphs.py

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    accuracy_score
)

# 1. Load dataset
df = pd.read_csv("diabetesdata.csv")

# 2. Separate features and target
X = df.drop(columns=["Outcome"]).copy()
y = df["Outcome"]

# 3. Replace invalid zero values with missing values
invalid_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X[invalid_columns] = X[invalid_columns].replace(0, float("nan"))

# 4. Split dataset (same settings as test_diabetes_model.py)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Load saved model
model = joblib.load("diabetes_model.pkl")

# 6. Predict test data
y_pred = model.predict(X_test)

print("===== MODEL EVALUATION GRAPHS =====")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

# 7. Generate confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Diabetes", "Diabetes"]
)

disp.plot(values_format="d")
plt.title("Confusion Matrix - Diabetes Prediction")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

print("Saved: confusion_matrix.png")

# 8. Generate ROC curve
if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"Random Forest (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Diabetes Prediction")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("roc_curve.png", dpi=300, bbox_inches="tight")
    plt.show()

    print(f"ROC-AUC Score: {auc:.4f}")
    print("Saved: roc_curve.png")

else:
    print("ROC curve unavailable: model does not support predict_proba.")

print("\nGraph generation completed.")
