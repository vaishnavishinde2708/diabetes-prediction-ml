##Testing 
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load dataset
df = pd.read_csv("diabetesdata.csv")

# 2. Separate input features and target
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

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Load the trained model
model = joblib.load("diabetes_model.pkl")

# 6. Generate predictions
y_pred = model.predict(X_test)

# 7. Display model accuracy
print("=" * 45)
print("       DIABETES MODEL TESTING")
print("=" * 45)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy * 100:.2f}%")

# 8. Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Diabetes", "Diabetes"],
        zero_division=0
    )
)

# 9. Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("Confusion Matrix:")
print(cm)

# 10. ROC-AUC score
if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"\nROC-AUC Score: {auc:.4f}")
else:
    print("\nROC-AUC score unavailable: predict_proba is unsupported.")

print("\nTesting completed successfully.")
