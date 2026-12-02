
# Diabetes Prediction Using Random Forest
## Model Traning Random Forest 
# All 8 Features

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load dataset
df = pd.read_csv("diabetes_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Select all 8 features
features = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

X = df[features]
y = df["Outcome"]

print("Number of features:", len(features))

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Create Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

# 5. Train model
rf_model.fit(X_train, y_train)

# 6. Make predictions
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

# 7. Display results
print("\n===== RANDOM FOREST: ALL 8 FEATURES =====")

print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Diabetes", "Diabetes"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# 8. Display feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(importance.to_string(index=False))


# Diabetes Prediction Using Random Forest
# Top 5 Features

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load the cleaned dataset
df = pd.read_csv("diabetes_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Select the top 5 features
features = [
    "Glucose",
    "BMI",
    "Age",
    "DiabetesPedigreeFunction",
    "Insulin"
]

X = df[features]
y = df["Outcome"]

print("\nNumber of features:", len(features))
print("Selected features:", features)

# 3. Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Create the Random Forest Classifier
# Use the same settings as the 8-feature model
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

# 5. Train the model
rf_model.fit(X_train, y_train)

print("\nRandom Forest trained successfully!")

# 6. Generate predictions
y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:, 1]

# 7. Evaluate the model
print("\n===== RANDOM FOREST RESULTS: TOP 5 FEATURES =====")

print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Diabetes", "Diabetes"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print(f"\nROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# 8. Display feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(importance.to_string(index=False))
