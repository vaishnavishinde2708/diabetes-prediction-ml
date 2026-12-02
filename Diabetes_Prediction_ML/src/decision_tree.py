
# Diabetes Prediction Using Decision Tree
# Top 5 Features

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 1. Load cleaned dataset
df = pd.read_csv("diabetes_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Select top 5 features
selected_features = [
    "Glucose",
    "BMI",
    "Age",
    "DiabetesPedigreeFunction",
    "Insulin"
]

X = df[selected_features]
y = df["Outcome"]

print("\nNumber of features:", X.shape[1])
print("Selected features:", selected_features)

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 4. Create Decision Tree model
dt_model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

# 5. Train model
dt_model.fit(X_train, y_train)

print("\nDecision Tree model trained successfully!")

# 6. Make predictions
y_pred = dt_model.predict(X_test)
y_prob = dt_model.predict_proba(X_test)[:, 1]

# 7. Evaluate model
print("\n===== Decision Tree Results (Top 5 Features) =====")

print(
    "\nAccuracy:",
    round(accuracy_score(y_test, y_pred) * 100, 2),
    "%"
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Diabetes", "Diabetes"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print(
    "\nROC-AUC Score:",
    round(roc_auc_score(y_test, y_prob), 4)
)


# Diabetes Prediction Using Decision Tree
# All 8 Features

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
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

# 2. Select all 8 input features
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

print("\nNumber of features:", X.shape[1])
print("Selected features:", features)

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 4. Create and train the Decision Tree model
dt_model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

print("\nDecision Tree model trained successfully!")

# 5. Make predictions
y_pred = dt_model.predict(X_test)
y_prob = dt_model.predict_proba(X_test)[:, 1]

# 6. Evaluate the model
print("\n===== Decision Tree Results (All 8 Features) =====")

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Diabetes", "Diabetes"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print(
    "\nROC-AUC Score:",
    round(roc_auc_score(y_test, y_prob), 4)
)
