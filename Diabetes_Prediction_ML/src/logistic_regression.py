
# Diabetes Prediction Using Logistic Regression

# 1. Import Libraries
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# 2. Load Cleaned Dataset
cleaned_df = pd.read_csv("diabetes_cleaned.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", cleaned_df.shape)

# 3. Select Features and Target
selected_features = [
    "Glucose",
    "BMI",
    "Age",
    "DiabetesPedigreeFunction",
    "Insulin"
]

X = cleaned_df[selected_features]
y = cleaned_df["Outcome"]

# 4. Split Dataset into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 5. Create Logistic Regression Model
lr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

# 6. Train Model
lr_model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")

# 7. Make Predictions
y_pred = lr_model.predict(X_test)
y_prob = lr_model.predict_proba(X_test)[:, 1]

# 8. Evaluate Model
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n===== Logistic Regression Results =====")

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Diabetes", "Diabetes"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print(f"\nROC-AUC Score: {roc_auc:.4f}")



# Diabetes Prediction Using Logistic Regression
# Using All 8 Features

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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

# 2. Separate features and target
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

print("\nNumber of features:", X.shape[1])

# 3. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Create Logistic Regression model
lr_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

# 5. Train model
lr_model.fit(X_train, y_train)

print("\nModel trained successfully!")

# 6. Make predictions
y_pred = lr_model.predict(X_test)
y_prob = lr_model.predict_proba(X_test)[:, 1]

# 7. Evaluate model
print("\n===== Logistic Regression Results =====")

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
