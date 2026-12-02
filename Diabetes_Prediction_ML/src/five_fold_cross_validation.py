
# Five-Fold Cross-Validation: 8 Features Only
# Diabetes Prediction Using Five ML Models

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

# 1. Load dataset
df = pd.read_csv("diabetesdata.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Define all eight features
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

X = df[features].copy()
y = df["Outcome"]

# 3. Replace invalid zero measurements with missing values
invalid_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X[invalid_columns] = X[invalid_columns].replace(
    0, float("nan")
)

# 4. Configure five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 5. Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

# 6. Define five machine learning models
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=100,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ))
    ]),

    "KNN": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ])
}

# 7. Evaluate each model using five folds
results = []

print("\n===== 8-FEATURE FIVE-FOLD CROSS-VALIDATION =====")

for model_name, model in models.items():

    print(f"Evaluating {model_name}...")

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise"
    )

    results.append({
        "Model": model_name,
        "Mean Accuracy (%)": round(
            scores["test_accuracy"].mean() * 100, 2
        ),
        "Accuracy SD (%)": round(
            scores["test_accuracy"].std() * 100, 2
        ),
        "Mean Diabetes Recall (%)": round(
            scores["test_recall"].mean() * 100, 2
        ),
        "Mean F1-score": round(
            scores["test_f1"].mean(), 3
        ),
        "Mean ROC-AUC": round(
            scores["test_roc_auc"].mean(), 4
        )
    })

# 8. Display results
comparison = pd.DataFrame(results)

print("\n===== FINAL RESULTS: 8 FEATURES =====")
print(comparison.to_string(index=False))

# 9. Save results to CSV
comparison.to_csv(
    "five_fold_cv_8_features_results.csv",
    index=False
)

print("\nResults saved to five_fold_cv_8_features_results.csv")

# 10. Plot mean accuracy comparison
plt.figure(figsize=(10, 6))

bars = plt.bar(
    comparison["Model"],
    comparison["Mean Accuracy (%)"]
)

plt.bar_label(
    bars,
    labels=[
        f"{value:.2f}%"
        for value in comparison["Mean Accuracy (%)"]
    ],
    padding=3
)

plt.title(
    "Five-Fold Cross-Validation: Diabetes Prediction (8 Features)"
)
plt.xlabel("Machine Learning Model")
plt.ylabel("Mean Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(
    "five_fold_cv_8_features.png",
    dpi=300,
    bbox_inches="tight"
)

print("Graph saved to five_fold_cv_8_features.png")

plt.show()

print("\nEight-feature cross-validation completed!")







# Five-Fold Cross-Validation: 5 Features Only
# Diabetes Prediction Using Five ML Models

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

# 1. Load dataset
df = pd.read_csv("diabetesdata.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Select the top five features
features = [
    "Glucose",
    "BMI",
    "Age",
    "DiabetesPedigreeFunction",
    "Insulin"
]

X = df[features].copy()
y = df["Outcome"]

# 3. Replace invalid zero measurements with missing values
invalid_columns = ["Glucose", "BMI", "Insulin"]

X[invalid_columns] = X[invalid_columns].replace(
    0, float("nan")
)

# 4. Configure five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 5. Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

# 6. Define five machine learning models
models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=100,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ))
    ]),

    "KNN": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ])
}

# 7. Evaluate all models using five folds
results = []

print("\n===== 5-FEATURE FIVE-FOLD CROSS-VALIDATION =====")

for model_name, model in models.items():

    print(f"Evaluating {model_name}...")

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise"
    )

    results.append({
        "Model": model_name,
        "Mean Accuracy (%)": round(
            scores["test_accuracy"].mean() * 100, 2
        ),
        "Accuracy SD (%)": round(
            scores["test_accuracy"].std() * 100, 2
        ),
        "Mean Diabetes Recall (%)": round(
            scores["test_recall"].mean() * 100, 2
        ),
        "Mean F1-score": round(
            scores["test_f1"].mean(), 3
        ),
        "Mean ROC-AUC": round(
            scores["test_roc_auc"].mean(), 4
        )
    })

# 8. Display results
comparison = pd.DataFrame(results)

print("\n===== FINAL RESULTS: 5 FEATURES =====")
print(comparison.to_string(index=False))

# 9. Save results
comparison.to_csv(
    "five_fold_cv_5_features_results.csv",
    index=False
)

print("\nResults saved to five_fold_cv_5_features_results.csv")

# 10. Plot mean accuracy comparison
plt.figure(figsize=(10, 6))

bars = plt.bar(
    comparison["Model"],
    comparison["Mean Accuracy (%)"]
)

plt.bar_label(
    bars,
    labels=[
        f"{value:.2f}%"
        for value in comparison["Mean Accuracy (%)"]
    ],
    padding=3
)

plt.title(
    "Five-Fold Cross-Validation: Diabetes Prediction (5 Features)"
)
plt.xlabel("Machine Learning Model")
plt.ylabel("Mean Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()

plt.savefig(
    "five_fold_cv_5_features.png",
    dpi=300,
    bbox_inches="tight"
)

print("Graph saved to five_fold_cv_5_features.png")

plt.show()

print("\nFive-feature cross-validation completed!")

