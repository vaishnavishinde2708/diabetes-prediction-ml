
# Compare All Diabetes Prediction Models
# 5 Features vs 8 Features


import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 1. Load dataset
df = pd.read_csv("diabetes_cleaned.csv")

top_5 = [
    "Glucose", "BMI", "Age",
    "DiabetesPedigreeFunction", "Insulin"
]

all_8 = [
    "Pregnancies", "Glucose", "BloodPressure",
    "SkinThickness", "Insulin", "BMI",
    "DiabetesPedigreeFunction", "Age"
]

y = df["Outcome"]

results = []

feature_sets = {
    "5 Features": top_5,
    "8 Features": all_8
}

# 2. Train and evaluate models
for feature_name, features in feature_sets.items():

    X = df[features]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000))
        ]),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                random_state=42
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        ),

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ])
    }

    for model_name, model in models.items():

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        else:
            y_score = model.decision_function(X_test)

        results.append({
            "Model": model_name,
            "Features": feature_name,
            "Accuracy (%)": round(
                accuracy_score(y_test, y_pred) * 100, 2
            ),
            "Diabetes Recall (%)": round(
                recall_score(
                    y_test, y_pred, zero_division=0
                ) * 100, 2
            ),
            "Diabetes F1-score": round(
                f1_score(y_test, y_pred, zero_division=0), 3
            ),
            "ROC-AUC": round(
                roc_auc_score(y_test, y_score), 4
            )
        })

# 3. Display and save comparison table
comparison = pd.DataFrame(results)

print("\n===== ALL MODEL COMPARISON =====")
print(comparison.to_string(index=False))

best = comparison.loc[comparison["Accuracy (%)"].idxmax()]

print("\n===== HIGHEST ACCURACY RESULT =====")
print(best.to_string())

comparison.to_csv("model_comparison.csv", index=False)
print("\nResults saved to model_comparison.csv")

# 4. Create one accuracy comparison graph
pivot = comparison.pivot(
    index="Model",
    columns="Features",
    values="Accuracy (%)"
)

ax = pivot.plot(
    kind="bar",
    figsize=(12, 7),
    width=0.8
)

ax.set_title(
    "Diabetes Prediction: Model Accuracy Comparison",
    fontsize=15,
    fontweight="bold"
)
ax.set_xlabel("Machine Learning Model", fontsize=12)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_ylim(0, 100)
ax.legend(title="Feature Set")
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

# 5. Add accuracy percentage above each bar
for container in ax.containers:
    labels = [
        f"{bar.get_height():.2f}%"
        for bar in container
    ]

    ax.bar_label(
        container,
        labels=labels,
        padding=3,
        fontsize=9
    )

plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    "model_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("Accuracy graph saved to model_accuracy_comparison.png")

plt.show()






# 6. Compare All Four Evaluation Metrics
# Accuracy, Diabetes Recall, F1-score, and ROC-AUC

import numpy as np
import matplotlib.pyplot as plt

# Load the comparison results already generated above
comparison = pd.read_csv("model_comparison.csv")

# Convert metrics to percentages for easy comparison
comparison["F1-score (%)"] = comparison["Diabetes F1-score"] * 100
comparison["ROC-AUC (%)"] = comparison["ROC-AUC"] * 100

metrics = [
    ("Accuracy (%)", "Accuracy"),
    ("Diabetes Recall (%)", "Diabetes Recall"),
    ("F1-score (%)", "F1-score"),
    ("ROC-AUC (%)", "ROC-AUC")
]

models = [
    "Logistic Regression",
    "SVM",
    "Random Forest",
    "Decision Tree",
    "KNN"
]

feature_sets = ["5 Features", "8 Features"]

# Create four comparison panels
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
axes = axes.flatten()

x = np.arange(len(models))
width = 0.35

for ax, (metric, title) in zip(axes, metrics):

    for i, feature_set in enumerate(feature_sets):
        subset = (
            comparison[comparison["Features"] == feature_set]
            .set_index("Model")
            .reindex(models)
        )

        values = subset[metric].to_numpy()
        positions = x + (i - 0.5) * width

        bars = ax.bar(
            positions,
            values,
            width,
            label=feature_set
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=2,
            fontsize=8
        )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha="right")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend()

fig.suptitle(
    "Diabetes Prediction: Comparison of Four Evaluation Metrics",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    "all_metrics_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Saved: all_metrics_model_comparison.png")






