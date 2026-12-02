
# Training vs Testing Accuracy Comparison
# Diabetes Prediction: 5 Features and 8 Features

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score

# 1. Load dataset
df = pd.read_csv("diabetesdata.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Define feature sets
top_5 = [
    "Glucose",
    "BMI",
    "Age",
    "DiabetesPedigreeFunction",
    "Insulin"
]

all_8 = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

X_all = df.drop(columns=["Outcome"]).copy()
y = df["Outcome"]

# 3. Replace invalid zero measurements with missing values
invalid_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X_all[invalid_columns] = X_all[invalid_columns].replace(
    0, float("nan")
)

feature_sets = {
    "5 Features": top_5,
    "8 Features": all_8
}

# 4. Define models
def create_models():
    return {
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

# 5. Train and evaluate each model
results = []

for feature_name, features in feature_sets.items():

    print(f"\n===== {feature_name.upper()} =====")

    X = X_all[features]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    for model_name, model in create_models().items():

        model.fit(X_train, y_train)

        # Predictions on training and testing data
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        train_accuracy = accuracy_score(
            y_train, train_predictions
        ) * 100

        test_accuracy = accuracy_score(
            y_test, test_predictions
        ) * 100

        difference = train_accuracy - test_accuracy

        results.append({
            "Model": model_name,
            "Features": feature_name,
            "Training Accuracy (%)": round(train_accuracy, 2),
            "Testing Accuracy (%)": round(test_accuracy, 2),
            "Train-Test Gap (%)": round(difference, 2)
        })

# 6. Display comparison table
comparison = pd.DataFrame(results)

print("\n===== TRAINING VS TESTING ACCURACY =====")
print(comparison.to_string(index=False))

# 7. Save results
comparison.to_csv(
    "train_vs_test_accuracy_results.csv",
    index=False
)

print("\nResults saved to train_vs_test_accuracy_results.csv")

# 8. Generate a separate graph for each feature set
for feature_name in ["5 Features", "8 Features"]:

    subset = comparison[
        comparison["Features"] == feature_name
    ].set_index("Model")

    plot_data = subset[
        ["Training Accuracy (%)", "Testing Accuracy (%)"]
    ]

    ax = plot_data.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.8
    )

    ax.set_title(
        f"Training vs Testing Accuracy ({feature_name})",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Machine Learning Model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(title="Accuracy Type")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for container in ax.containers:
        labels = [
            f"{bar.get_height():.2f}%"
            for bar in container
        ]

        ax.bar_label(
            container,
            labels=labels,
            padding=3,
            fontsize=8
        )

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    filename = (
        "train_vs_test_5_features.png"
        if feature_name == "5 Features"
        else "train_vs_test_8_features.png"
    )

    plt.savefig(
        filename,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Graph saved to {filename}")
    plt.show()
    plt.close()

print("\nTraining vs testing comparison completed!")
