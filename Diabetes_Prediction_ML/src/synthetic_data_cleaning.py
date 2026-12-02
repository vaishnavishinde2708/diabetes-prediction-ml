import pandas as pd

# Load synthetic dataset
df = pd.read_csv("synthetic_data.csv")

# Display dataset
print("Dataset shape:", df.shape)
print(df.head())

# Check missing values
print("\nMissing values:\n", df.isnull().sum())

# Check Outcome distribution
print("\nOutcome distribution:\n", df["Outcome"].value_counts())

# Check minimum and maximum values
print(df.describe().round(2))

# Check duplicate rows
print("Duplicates:", df.duplicated().sum())

# Save processed dataset
df.to_csv("synthetic_data_processed.csv", index=False)

print("Processed dataset saved successfully!")




import pandas as pd
import joblib

# Load processed synthetic data
df = pd.read_csv("synthetic_data_processed.csv")

# Load trained model
model = joblib.load("diabetes_model.pkl")

# Separate input features
X = df.drop(columns=["Outcome"])

# Predict outcomes
df["Predicted_Outcome"] = model.predict(X)

# Save predictions
df.to_csv("synthetic_predictions.csv", index=False)

print(df[["Outcome", "Predicted_Outcome"]].head(10))
print("\nPredictions saved successfully!")




###Synthetic Data confusion matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Create confusion matrix
cm = confusion_matrix(
    df["Outcome"],
    df["Predicted_Outcome"]
)

# Plot confusion matrix
plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="viridis",
    cbar=True,
    annot_kws={"size": 22},
    xticklabels=["No Diabetes", "Diabetes"],
    yticklabels=["No Diabetes", "Diabetes"]
)

plt.title("Confusion Matrix - Synthetic Data Prediction", fontsize=20)
plt.xlabel("Predicted label", fontsize=16)
plt.ylabel("True label", fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14, rotation=0)

plt.tight_layout()

# Save graph
plt.savefig(
    "synthetic_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Confusion matrix saved successfully!")
print(cm)