# 1) Data Preprocessing

# Import important libraries
import pandas as pd
import numpy as np

# Load Dataset
df = pd.read_csv("diabetesdata.csv")

print(df.head())
print(df.shape)
print(df.columns)

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Zero values
print("\nZero values:")
print((df == 0).sum())

# Replace invalid zero values with NaN
cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

df[cols] = df[cols].replace(0, np.nan)

print("\nMissing values after replacing zeros:")
print(df.isnull().sum())

# Fill missing values with median
for col in cols:
    df[col] = df[col].fillna(df[col].median())

print("\nMissing values after median imputation:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Check data types
print("\nData types:")
print(df.dtypes)

# Check for outliers using IQR
print("\nOutlier count:")

for col in df.columns:
    if col != 'Outcome':
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        outliers = ((df[col] < lower) | (df[col] > upper)).sum()

        print(col, ":", outliers)

# Save cleaned dataset
df.to_csv("diabetes_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")


# 2) Checking Cleaned Data

# Load cleaned dataset
cleaned_df = pd.read_csv("diabetes_cleaned.csv")

print("\nFirst 5 rows:")
print(cleaned_df.head())

print("\nDataset shape:")
print(cleaned_df.shape)

print("\nMissing values:")
print(cleaned_df.isnull().sum())

print("\nDuplicate rows:")
print(cleaned_df.duplicated().sum())

print("\nData types:")
print(cleaned_df.dtypes)

print("\nBasic statistics:")
print(cleaned_df.describe())

#DATA INFO
df.info()

column= df.columns

cleaned_df.info()


# 4) Feature Importance Using Random Forest

from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import matplotlib.pyplot as plt

# Separate features (X) and target (y)
X = cleaned_df.drop('Outcome', axis=1)
y = cleaned_df['Outcome']

# Train Random Forest model
rf = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

rf.fit(X, y)

# Calculate feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
})

# Sort by importance in descending order
feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

# Display feature importance
print("Random Forest Feature Importance:")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(
    feature_importance['Feature'],
    feature_importance['Importance']
)

plt.xlabel('Importance Score')
plt.ylabel('Features')
plt.title('Feature Importance for Diabetes Prediction')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


# Save feature importance graph
plt.savefig(
    "feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show(block=False)
plt.pause(2)
plt.close()


# Feature Selection Using Random Forest Importance

# Select the top 5 features
selected_features = feature_importance.head(5)['Feature'].tolist()

# Create selected feature dataset
X_selected = X[selected_features]

print("Selected features:")
print(selected_features)

print("\nSelected feature data shape:")
print(X_selected.shape)

