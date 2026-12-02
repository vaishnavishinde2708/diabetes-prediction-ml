from pathlib import Path
import pandas as pd
import joblib

# Load the previously trained Random Forest model pipeline
model = joblib.load(Path(__file__).resolve().parent / "diabetes_model.pkl")

# Valid (min, max, integer_only) rules for each feature
feature_rules = {
    "Pregnancies": (0, 20, True),
    "Glucose": (40, 300, False),
    "BloodPressure": (20, 150, False),
    "SkinThickness": (5, 100, False),
    "Insulin": (10, 900, False),
    "BMI": (10, 70, False),
    "DiabetesPedigreeFunction": (0.05, 2.5, False),
    "Age": (1, 120, True),
}
features = list(feature_rules.keys())

print("=" * 45)
print("       DIABETES PREDICTION SYSTEM")
print("=" * 45)
print("Enter a valid value for each feature.")
print("Press ENTER to skip a value you don't know.\n")

patient_data = {}

for feature, (min_val, max_val, is_int) in feature_rules.items():
    while True:
        user_input = input(f"Enter {feature} ({min_val}-{max_val}): ").strip()

        if user_input == "":
            patient_data[feature] = float("nan")
            break

        try:
            value = int(user_input) if is_int else float(user_input)
        except ValueError:
            print(f"Invalid value for {feature}. Please enter a valid {'whole number' if is_int else 'number'}.")
            continue

        if not (min_val <= value <= max_val):
            print(f"Invalid range for {feature}. Must be between {min_val} and {max_val}.")
            continue

        patient_data[feature] = float(value)
        break

patient_df = pd.DataFrame([patient_data], columns=features)
prediction = model.predict(patient_df)[0]
probability = model.predict_proba(patient_df)[0][1]

print("\n" + "=" * 45)
print("                 RESULT")
print("=" * 45)
print("Prediction: Diabetes" if prediction == 1 else "Prediction: No Diabetes")
print(f"Estimated model probability: {probability:.2%}")

missing_features = [f for f in features if pd.isna(patient_data[f])]
if missing_features:
    print("\nMissing inputs filled by the model's imputer:")
    print(", ".join(missing_features))

print("=" * 45)
print("Note: This is an academic ML prediction,")
print("not a medical diagnosis.")