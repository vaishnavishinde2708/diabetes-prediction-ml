
import pandas as pd
import joblib

# Load the previously trained Random Forest model pipeline
model = joblib.load("diabetes_model.pkl")

# Define the eight input features required by the model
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

# Display the program title and instructions
print("=" * 45)
print("       DIABETES PREDICTION SYSTEM")
print("=" * 45)
print("Enter a number for each feature.")
print("Press ENTER to skip a value you don't know.\n")

# Create a dictionary to store patient input values
patient_data = {}

# Collect input values for all eight features
for feature in features:
    while True:
        # Ask the user to enter a value
        user_input = input(f"Enter {feature}: ").strip()

        # Store a missing value if the user presses Enter
        if user_input == "":
            patient_data[feature] = float("nan")
            break

        try:
            # Convert the entered value into a number
            patient_data[feature] = float(user_input)
            break
        except ValueError:
            # Display an error for invalid input
            print("Invalid input. Enter a number or press ENTER to skip.")

# Convert the input dictionary into a DataFrame
# using the same feature names and order as model training
patient_df = pd.DataFrame([patient_data], columns=features)

# Predict the class using the trained model pipeline
prediction = model.predict(patient_df)[0]

# Calculate the model's estimated probability for class 1
probability = model.predict_proba(patient_df)[0][1]

# Display the prediction result
print("\n" + "=" * 45)
print("                 RESULT")
print("=" * 45)

# Interpret the predicted class
if prediction == 1:
    print("Prediction: Diabetes")
else:
    print("Prediction: No Diabetes")

# Display the estimated probability of class 1
print(f"Estimated model probability: {probability:.2%}")

# Identify the features for which the user provided no value
missing_features = [
    feature for feature in features
    if pd.isna(patient_data[feature])
]

# Inform the user if any inputs were missing
if missing_features:
    print("\nMissing inputs filled by the model's imputer:")
    print(", ".join(missing_features))

# Display a disclaimer
print("=" * 45)
print("Note: This is an academic ML prediction,")
print("not a medical diagnosis.")
