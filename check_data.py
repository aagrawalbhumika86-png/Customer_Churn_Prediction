import pandas as pd

# Load the original dataset
data = pd.read_csv("data/Telco-Customer-Churn.csv")

# Convert TotalCharges into numbers
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

# Fill missing values
data["TotalCharges"] = data["TotalCharges"].fillna(0)

# Save the cleaned dataset
data.to_csv("data/cleaned_churn.csv", index=False)

print("Cleaned dataset saved successfully!")
