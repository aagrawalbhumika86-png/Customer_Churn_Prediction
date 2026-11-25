import pandas as pd

# Load the cleaned dataset
data = pd.read_csv("data/cleaned_churn.csv")

# Remove customer ID because it does not help prediction
data = data.drop("customerID", axis=1)

# Separate features and target
X = data.drop("Churn", axis=1)
y = data["Churn"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)
X = pd.get_dummies(X, drop_first=True)

print("Encoded features shape:", X.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)