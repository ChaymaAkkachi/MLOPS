
# ===== 1. Import the libraries =====
import mlflow
import mlflow.sklearn
import pandas as pd

# ===== 2. Connect to the same database as Lab 3 =====
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# ===== 3. Load the champion model using its alias =====
# We don't need to know the model's version or run ID.
model = mlflow.sklearn.load_model("models:/churn-model@champion")

print("Model loaded:", type(model).__name__)
print("Expected variables:", list(model.feature_names_in_))

# ===== 4. Create a new customer =====
# Example: a customer with a Standard subscription.
customer = pd.DataFrame([{
    "age": 35,
    "salaire": 2500,
    "anciennete": 1,
    "consommation": 10,
    "abonnement_Premium": False,
    "abonnement_Standard": True
}])

# ===== 5. Keep the expected features in the correct order =====
expected_features = list(model.feature_names_in_)

missing_features = set(expected_features) - set(customer.columns)

if missing_features:
    raise ValueError(
        f"Missing features in customer data: {missing_features}"
    )

customer = customer[expected_features]

# ===== 6. Predict customer churn =====
# 1 = customer leaves; 0 = customer stays.
prediction = model.predict(customer)[0]

print(
    "Will the customer leave? ->",
    "YES" if prediction == 1 else "NO"
)
