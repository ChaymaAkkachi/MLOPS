
# ===== 1. Import the libraries =====
import mlflow
from mlflow import MlflowClient

# ===== 2. Connect to the same database as Lab 3 =====
# The mlflow.db file stores experiment and run information.
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# ===== 3. Find the best run =====
# Sort runs by F1-score in descending order.
runs = mlflow.search_runs(
    experiment_names=["churn-prediction"],
    order_by=["metrics.f1 DESC"]
)

# Check that at least one run exists.
if runs.empty:
    raise ValueError(
        "No runs found for the experiment 'churn-prediction'."
    )

# Select the run with the highest F1-score.
best = runs.iloc[0]
run_id = best["run_id"]

print(
    "Best run:",
    best.get("tags.mlflow.runName", "Unnamed run"),
    "| ID:",
    run_id[:8],
    "..."
)

# ===== 4. Register the best model =====
# The model must have been logged under the artifact path "model".
model_uri = f"runs:/{run_id}/model"

result = mlflow.register_model(
    model_uri=model_uri,
    name="churn-model"
)

print(
    "Model registered: churn-model | Version:",
    result.version
)

# ===== 5. Assign the 'champion' alias =====
client = MlflowClient()

client.set_registered_model_alias(
    name="churn-model",
    alias="champion",
    version=result.version
)

print(
    f"Alias 'champion' -> version {result.version}"
)
