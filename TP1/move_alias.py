
# ===== 1. Import the libraries =====
import mlflow
from mlflow import MlflowClient

# Connect to the same database as Lab 3
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

# ===== 2. Find the run "trial-2" =====
# This is the weakest model from Lab 3.
runs = mlflow.search_runs(
    experiment_names=["churn-prediction"],
    filter_string="tags.mlflow.runName = 'trial-2'"
)

if runs.empty:
    raise ValueError("Run 'trial-2' was not found.")

run_id = runs.iloc[0]["run_id"]

print("Run found:", run_id)

# ===== 3. Register the run as a new model version =====
# This creates a new version of the existing registered model.
v = mlflow.register_model(
    model_uri=f"runs:/{run_id}/model",
    name="churn-model"
)

print("New version created:", v.version)

# ===== 4. Check the current champion =====
current = client.get_model_version_by_alias(
    name="churn-model",
    alias="champion"
)

# Save the current champion version before moving the alias.
previous_version = current.version

print("Current champion: version", previous_version)

# ===== 5. Move the champion alias to the new version =====
client.set_registered_model_alias(
    name="churn-model",
    alias="champion",
    version=v.version
)

new_champion = client.get_model_version_by_alias(
    name="churn-model",
    alias="champion"
)

print("After the move: champion -> version", new_champion.version)

# ===== 6. Restore the original champion =====
client.set_registered_model_alias(
    name="churn-model",
    alias="champion",
    version=previous_version
)

restored_champion = client.get_model_version_by_alias(
    name="churn-model",
    alias="champion"
)

print("After going back: champion -> version", restored_champion.version)
