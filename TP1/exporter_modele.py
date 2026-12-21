
# ===== 1. Import the libraries =====
import mlflow
import mlflow.sklearn


# ===== 2. Connect to the Registry database (the one from Lab 4) =====
mlflow.set_tracking_uri("sqlite:///mlflow.db")


# ===== 3. Load the champion from the Registry =====
model = mlflow.sklearn.load_model("models:/churn-model@champion")


# ===== 4. Save it to an ordinary folder named "model" =====
# serialization_format="cloudpickle": same format as in Labs 3 and 4
# This allows the model to be loaded using the compatible format.
# The folder will be copied into the Docker image.
# The Docker image will no longer need access to the Registry.

mlflow.sklearn.save_model(
    model,
    path="model",
    serialization_format="cloudpickle"
)


# ===== 5. Confirm the export =====
print("Champion exported to the model/ folder")
