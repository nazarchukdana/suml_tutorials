import os
import joblib

# Load the trained model

APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.normpath(os.path.join(APP_DIR, "..", "model.joblib"))

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"model.joblib not found at {MODEL_PATH}. "
        "Run train_model.py from the project root first."
    )

model = joblib.load(MODEL_PATH)

# predict(features) goes below
