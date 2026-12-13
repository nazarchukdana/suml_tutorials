import json
import os

import streamlit as st

from predict import predict

# Page title and explanation
st.title("Iris Species Predictor")

st.write(
    "This app predicts the species of an iris flower "
    "(Setosa, Versicolor or Virginica) from four measurements. "
    "Enter the measurements in centimeters and click **Predict**."
)

# Four numeric inputs, in the same order as the training data:
# sepal length, sepal width, petal length, petal width
sepal_length = st.number_input(
    "Sepal length (cm)", min_value=0.0, max_value=10.0,
    value=5.1, step=0.1, format="%.1f"
)
sepal_width = st.number_input(
    "Sepal width (cm)", min_value=0.0, max_value=10.0,
    value=3.5, step=0.1, format="%.1f"
)
petal_length = st.number_input(
    "Petal length (cm)", min_value=0.0, max_value=10.0,
    value=1.4, step=0.1, format="%.1f"
)
petal_width = st.number_input(
    "Petal width (cm)", min_value=0.0, max_value=10.0,
    value=0.2, step=0.1, format="%.1f"
)

# Predict button: Streamlit reruns the script on each click, so the
# current input values are used every time
if st.button("Predict"):
    # Same order as the training data
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: **{species}**")

# Model info from train_model.py, shown at the bottom of the page
META_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_meta.json")
with open(META_PATH) as f:
    meta = json.load(f)

st.divider()
st.caption(
    f"Version: {meta['version']}  \n"
    f"Registry version: {meta.get('registered_model', 'IrisModel')} "
    f"v{meta.get('registered_version', '?')}  \n"
    f"Best model: {meta['best_model']}  \n"
    f"MLflow run ID: `{meta['mlflow_run_id']}`  \n"
    f"Accuracy: {meta['metrics']['accuracy']:.3f}  \n"
    "MLflow UI: [http://localhost:5000](http://localhost:5000)"
)
