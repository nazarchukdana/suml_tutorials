import os
import joblib
from sklearn.datasets import load_iris

# Load the trained model

APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.normpath(os.path.join(APP_DIR, "..", "model.joblib"))

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"model.joblib not found at {MODEL_PATH}. "
        "Run train_model.py from the project root first."
    )

model = joblib.load(MODEL_PATH)

# Species names in the same order as the training labels:
# 0 -> setosa, 1 -> versicolor, 2 -> virginica
SPECIES_NAMES = load_iris().target_names


def predict(features):
    """
    Predict the Iris species for one flower.

    features: 4 numbers in the training order:
        [sepal length, sepal width, petal length, petal width] (cm)
    Returns the species name, e.g. "Setosa".
    """
    if len(features) != 4:
        raise ValueError(
            "Expected 4 features: sepal length, sepal width, "
            "petal length, petal width."
        )

    # Outer brackets: a collection of samples (here only one flower).
    # Inner brackets: the 4 measurements of that flower.
    sample = [[float(value) for value in features]]

    # model.predict returns one label per sample -> take the first one
    label = model.predict(sample)[0]

    # Turn the numeric class (0/1/2) into a species name
    species = SPECIES_NAMES[int(label)]

    return species.capitalize()


if __name__ == "__main__":
    # Self-test: one typical flower of each species
    test_flowers = [
        [5.1, 3.5, 1.4, 0.2],  # expected Setosa
        [6.4, 3.2, 4.5, 1.5],  # expected Versicolor
        [6.3, 3.3, 6.0, 2.5],  # expected Virginica
    ]

    for flower in test_flowers:
        print(f"{flower} -> {predict(flower)}")