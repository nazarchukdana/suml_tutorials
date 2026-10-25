import os
import joblib

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.normpath(os.path.join(APP_DIR, "..", "model.joblib"))

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"model.joblib not found at {MODEL_PATH}. "
        "Run train_model.py from the project root first."
    )

model = joblib.load(MODEL_PATH)

# Same order as CLASS_NAMES in train_model.py: 0, 1, 2
SPECIES_NAMES = ["Setosa", "Versicolor", "Virginica"]


def predict(features):
    """features: [sepal length, sepal width, petal length, petal width] in cm."""
    if len(features) != 4:
        raise ValueError(
            "Expected 4 features: sepal length, sepal width, "
            "petal length, petal width."
        )

    # Outer list = collection of samples, inner list = one flower's 4 measurements
    sample = [[float(value) for value in features]]
    label = model.predict(sample)[0]

    return SPECIES_NAMES[int(label)]


if __name__ == "__main__":
    test_flowers = [
        [5.1, 3.5, 1.4, 0.2],  # Setosa
        [6.4, 3.2, 4.5, 1.5],  # Versicolor
        [6.3, 3.3, 6.0, 2.5],  # Virginica
    ]

    for flower in test_flowers:
        print(f"{flower} -> {predict(flower)}")