import os

import mlflow
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Settings and paths
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT_DIR, "iris.data")
APP_DIR = os.path.join(ROOT_DIR, "app")
MODEL_PATH = os.path.join(APP_DIR, "model.joblib")
META_PATH = os.path.join(APP_DIR, "model_meta.json")

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
RANDOM_STATE = 42

# iris.data from https://archive.ics.uci.edu/dataset/53/iris (no header)
FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

# Connect to the MLflow server (it must already be running)
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# Load the data
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"iris.data not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH, header=None, names=FEATURE_NAMES + ["species"])
X = df[FEATURE_NAMES].to_numpy()
# Encode species as numbers: 0 = setosa, 1 = versicolor, 2 = virginica
y = df["species"].map({name: i for i, name in enumerate(CLASS_NAMES)}).to_numpy()

print("=== Dataset exploration ===")
print("Number of samples: ", X.shape[0])
print("Number of features:", X.shape[1])
print("Feature names:     ", FEATURE_NAMES)
print("Class names:       ", CLASS_NAMES)

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp
)

print("\n=== Split ===")
print(f"Train: {len(X_train)}  Validation: {len(X_val)}  Test: {len(X_test)}")

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=None, random_state=RANDOM_STATE
    ),
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=200, random_state=RANDOM_STATE)),
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", CalibratedClassifierCV(
            SVC(C=1.0, kernel="rbf", random_state=RANDOM_STATE), ensemble=False
        )),
    ]),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5)),
    ]),
}

print("Models:", ", ".join(models))

# Training loop with MLflow runs goes below (Person 2)