import json
import os
import tempfile

import joblib
import matplotlib

matplotlib.use("Agg")  # save pictures to files, never open a window
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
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

# Real hyperparameters to log for each model (they differ between models)
PARAM_NAMES = {
    "Random Forest": ["n_estimators", "max_depth", "random_state"],
    "Logistic Regression": ["C", "max_iter", "random_state"],
    "SVM": ["C", "kernel", "random_state"],
    "KNN": ["n_neighbors", "weights"],
}

results = []

print("\n=== Training ===")
for name, model in models.items():
    with mlflow.start_run(run_name=name) as run:
        # Fit only on the train set, evaluate on the validation set
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        # For SVM take params from the SVC inside the calibration wrapper
        clf = model.named_steps["clf"] if isinstance(model, Pipeline) else model
        if isinstance(clf, CalibratedClassifierCV):
            clf = clf.estimator
        all_params = clf.get_params()
        mlflow.log_params({p: all_params[p] for p in PARAM_NAMES[name]})

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_macro": f1_score(y_val, y_pred, average="macro"),
            "precision_macro": precision_score(y_val, y_pred, average="macro"),
            "recall_macro": recall_score(y_val, y_pred, average="macro"),
        }
        try:
            metrics["roc_auc_ovr"] = roc_auc_score(
                y_val,
                model.predict_proba(X_val),
                multi_class="ovr",
                average="macro",
            )
        except (AttributeError, ValueError):
            # Do not log 0: mark the metric as not calculated instead
            mlflow.set_tag("roc_auc", "not_calculated")
        mlflow.log_metrics(metrics)

        mlflow.set_tags({
            "version": PROJECT_VERSION,
            "model_name": name,
            "eval_split": "validation",
        })

        # Artifacts: each model gets its own temporary folder
        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. Confusion matrix picture
            disp = ConfusionMatrixDisplay.from_predictions(
                y_val, y_pred, display_labels=CLASS_NAMES
            )
            disp.ax_.set_title(f"{name}: confusion matrix (validation)")
            plt.savefig(
                os.path.join(tmp_dir, "confusion_matrix.png"), bbox_inches="tight"
            )
            plt.close(disp.figure_)

            # 2. Text report with precision / recall / f1 for each class
            report = classification_report(y_val, y_pred, target_names=CLASS_NAMES)
            with open(os.path.join(tmp_dir, "classification_report.txt"), "w") as f:
                f.write(report)

            # 3. The trained model as a plain joblib file
            joblib.dump(model, os.path.join(tmp_dir, name.replace(" ", "_") + ".joblib"))

            # Upload all three files to this run
            mlflow.log_artifacts(tmp_dir)

        # 4. MLflow model (can be registered later); remember its URI.
        #    cloudpickle: we trained this model ourselves, so we trust it
        #    (the default "skops" format refuses Random Forest trees)
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train[:1],
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

        # Keep everything needed to choose the winner later
        results.append({
            "name": name,
            "model": model,
            "metrics": metrics,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
        })

        print(f"{name}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

# Choose the winner: the highest F1-macro on the validation set
best = max(results, key=lambda r: r["metrics"]["f1_macro"])

print("\n=== Best model ===")
print(f"{best['name']}: f1_macro={best['metrics']['f1_macro']:.3f}")

# Register only the winner; each run adds a new version (1, 2, 3, ...)
registered = mlflow.register_model(best["model_uri"], REGISTERED_MODEL_NAME)
print(f"Registered {REGISTERED_MODEL_NAME} version {registered.version}")

# Save the winner for the app
joblib.dump(best["model"], MODEL_PATH)

meta = {
    "best_model": best["name"],
    "metrics": {
        "accuracy": float(best["metrics"]["accuracy"]),
        "f1_macro": float(best["metrics"]["f1_macro"]),
    },
    "mlflow_run_id": best["run_id"],
    "registered_model": REGISTERED_MODEL_NAME,
    "registered_version": int(registered.version),
    "version": PROJECT_VERSION,
}
with open(META_PATH, "w") as f:
    json.dump(meta, f, indent=2)

print(f"Saved model to {MODEL_PATH}")
print(f"Saved metadata to {META_PATH}")

# Check: load the saved model and make one prediction
loaded_model = joblib.load(MODEL_PATH)
sample = [[5.1, 3.5, 1.4, 0.2]]
label = int(loaded_model.predict(sample)[0])
print(f"Check prediction for {sample[0]} -> {CLASS_NAMES[label]}")