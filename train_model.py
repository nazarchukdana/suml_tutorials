import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT_DIR, "iris.data")
MODEL_PATH = os.path.join(ROOT_DIR, "model.joblib")

# Downloaded from https://archive.ics.uci.edu/dataset/53/iris (file has no header)
FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"iris.data not found at {DATA_PATH}. Download iris.zip from "
        "https://archive.ics.uci.edu/dataset/53/iris and put iris.data "
        "in the project root."
    )

# Step 1 — Load and explore the dataset
df = pd.read_csv(DATA_PATH, header=None, names=FEATURE_NAMES + ["species"])

X = df[FEATURE_NAMES].to_numpy()
# Encode species as numbers: 0 = setosa, 1 = versicolor, 2 = virginica
y = df["species"].map({name: i for i, name in enumerate(CLASS_NAMES)}).to_numpy()

print("=== Step 1: Dataset exploration ===")
print("Number of samples: ", X.shape[0])
print("Number of features: ", X.shape[1])
print("Feature names: ", FEATURE_NAMES)
print("Class names: ", CLASS_NAMES)

print("\nFirst row of X: ", X[0])
print("First value of y: ", y[0], "->", CLASS_NAMES[y[0]])

# Step 2 — Training and test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n=== Step 2: Train/test split ===")
print("Training samples: ", X_train.shape[0])
print("Test samples: ", X_test.shape[0])

# Step 3 — Classifier training (Logistic Regression)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("\n=== Step 3: Model training ===")
print("Classifier: ", type(model).__name__)
print("Learned coefficients shape:", model.coef_.shape)
print("Learned intercepts shape:  ", model.intercept_.shape)

# Step 4 — Make predictions
y_pred = model.predict(X_test)

print("\n=== Step 4: Predictions ===")
print("First 10 test samples (actual vs predicted):")
for actual, predicted in zip(y_test[:10], y_pred[:10]):
    print(f"  Actual: {CLASS_NAMES[actual]:<16} Predicted: {CLASS_NAMES[predicted]}")

# Step 5 — Evaluate the model (accuracy + confusion matrix)
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

correct = (y_test == y_pred).sum()
incorrect = len(y_test) - correct

print("\n=== Step 5: Evaluation ===")
print("Test Accuracy: ", accuracy)
print("\nConfusion Matrix (rows = actual, columns = predicted):")
print("Classes: ", CLASS_NAMES)
print(cm)
print("\nCorrectly classified:   ", correct)
print("Incorrectly classified: ", incorrect)

# Step 6 — Save the trained model
joblib.dump(model, MODEL_PATH)

print("\n=== Step 6: Save the model ===")
if os.path.exists(MODEL_PATH):
    print(f"Model saved to '{MODEL_PATH}'")
else:
    print(f"Error: '{MODEL_PATH}' was not created")

# Step 7 — Load and reuse the model
loaded_model = joblib.load(MODEL_PATH)
loaded_pred = loaded_model.predict(X_test)
loaded_accuracy = accuracy_score(y_test, loaded_pred)

print("\n=== Step 7: Load and reuse the model ===")
print("Original model accuracy: ", accuracy)
print("Loaded model accuracy:   ", loaded_accuracy)
print("Same accuracy:           ", accuracy == loaded_accuracy)
print("Identical predictions:   ", (y_pred == loaded_pred).all())