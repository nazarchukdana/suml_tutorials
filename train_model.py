from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# ============================================================
# Step 1 — Load and explore the dataset
# ============================================================
iris = load_iris()

X = iris.data
y = iris.target

print("=== Step 1: Dataset exploration ===")
print("Number of samples: ", X.shape[0])
print("Number of features: ", X.shape[1])
print("Feature names: ", iris.feature_names)
print("Class names: ", iris.target_names.tolist())

print("\nFirst row of X: ", X[0])
print("First value of y: ", y[0], "->", iris.target_names[y[0]])

# ============================================================
# Step 2 - training and test sets (80/20)
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n=== Step 2: Train/test split ===")
print("Training samples: ", X_train.shape[0])
print("Test samples: ", X_test.shape[0])

# ============================================================
# Step 3 — classifier training (Logistic Regression)
# ============================================================
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("\n=== Step 3: Model training ===")
print("Classifier: ", type(model).__name__)
print("Learned coefficients shape:", model.coef_.shape)
print("Learned intercepts shape:  ", model.intercept_.shape)
