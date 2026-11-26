from predict import predict

VALID_SPECIES = {"Setosa", "Versicolor", "Virginica"}


def test_prediction_returns_valid_class():
    # sepal length, sepal width, petal length, petal width (cm)
    features = [5.1, 3.5, 1.4, 0.2]

    result = predict(features)

    assert result in VALID_SPECIES