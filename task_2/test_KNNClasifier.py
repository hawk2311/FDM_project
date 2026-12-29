import KNNClassifier

def test_knn_classifier():
    # Create a simple dataset
    X_train = [[1, 2], [2, 3], [3, 4], [5, 6]]
    y_train = [0, 0, 1, 1]
    X_test = [[1, 2], [4, 5]]

    # Initialize and fit the KNN classifier
    knn = KNNClassifier.KNNClassifier(k=3)
    knn.fit(X_train, y_train)

    # Make predictions
    predictions = knn.predict(X_test)

    # Assert the predictions are as expected
    #assert predictions.tolist() == [0, 1], f"Expected [0, 1] but got {predictions.tolist()}"

    print("Predictions:", predictions.tolist())

test_knn_classifier()