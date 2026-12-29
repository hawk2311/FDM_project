
import unittest
import numpy as np
import KNNClassifier 


class TestKNNClassifier(unittest.TestCase):
    def setUp(self):
        self.X_train = np.array([
            [0, 0],
            [1, 0],
            [0, 1],
            [10, 10],
            [11, 10],
            [10, 11],
        ])
        self.y_train = np.array([0, 0, 0, 1, 1, 1])

    def test_exact_training_points_k1(self):
        clf = KNNClassifier.KNNClassifier(k=1)
        clf.fit(self.X_train, self.y_train)
        preds = clf.predict(self.X_train)
        np.testing.assert_array_equal(preds, self.y_train)

    def test_clear_clusters_k3(self):
        clf = KNNClassifier.KNNClassifier(k=3)
        clf.fit(self.X_train, self.y_train)

        X_test = np.array([
            [0.5, 0.5],   # eindeutig Cluster 0
            [10.5, 10.5], # eindeutig Cluster 1
            [2, 1],       # näher an Cluster 0
            [8, 9],       # näher an Cluster 1
        ])
        expected = np.array([0, 1, 0, 1])
        preds = clf.predict(X_test)
        np.testing.assert_array_equal(preds, expected)

    def test_majority_vote(self):
        X_train = np.array([
            [0, 0],  # Klasse 0 (am nächsten zu [0.1, 0])
            [1, 0],  # Klasse 1
            [1, 1],  # Klasse 1
        ])
        y_train = np.array([0, 1, 1])

        clf = KNNClassifier.KNNClassifier(k=3)
        clf.fit(X_train, y_train)

        # Obwohl [0, 0] (Klasse 0) am nächsten liegt, gewinnen die 2 Nachbarn der Klasse 1
        preds = clf.predict(np.array([[0.1, 0]]))
        np.testing.assert_array_equal(preds, np.array([1]))

    def test_multiclass(self):
        X_train = np.array([
            [0, 0],
            [10, 0],
            [0, 10],
        ])
        y_train = np.array([0, 1, 2])

        clf = KNNClassifier.KNNClassifier(k=1)
        clf.fit(X_train, y_train)

        X_test = np.array([[1, 0], [9, 1], [1, 9]])
        expected = np.array([0, 1, 2])
        preds = clf.predict(X_test)
        np.testing.assert_array_equal(preds, expected)

    def test_output_format_and_length(self):
        clf = KNNClassifier.KNNClassifier(k=3)
        clf.fit(self.X_train, self.y_train)

        X_test = np.array([[1, 1], [2, 2], [9, 9]])
        preds = clf.predict(X_test)

        self.assertIsInstance(preds, np.ndarray)
        self.assertEqual(len(preds), len(X_test))
        self.assertTrue(np.issubdtype(preds.dtype, np.integer))

    def test_k_larger_than_dataset(self):
        X_train = np.array([[0, 0], [1, 0], [10, 10]])
        y_train = np.array([1, 1, 0])

        clf = KNNClassifier.KNNClassifier(k=10)
        clf.fit(X_train, y_train)

        preds = clf.predict(np.array([[10, 10]]))
        np.testing.assert_array_equal(preds, np.array([1]))


if __name__ == "__main__":
    unittest.main()