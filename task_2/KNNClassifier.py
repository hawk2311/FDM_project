import metrics
import numpy as np

class KNNClassifier:
    def __init__(self, k):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        predictions = np.full(len(X), 0, dtype=int) #initially set all predictions to 0  
        for i, x in enumerate(X): 
            distances = []
            for j, x_train in enumerate(self.X_train):
                # collect all distances between current x from test set and all datapoints in training set X_train
                distance = metrics.euclidean(np.asarray(x), np.asarray(x_train)) 
                label = self.y_train[j]
                distances.append((label,distance)) # create list of distances with corresponding label from the datapoint
            k_nearest=sorted(distances, key=lambda x: x[1])[:self.k] # find the k-nearest point and keep them in a list
            labels = [k_nearest[i][0] for i in range(len(k_nearest))] # find the labels from before
            predictions[i] = max(labels, key=labels.count) 
           


        return predictions

    