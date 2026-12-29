import numpy as np
import metrics

prev_centroids = np.array([])
centroids = np.array([])
labels = np.array([]) #labels used to assign datapoint to cluster

def initial(data, k):
    global centroids, prev_centroids, labels
    indices = np.random.choice(len(data), size=k, replace=False) #choose random indices for the initial centroids
    centroids = data[indices] #get datapoints at those indices as initial centroids
    prev_centroids = np.empty(0)
    labels = np.full(len(data), -1, dtype=int)


def assign(data):
    global labels
    labels = np.array([np.argmin([distance_metric(point, centroid) for centroid in centroids]) for point in data]) #give datapoint the label of the closest centroid

def calculate_centroids(data):
    global centroids, prev_centroids
    prev_centroids = centroids.copy() #save previous centroids to check for convergence
    centroids = np.array([data[labels == i].mean(axis=0) for i in range(len(centroids))]) #calculate new centroids as the mean of all datapoints assigned to each cluster

def main(data, k, max_iterations, metric):

    distance_metrics = {
                'euclidean': metrics.euclidean,
                'manhattan': metrics.manhattan,
                'maximum': metrics.maximum
            }
             
    global distance_metric
    distance_metric = distance_metrics.get(metric)

    initial(data, k)
    for _ in range(max_iterations):
        assign(data)
        calculate_centroids(data)
        if np.array_equal(centroids, prev_centroids):
            break

    #For testing
    # print("Final centroids:", centroids)
    # print("Final labels:", labels)

    return centroids, labels
    

#main(np.array([(1, 2, 6), (2, 3, 7), (1, 4, 8), (10, 23, 24), (22, 30, 31), (17, 25, 26)]), 3, max_iterations=10)

