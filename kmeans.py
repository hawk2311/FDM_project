import numpy as np
import metrics

centroids = np.array([])
prev_centroids = np.array([])
clusters = []


def inital(data, k):
    global centroids, prev_centroids, clusters
    data = np.asarray(data, dtype=float)

    # k zufällige, eindeutige Indizes als Start-Centroide wählen
    indices = np.random.choice(len(data), size=k, replace=False)
    centroids = data[indices].copy()
    prev_centroids = np.zeros_like(centroids)
    clusters = [np.empty((0, data.shape[1])) for _ in range(k)]


def check_dist_to_centr(point):
    # Berechnet die Distanz eines Punktes zu allen Centroiden auf einmal
    return metrics.euclidean(point, centroids)


labels = np.array([], dtype=int)

def assign(data):
    global clusters, labels
    data = np.asarray(data, dtype=float)

    new_clusters = [[] for _ in range(len(centroids))]
    new_labels = np.empty(len(data), dtype=int)

    for i, point in enumerate(data):
        dist = check_dist_to_centr(point)
        index = np.argmin(dist)
        new_clusters[index].append(point)
        new_labels[i] = index

    labels = new_labels
    clusters = [
        np.array(c) if len(c) > 0 else np.empty((0, data.shape[1]))
        for c in new_clusters
    ]


def calc_new_centr(cluster, old_centr):
    if len(cluster) == 0:
        return old_centr
    # Mittelwert spaltenweise (axis=0) mit NumPy statt Doppelschleife
    return np.mean(cluster, axis=0)


def calc_centroids():
    global prev_centroids, centroids
    prev_centroids = centroids.copy()
    centroids = np.array([
        calc_new_centr(cluster, prev_centroids[i])
        for i, cluster in enumerate(clusters)
    ])


def main(data, k):
    data = np.asarray(data, dtype=float)
    inital(data, k)

    # Bei NumPy-Arrays prüft man Gleichheit mit np.array_equal / np.allclose
    while not np.allclose(prev_centroids, centroids):
        assign(data)
        calc_centroids()

    print(clusters)


main([(1, 2), (2, 3), (1, 4), (10, 23), (22, 30), (17, 25)], 2)