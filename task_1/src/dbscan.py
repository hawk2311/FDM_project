import numpy as np
import metrics

labels = np.array([]) #labels used to assign datapoint to cluster
core_points = set()
non_core_points = set()
all_neighbors = {}


def initial(data, eps, minpts):
    #Create inital labels and find core points
    global labels, core_points, non_core_points, all_neighbors
    n = data.shape[0] #number of datapoints
    labels = np.full(n, -1, dtype=int) #every datapoint gets a label of -1 (unassigned) at the beginning
    all_neighbors = {i: [] for i in range(n)}

    for i in range(n):
        for j in range(i + 1, n):
            if distance_metric(data[i], data[j]) <= eps:
                #save the neighbors of each point in a dictionary for later use
                all_neighbors[i].append(j)
                all_neighbors[j].append(i)

    for i in range(n):
        if len(all_neighbors[i]) + 1 >= minpts: # +1 to include the point itself
            core_points.add(i)
        else:
            non_core_points.add(i)


def expand_cluster(core_idx, cluster_id):
    neighbors = all_neighbors.get(core_idx, []).copy() #copy the list of neighbors to avoid modifying the original list
    for neighbor in neighbors: #find inital neighbors of the core point and assign them to the current cluster
        if labels[neighbor] == -1: #if the neighbor is unassigned
            labels[neighbor] = cluster_id #assign the neighbor to the current cluster

    #neighbors list acts as a queue to check all neighbors of the core point and their neighbors until there are no more neighbors to check
    while neighbors:
        current_point = neighbors.pop(0)
        if current_point in core_points: # nur Core-Points dürfen das Cluster weiter ausdehnen
            current_neighbors = all_neighbors.get(current_point, [])
            if len(current_neighbors) >= 1: #at least one neighbor found 
                for neighbor in current_neighbors:
                    if labels[neighbor] == -1: #if the neighbor is unassigned
                        labels[neighbor] = cluster_id #assign the neighbor to the current cluster
                        neighbors.append(neighbor) #add the neighbor to the list of neighbors to be checked

    return True


def find_cluster():
    global labels, core_points, non_core_points
    cluster_id = 1
    for core_idx in core_points: 
        if labels[core_idx] == -1: #if the core point is unassigned
            if expand_cluster(core_idx, cluster_id): # nur 2 Argumente übergeben
                cluster_id += 1 #continue to the next cluster id if the current cluster has been expanded

    #after checking all core points, assign non-core points to the cluster of the nearest core point 
    for non_core in non_core_points:
        neighbors = all_neighbors.get(non_core, [])
        if neighbors:  # Check if there are any neighbors
            for neighbor in neighbors:
                if neighbor in core_points:
                    labels[non_core] = labels[neighbor]
                    break
            else:
                labels[non_core] = 0 # If no core neighbor is found, keep it as noise
        else:
            labels[non_core] = 0 # If no neighbors at all, keep it as noise

    return cluster_id  # Return the number of clusters found        


# calculate the centroids of the clusters based on the assigned labels, used for visualization of the clusters in the image
def calculate_centroids(data, cluster_id):
    centroids = np.zeros((cluster_id, data.shape[1]), dtype=float)
    counts = np.zeros(cluster_id, dtype=int)
    for i in range(data.shape[0]):
        c = labels[i]
        if c != -1:
            centroids[c] += data[i]
            counts[c] += 1
    for j in range(cluster_id):
        if counts[j] > 0:
            centroids[j] /= counts[j]

    return centroids


def main(data, eps, minpts, metric):
    data = data.astype(np.float64)  # prevents underflow errors when calculating distances
    distance_metrics = {
            'euclidean': metrics.euclidean,
            'manhattan': metrics.manhattan,
            'maximum': metrics.maximum
        }
         
    global distance_metric
    distance_metric = distance_metrics.get(metric)

    initial(data, eps, minpts)
    cluster_id = find_cluster()
    centroids = calculate_centroids(data, cluster_id)
    
    return labels, centroids


