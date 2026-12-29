import numpy as np
import metrics

labels = np.array([]) #labels used to assign datapoint to cluster
core_points = set()
non_core_points = set()
all_neighbors = {}


def initial(data, eps, minpts):
    #Create inital labels and find core points
    global labels, core_points, non_core_points
    labels = np.full(len(data), -1, dtype=int) #every datapoint gets a label of -1 (unassigned) at the beginning

    for i in range(data.shape[0]):
        neighbors = []
        for j in range(data.shape[0]):
            if i != j and distance_metric(data[i], data[j]) <= eps:
                neighbors.append(j)
        if len(neighbors) + 1 >= minpts: # +1 to include the point itself
            core_points.add(i)    
            all_neighbors[i] = neighbors
        else:
            non_core_points.add(i)
            all_neighbors[i] = neighbors




def expand_cluster(core_idx, cluster_id):
    neighbors = all_neighbors.get(core_idx, [])
    #find inital neighbors of the core point and assign them to the current cluster
    for neighbor in neighbors:
        if labels[neighbor] == -1: #if the neighbor is unassigned
            labels[neighbor] = cluster_id #assign the neighbor to the current cluster

    #neighbors list acts as a queue to check all neighbors of the core point and their neighbors until there are no more neighbors to check
    while neighbors:
        current_point = neighbors.pop(0)
        current_neighbors = all_neighbors.get(current_point, [])
        if len(current_neighbors) >= 1: #at least one neighbor found 
            for neighbor in current_neighbors:
                if labels[neighbor] == -1: #if the neighbor is unassigned
                    labels[neighbor] = cluster_id #assign the neighbor to the current cluster
                    neighbors.append(neighbor) #add the neighbor to the list of neighbors to be checked

    return True

def find_cluster(data, eps):
    global labels, core_points, non_core_points
    cluster_id = 1
    for core_idx in core_points: 
        if labels[core_idx] == -1: #if the core point is unassigned
            if expand_cluster(core_idx, cluster_id, data, eps):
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

    distance_metrics = {
            'euclidean': metrics.euclidean,
            'manhattan': metrics.manhattan,
            'maximum': metrics.maximum
        }
         
    global distance_metric
    distance_metric = distance_metrics.get(metric)

    initial(data, eps, minpts)
    cluster_id =find_cluster(data, eps)
    centroids = calculate_centroids(data, cluster_id)  # Example: Calculate centroid for cluster_id 1

    
    #print(labels)
    # print("---------------------------")
    # print(core_points)
    # print("---------------------------")
    # print(non_core_points) 
    # print(all_neighbors)


    #For Debugging
    #print("Core Points:", np.asarray(core_points))
    # print("Non-Core Points:", np.asarray(non_core_points))
    # print("------------------------")
    # for point in data:
    #     print("Point:", point, "Label:", labels[np.where((data == point).all(axis=1))[0][0]])
    
    return labels, centroids

#main(np.array([(1,1),(1,2),(1,3),(1.5,1.5),(2,1),(2,2),(3,1.5),(3,2),(10,5),(10,6),(10.5,5),(11,6),(10.5,7),(11.5,5),(2,10),(5,5)]), eps=2, minpts=5)