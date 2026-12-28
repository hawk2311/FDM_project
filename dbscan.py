import numpy as np
import metrics

labels = np.array([]) #labels used to assign datapoint to cluster
core_points = [] 
non_core_points = []


def initial(data, eps, minpts):
    #Create inital labels and find core points
    global labels, core_points, non_core_points
    labels = np.full(len(data), -1, dtype=int) #every datapoint gets a label of -1 (unassigned) at the beginning

    #create a list of core points and add all other in list on non core points
    for point in data:
        neighbors = []
        for other_point in data:
            if metrics.manhattan(point, other_point) <= eps:
                neighbors.append(other_point)
        if len(neighbors) >= minpts:
            core_points.append(point)
        else:
            non_core_points.append(point)
    

def find_neighbors(point, eps):
    #simple function to find all neighbors of a point within eps distance
    neighbors = []
    for other_point in core_points:
        if metrics.manhattan(point, other_point) <= eps:
            neighbors.append(other_point)
    return neighbors

def expand_cluster(core, cluster_id, data, eps):
    neighbors = find_neighbors(core, eps)
    #find inital neighbors of the core point and assign them to the current cluster
    for neighbor in neighbors:
        if labels[np.where((data == neighbor).all(axis=1))[0][0]] == -1: #if the neighbor is unassigned
            labels[np.where((data == neighbor).all(axis=1))[0][0]] = cluster_id #assign the neighbor to the current cluster

    #neighbors list acts as a queue to check all neighbors of the core point and their neighbors until there are no more neighbors to check
    while neighbors:
        current_point = neighbors.pop(0)
        current_neighbors = find_neighbors(current_point, eps)
        if len(current_neighbors) >= 1: #at least one neighbor found 
            for neighbor in current_neighbors:
                if labels[np.where((data == neighbor).all(axis=1))[0][0]] == -1: #if the neighbor is unassigned
                    labels[np.where((data == neighbor).all(axis=1))[0][0]] = cluster_id #assign the neighbor to the current cluster
                    neighbors.append(neighbor) #add the neighbor to the list of neighbors to be checked

    return True

def find_cluster(data, eps):
    global labels, core_points, non_core_points
    cluster_id = 1
    for core in core_points: 
        if labels[np.where((data == core).all(axis=1))[0][0]] == -1: #if the core point is unassigned
            if expand_cluster(core, cluster_id, data, eps):
                cluster_id += 1 #continue to the next cluster id if the current cluster has been expanded

    #after checking all core points, assign non-core points to the cluster of the nearest core point 
    for non_core in non_core_points:
        for core in core_points:
            if metrics.manhattan(non_core, core) <= eps:
                labels[np.where((data == non_core).all(axis=1))[0][0]] = labels[np.where((data == core).all(axis=1))[0][0]] #assign the non-core point to the cluster of the core point
                break
            else:
                labels[np.where((data == non_core).all(axis=1))[0][0]] = 0 #assign the non-core point to noise if it is not within eps of any core point
            

def main(data, eps, minpts):
    initial(data, eps, minpts)
    find_cluster(data, eps)

    #For Debugging
    #print("Core Points:", np.asarray(core_points))
    # print("Non-Core Points:", np.asarray(non_core_points))
    # print("------------------------")
    # for point in data:
    #     print("Point:", point, "Label:", labels[np.where((data == point).all(axis=1))[0][0]])
    
    return labels

#main(np.array([(1,1),(1,2),(1,3),(1.5,1.5),(2,1),(2,2),(3,1.5),(3,2),(10,5),(10,6),(10.5,5),(11,6),(10.5,7),(11.5,5),(2,10),(5,5)]), eps=2, minpts=5)
