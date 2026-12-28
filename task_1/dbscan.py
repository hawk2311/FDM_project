from collections import deque
import numpy as np
import metrics

labels = np.array([]) #labels used to assign datapoint to cluster
core_points = []      #speichert jetzt Indizes statt Koordinaten
non_core_points = []  #speichert jetzt Indizes statt Koordinaten
neighbors_map = {}    #zwischenspeicher für bereits gefundene Nachbarn


def initial(data, eps, minpts):
    #Create initial labels and find core points
    global labels, core_points, non_core_points, neighbors_map
    labels = np.full(len(data), -1, dtype=int) #every datapoint gets a label of -1 (unassigned)
    core_points = []
    non_core_points = []
    neighbors_map = {}

    #create a list of core point indices and add all others to non_core_points
    for i, point in enumerate(data):
        neighbors = []
        for j, other_point in enumerate(data):
            if metrics.manhattan(point, other_point) <= eps:
                neighbors.append(j)
        
        if len(neighbors) >= minpts:
            core_points.append(i)
            neighbors_map[i] = neighbors #Nachbarn direkt für später speichern
        else:
            non_core_points.append(i)
    

def find_neighbors(point_idx):
    #liest die in initial() bereits berechneten Nachbarn einfach aus
    return [n for n in neighbors_map[point_idx] if n in core_set]


def expand_cluster(core_idx, cluster_id):
    #deque statt list für schnelles popleft() in O(1)
    neighbors = deque(find_neighbors(core_idx))
    
    #find initial neighbors of the core point and assign them to the current cluster
    for neighbor_idx in neighbors:
        if labels[neighbor_idx] == -1: #if the neighbor is unassigned
            labels[neighbor_idx] = cluster_id

    #neighbors deque acts as a queue to check all neighbors and their neighbors
    while neighbors:
        current_idx = neighbors.popleft()
        current_neighbors = find_neighbors(current_idx)
        for neighbor_idx in current_neighbors:
            if labels[neighbor_idx] == -1: #if the neighbor is unassigned
                labels[neighbor_idx] = cluster_id
                neighbors.append(neighbor_idx)

    return True


def find_cluster(data, eps):
    global labels, core_points, non_core_points, core_set
    core_set = set(core_points) #für O(1)-Abfragen in find_neighbors
    cluster_id = 1
    
    for core_idx in core_points: 
        if labels[core_idx] == -1: #if the core point is unassigned
            if expand_cluster(core_idx, cluster_id):
                cluster_id += 1

    #after checking all core points, assign non-core points to the cluster of a reachable core point
    for non_core_idx in non_core_points:
        assigned = False
        for core_idx in core_points:
            if metrics.manhattan(data[non_core_idx], data[core_idx]) <= eps:
                labels[non_core_idx] = labels[core_idx]
                assigned = True
                break
        if not assigned:
            labels[non_core_idx] = 0 #Noise, erst setzen wenn wirklich keiner gepasst hat
            

def main(data, eps, minpts):
    initial(data, eps, minpts)
    find_cluster(data, eps)

    #For Debugging
    #print("Core Points:", data[core_points])
    #print("Non-Core Points:", data[non_core_points])
    #print("------------------------")
    #for i, point in enumerate(data):
    #    print("Point:", point, "Label:", labels[i])
    
    return labels