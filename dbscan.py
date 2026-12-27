import numpy as np
import metrics

labels = np.array([])
core_points = np.array([]) #labels used to assign datapoint to cluster

# def initial(data):
#     global labels
#     labels = np.full(len(data), -1, dtype=int) #every datapoint gets a label of -1 (unassigned) at the beginning
#     index = np.random.choice(len(data), size=1, replace=False)
#     start = data[index]
#     return start


def initial(data, eps, minpts):
    global labels, core_points
    labels = np.full(len(data), -1, dtype=int) #every datapoint gets a label of -1 (unassigned) at the beginning

    #create a list of core points 
    for point in data:
        neighbors = []
        for other_point in data:
            if metrics.euclidean(point, other_point) < eps:
                neighbors.append(other_point)
                print("Neighbors of point", point, ":", neighbors)
        if len(neighbors) >= minpts:
            #Not working
            core_points = np.append(core_points, point)
    
    print("Initial labels:", core_points)


def main(data, eps, minpts):
    initial(data, eps, minpts)

main(np.array([(1,2),(1,3),(2,2),(2,3),(3,4),(1,1),(20,24),(19,30),(21,25)]), 3, 1)