import metrics
import random

centroids = []
prev_centroids = []
clusters = []

def inital(data, k):
    for i in range(k):
        val = random.choice(data)
        centroids.append(val)
        clusters.append([])

def check_dist_to_centr(point):
    dist = []
    for centr in centroids:
        dist.append(metrics.euclidean(point, centr))
    return dist

def assign(data):
    for point in data:
        dist = check_dist_to_centr(point)
        nearest = min(dist)
        index = dist.index(nearest)
        for cluster_index, cluster in enumerate(clusters):
            if cluster_index != index:
                while point in cluster:
                    cluster.remove(point)
        if point not in clusters[index]:
            clusters[index].append(point)

def calc_new_centr(cluster):
    if cluster == []:
        return
    s = 0
    cent = []
    for i in range(len(cluster[0])):
        for j in range(len(cluster)):
            s = s + cluster[j][i]
        cent.append(s/len(cluster))
        s=0
    centroids.append(cent)




def calc_centroids():
    prev_centroids[:] = centroids
    centroids.clear()
    for cluster in clusters:
        calc_new_centr(cluster)

def main(data, k):
    inital(data, k)
    while(prev_centroids != centroids):
        assign(data)
        calc_centroids()
    print(clusters)
    


#main([(1,2),(2,3),(1,4),(10,23),(22,30),(17,25)], 2)