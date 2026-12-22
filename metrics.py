import math

def euclidean(p, q):
    val = 0
    for i in range(0, len(p)):
        val = val + pow((p[i]-q[i]),2)

    return math.sqrt(val)


def manhatten(p, q):
    val = 0
    for i in range(0, len(p)):
        val = val + abs(p[i]-q[i])
    
    return val

def maximum(p, q):
    x = [abs(p[i]-q[i]) for i in range(0, len(p))]
    return max(x)

