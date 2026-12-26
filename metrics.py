import numpy as np
from math import sqrt


def euclidean(p, q):
    #p, q = np.asarray(p), np.asarray(q)
    return sqrt(np.sum((p - q) ** 2))


def manhattan(p, q):
    #p, q = np.asarray(p), np.asarray(q)
    return np.sum(np.abs(p - q))


def maximum(p, q):
    #p, q = np.asarray(p), np.asarray(q)
    return np.max(np.abs(p - q))