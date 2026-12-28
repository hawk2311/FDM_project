import numpy as np
from math import sqrt


def euclidean(p, q):
    return sqrt(np.sum((p - q) ** 2))


def manhattan(p, q):
    return np.sum(np.abs(p - q))


def maximum(p, q):
    return np.max(np.abs(p - q))

