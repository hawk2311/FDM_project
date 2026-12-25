import numpy as np


def euclidean(p, q):
    p, q = np.asarray(p), np.asarray(q)
    return np.linalg.norm(p - q, axis=-1)


def manhattan(p, q):
    p, q = np.asarray(p), np.asarray(q)
    return np.sum(np.abs(p - q), axis=-1)


def maximum(p, q):
    p, q = np.asarray(p), np.asarray(q)
    return np.max(np.abs(p - q), axis=-1)