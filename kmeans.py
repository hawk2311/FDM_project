import image_conversion
import metrics
import random

centroids = []
new_centroids = []

def inital(data, k):
    for i in range(k):
        val = random.choice(data)
        centroids.append(val)


# def assign():
#     print()

# def calc_centroids():
#     print()


def main(data, k):
    inital(data, k)

main([], 1)