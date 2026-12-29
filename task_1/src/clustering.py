# This is the top level script where you can run the two cluster algorithms

import image_conversion
import kmeans
import dbscan
import argparse
import numpy as np


#Simple test run
# pixel_data, original_shape = image_conversion.image_as_vector("giraffe.jpeg")
# kmeans.main(pixel_data, k=4, max_iterations=100)  
# image_conversion.image_after_clustering(kmeans.labels, kmeans.centroids, original_shape, "output_kmeans.jpg")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cluster images represented by its vector in the RGB space, using k-means and DBSCAN algorithm.")

    parser.add_argument('-i','--image', type=str, default="./giraffe.jpeg", help='Path to the input image.')
    parser.add_argument('-a','--algorithm', type=str, default='kmeans', help='Clustering algorithm to use (kmeans, dbscan).')
    parser.add_argument('-k','--k', type=int, default=4, help='Number of clusters for k-means.')
    parser.add_argument('-e','--eps', type=float, default=5.0, help='Epsilon parameter for DBSCAN.')
    parser.add_argument('-m','--minpts', type=int, default=30, help='Minimum points parameter for DBSCAN.')
    parser.add_argument('-M','--metric', type=str, default='euclidean', help='Metric to use (euclidean, manhattan, maximum).')
    parser.add_argument('-I','--max_iters', type=int, default=100, help='Maximum iterations for k-means.')
    parser.add_argument('-o','--output_path', type=str, default="./clustered_image.jpg", help='Path to save the clustered image.')
    parser.add_argument('-d','--downsample', type=int, default=15, help='Downsampling factor for the image.')

    args = parser.parse_args()

    pixel_data, shape = image_conversion.image_as_vector(args.image, args.downsample)

    if args.algorithm.lower() == 'kmeans':
        centroids, labels = kmeans.main(pixel_data, args.k, args.max_iters, args.metric)
        image_conversion.image_after_clustering(labels, centroids, shape, args.output_path)
    elif args.algorithm.lower() == 'dbscan':
        labels, centroids = dbscan.main(pixel_data, args.eps, args.minpts, args.metric)
        image_conversion.image_after_clustering(labels, centroids, shape, args.output_path)
    else:
        print("Invalid algorithm choice. Please choose 'kmeans' or 'dbscan'.")

