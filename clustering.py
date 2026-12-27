# This is the top level script where you can run the two cluster algorithms

import image_conversion
import kmeans
import numpy as np

#Test run

pixel_data, original_shape = image_conversion.image_as_vector("Giraffa_camelopardalis_head_(Profil).jpg")

# 2. K-Means ausführen (z. B. mit 5 Farben)
kmeans.main(pixel_data, k=4)  

# # 3. Segmentiertes Bild erzeugen und speichern
# image_conversion.clusters_to_image(
#     kmeans.labels,
#     kmeans.centroids,
#     save_path="output_segmented.jpg"
# )

# test = np.array([(1, 2, 6), (2, 3, 7), (1, 4, 8), (10, 23, 24), (22, 30, 31), (17, 25, 26)])

# print("Test data:", test)
# print("Shape:", test.shape)

#TODO: add parser arguments