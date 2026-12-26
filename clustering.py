# import image_conversion
# import kmeans

# # add parser values
# #call cluster algorithms

# vector_list = image_conversion.image_as_vector("giraffe.jpeg") #übertragen an top level entity

# def main():
#     #kmeans.kmeans(vector_list, 30)
#     print(vector_list)

# if __name__ == '__main__':
#     main()

import image_conversion
import kmeans

# 1. Bild laden (liefert Pixel-Vektoren und Original-Dimensionen)
pixel_data = image_conversion.image_as_vector("Giraffa_camelopardalis_head_(Profil).jpg")

# 2. K-Means ausführen (z. B. mit 5 Farben)
kmeans.main(pixel_data, k=40)

# 3. Segmentiertes Bild erzeugen und speichern
image_conversion.clusters_to_image(
    kmeans.labels,
    kmeans.centroids,
    original_shape,
    save_path="output_segmented.jpg"
)