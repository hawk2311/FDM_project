from PIL import Image
import numpy as np


def image_as_vector(name):
    img = Image.open(name).convert("RGB")
    arr = np.array(img)
    original_shape = arr.shape  # (height, width, 3), maybe needed for reshaping later
    arr = arr.reshape(-1, 3)  
    return arr, original_shape


# def clusters_to_image(labels, centroids, original_shape, save_path=None):
#     """
#     Erzeugt das segmentierte Bild.
#     Jedes Pixel erhält die Durchschnittsfarbe (Centroid) seines Clusters.
#     """
#     # Jedem Pixel über sein Label den passenden Centroid zuweisen
#     segmented_pixels = centroids[labels]

#     # Werte auf 0-255 begrenzen, in uint8 wandeln und zurück in (Höhe, Breite, 3) formen
#     img_array = np.clip(segmented_pixels, 0, 255).astype(np.uint8).reshape(original_shape)
#     img = Image.fromarray(img_array, mode="RGB")

#     if save_path:
#         img.save(save_path)
#     return img