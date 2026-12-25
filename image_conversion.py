from PIL import Image
import numpy as np


def image_as_vector(name, as_float=True):
    """Lädt ein Bild und gibt (pixel_vectors, original_shape) zurück."""
    img = Image.open(name).convert("RGB")
    arr = np.asarray(img, dtype=float if as_float else np.uint8)
    original_shape = arr.shape  # (Höhe, Breite, 3)
    return arr.reshape(-1, 3), original_shape


def clusters_to_image(labels, centroids, original_shape, save_path=None):
    """
    Erzeugt das segmentierte Bild.
    Jedes Pixel erhält die Durchschnittsfarbe (Centroid) seines Clusters.
    """
    # Jedem Pixel über sein Label den passenden Centroid zuweisen
    segmented_pixels = centroids[labels]

    # Werte auf 0-255 begrenzen, in uint8 wandeln und zurück in (Höhe, Breite, 3) formen
    img_array = np.clip(segmented_pixels, 0, 255).astype(np.uint8).reshape(original_shape)
    img = Image.fromarray(img_array, mode="RGB")

    if save_path:
        img.save(save_path)
    return img