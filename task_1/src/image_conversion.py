from PIL import Image
import numpy as np


def image_as_vector(name, downsample):
    img = Image.open(name).convert("RGB")
    arr = np.array(img)
    arr = arr[::downsample, ::downsample, :] #downsampling, reason is that the image is too big for the algorithms to handle in a reasonable time
    shape = arr.shape  # (height, width, 3), 3 because of RGB channels
    #print(shape)
    arr = arr.reshape(-1, 3)  
    return arr, shape


def image_after_clustering(labels, centroids, original_shape, save_path):
    new_pixels = np.zeros((labels.shape[0], 3), dtype=np.uint8) # Create an empty array to hold the new pixel values
    for i in range(len(labels)): # Assign each pixel the color of its cluster's centroid
        new_pixels[i] = centroids[labels[i]]
    new_pixels = new_pixels.reshape(original_shape) # Reshape the array back to the original image shape
    new_img = Image.fromarray(new_pixels) # Create a new image from the array and save it
    new_img.save(save_path)

