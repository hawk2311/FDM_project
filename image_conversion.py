from PIL import Image
#import sys

def image_as_vector(name):
    #name = sys.argv[1]
    img = Image.open(name).convert("RGB")

    # Returns a flat list of (R, G, B) tuples
    pixel_vectors = list(img.getdata())

    # Example: [(255, 128, 0), (254, 127, 1), ...]
    return pixel_vectors

# def main():
#     image_as_vector()

# main()