import cv2
import os

PATH = os.path.abspath(__file__ + "/..")

def create_map(filename: str):
    image = cv2.imread(filename)
    image.tolist()
    return image