import cv2
import numpy as np
import os

files = os.listdir("debug_segmentation")
for f in sorted(files):
    if "char_" in f:
        print(f)
