import os
import cv2
import numpy as np

files = sorted([f for f in os.listdir("debug_segmentation") if f.startswith("char_")])
for f in files:
    img = cv2.imread(os.path.join("debug_segmentation", f), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        print(f"{f}: shape={img.shape}")
