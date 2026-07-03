import cv2
import numpy as np
import os

def print_ascii(filename):
    print(f"--- {filename} ---")
    filepath = os.path.join("debug_segmentation", filename)
    img = cv2.imdecode(np.fromfile(filepath, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Not found")
        return
    img = cv2.resize(img, (40, 40))
    chars = " @"
    for row in img:
        print("".join([chars[1 if p < 127 else 0] for p in row]))

print_ascii("char_39_С‘.png")
print_ascii("char_34_Р±.png")
