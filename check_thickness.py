import cv2
import numpy as np

img = cv2.imdecode(np.fromfile(r"D:\_Neural Tools\HandFonted_main_002\debug_output\char_2_Р’.png", np.uint8), cv2.IMREAD_GRAYSCALE)
if img is not None:
    img = cv2.resize(img, (60, 60))
    chars = " @"
    for row in img:
        print("".join([chars[1 if p < 127 else 0] for p in row]))
else:
    print("Image not found")
