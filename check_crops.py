import cv2
import numpy as np
import os

files = ["char_0_Рђ.png", "char_1_Р‘.png", "char_2_Р’.png", "char_40_Р¶.png"]
for f in files:
    filepath = os.path.join("debug_segmentation", f)
    if os.path.exists(filepath):
        img = cv2.imdecode(np.fromfile(filepath, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = cv2.resize(img, (40, 40))
            chars = " @"
            print(f"\n--- {f} ---")
            for row in img:
                print("".join([chars[1 if p < 127 else 0] for p in row]))
