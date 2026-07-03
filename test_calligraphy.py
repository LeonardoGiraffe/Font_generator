import font_creation
import cv2
import numpy as np
import os

files = os.listdir("debug_segmentation")
for f in files:
    if "char_2_" in f:
        print(f"Found: {f}")
        img = cv2.imdecode(np.fromfile(os.path.join("debug_segmentation", f), np.uint8), cv2.IMREAD_GRAYSCALE)
        out = font_creation.make_uniform_thickness(img, use_skeleton=False)
        cv2.imwrite("test_B_calligraphy_out.png", out)
        
        # Test ASCII
        img_res = cv2.resize(out, (40, 40))
        chars = " @"
        for row in img_res:
            print("".join([chars[1 if p < 127 else 0] for p in row]))
        break
