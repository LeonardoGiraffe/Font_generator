import cv2
import numpy as np

img = cv2.imdecode(np.fromfile(r"debug_output\char_2_Р’.png", np.uint8), cv2.IMREAD_COLOR)
if img is not None:
    print("Shape:", img.shape)
    print("Unique values:", len(np.unique(img)))
else:
    print("Image not found")
