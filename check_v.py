import cv2
import numpy as np
import os

img_v = cv2.imdecode(np.fromfile("debug_segmentation/char_2_Р’.png", np.uint8), cv2.IMREAD_GRAYSCALE)
vn, _, vs, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(img_v))
print("В components:")
for i in range(1, vn):
    print(f"Comp {i}: {vs[i]}")

img_j = cv2.imdecode(np.fromfile("debug_segmentation/char_10_Р™.png", np.uint8), cv2.IMREAD_GRAYSCALE)
jn, _, js, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(img_j))
print("\nЙ components:")
for i in range(1, jn):
    print(f"Comp {i}: {js[i]}")

# Also let's check what 'Й' (char_10) looks like
print("\nASCII for Й:")
img_j_res = cv2.resize(img_j, (40, 40))
chars = " @"
for row in img_j_res:
    print("".join([chars[1 if p < 127 else 0] for p in row]))
