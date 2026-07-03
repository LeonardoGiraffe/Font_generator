import cv2
import numpy as np

for name, fname in [('б', 'char_34_Р±.png'), ('д', 'char_37_Рґ.png')]:
    img = cv2.imdecode(np.fromfile(f"debug_output/{fname}", np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is not None:
        img = 255 - cv2.resize(img, (512, 512))
        row_sums = np.sum(img > 127, axis=1)
        max_sum = np.max(row_sums)
        print(f"--- {name} ---")
        print(f"Max sum: {max_sum}")
        print("Row sums (every 10th row):")
        for i in range(0, 512, 10):
            print(f"Row {i:3}: {row_sums[i]:3} {'*' * int(row_sums[i] / max_sum * 40)}")
