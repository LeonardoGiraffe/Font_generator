import cv2
import numpy as np

def get_body_metrics(img_bin, threshold_ratio=0.15):
    row_sums = np.sum(img_bin > 0, axis=1)
    if not np.any(row_sums): return img_bin.shape[0], 0
    nz = np.where(row_sums > 0)[0]
    full_h = nz[-1] - nz[0] + 1
    max_sum = np.max(row_sums)
    body_indices = np.where(row_sums > max_sum * threshold_ratio)[0]
    if len(body_indices) > full_h * 0.4:
        return (body_indices[-1] - body_indices[0] + 1), body_indices[0]
    return full_h, nz[0]

for name, fname in [('б', 'char_34_Р±.png'), ('в', 'char_35_РІ.png'), ('д', 'char_37_Рґ.png'), ('В', 'char_2_Р’.png')]:
    try:
        img = cv2.imdecode(np.fromfile(f"debug_output/{fname}", np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            img = 255 - cv2.resize(img, (512, 512))
            bh, bt = get_body_metrics(img, 0.3)
            print(f"{name}: Total 512, Body Height {bh}, Top {bt}, Bottom {bt+bh}")
    except Exception as e:
        print(e)
