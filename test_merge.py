import cv2
import numpy as np
from skimage.filters import threshold_sauvola

image_path = r"Z:\_Projects\2026\DIVA\episodes\EXT\EXT_0010\ai\gen\Font\small_theatre_v001.png"
image = cv2.imread(image_path)
target_dim = 1024
h_orig, w_orig = image.shape[:2]
scale = target_dim / max(h_orig, w_orig)
image_resized = cv2.resize(image, (int(w_orig * scale), int(h_orig * scale)))

gray = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
thresh_val = threshold_sauvola(gray, window_size=35)
binary_inv = (gray < thresh_val).astype(np.uint8) * 255

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)

nodes = []
for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] < 5: continue
    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    if w > binary_inv.shape[1] * 0.9: continue
    nodes.append({'box': [x, y, w, h], 'center': centroids[i], 'label_ids': [i], 'assigned': False, 'merged': False, 'orig_id': i})

heights = sorted([n['box'][3] for n in nodes if n['box'][3] > 10])
med_h = np.median(heights) if heights else 20
print("med_h:", med_h)

changed = True
while changed:
    changed = False
    for i in range(len(nodes)):
        if nodes[i]['merged']: continue
        for j in range(i + 1, len(nodes)):
            if nodes[j]['merged']: continue
            
            b1, b2 = nodes[i]['box'], nodes[j]['box']
            dist_v = max(0, b2[1] - (b1[1] + b1[3]), b1[1] - (b2[1] + b2[3]))
            overlap_h = max(0, min(b1[0] + b1[2], b2[0] + b2[2]) - max(b1[0], b2[0]))
            
            if overlap_h > 0 and dist_v < med_h * 2.0:
                if min(b1[3], b2[3]) < med_h * 0.8:
                    print(f"Merging {nodes[i]['orig_id']} and {nodes[j]['orig_id']}")
                    nx = min(b1[0], b2[0]); ny = min(b1[1], b2[1])
                    nw = max(b1[0]+b1[2], b2[0]+b2[2]) - nx
                    nh = max(b1[1]+b1[3], b2[1]+b2[3]) - ny
                    nodes[i]['box'] = [nx, ny, nw, nh]
                    nodes[i]['center'] = (nx + nw/2, ny + nh/2)
                    nodes[i]['label_ids'].extend(nodes[j]['label_ids'])
                    nodes[j]['merged'] = True
                    changed = True; break
        if changed: break

active_nodes = [n for n in nodes if not n['merged']]
print(f"Active nodes: {len(active_nodes)}")
for n in active_nodes:
    if len(n['label_ids']) > 1:
        print(f"Node with multiple labels: {n['label_ids']}, Box: {n['box']}")
