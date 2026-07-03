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
    nodes.append({'box': [x, y, w, h], 'center': centroids[i], 'label_ids': [i], 'assigned': False, 'merged': False, 'id': i})

heights = sorted([n['box'][3] for n in nodes if n['box'][3] > 10])
med_h = np.median(heights) if heights else 20
active_nodes = [n for n in nodes if not n['merged']]

lines = []
h_proj = np.sum(binary_inv > 0, axis=1)
thresh = np.mean(h_proj) * 0.1
in_line = False; start_y = 0
for y, val in enumerate(h_proj):
    if val > thresh and not in_line:
        start_y = y; in_line = True
    elif val <= thresh and in_line:
        if y - start_y > 10:
            y_min, y_max = start_y, y
            line_nodes = []
            for n in active_nodes:
                if n['assigned']: continue
                cy = n['center'][1]
                if y_min - med_h*0.2 <= cy <= y_max + med_h*0.2:
                    n['assigned'] = True
                    line_nodes.append(n)
            if line_nodes: lines.append({'nodes': line_nodes, 'y_center': (y_min+y_max)/2, 'id': len(lines)})
        in_line = False
if in_line:
    y_min, y_max = start_y, binary_inv.shape[0]
    line_nodes = []
    for n in active_nodes:
        if n['assigned']: continue
        cy = n['center'][1]
        if y_min - med_h*0.2 <= cy <= y_max + med_h*0.2:
            n['assigned'] = True
            line_nodes.append(n)
    if line_nodes: lines.append({'nodes': line_nodes, 'y_center': (y_min+y_max)/2, 'id': len(lines)})

unassigned_nodes = [n for n in active_nodes if not n['assigned']]
for un in unassigned_nodes:
    best_line = None
    min_dist = med_h * 2.0
    for line in lines:
        for ln in line['nodes']:
            nx1, nx2 = un['box'][0], un['box'][0] + un['box'][2]
            cx1, cx2 = ln['box'][0], ln['box'][0] + ln['box'][2]
            dist_h = max(0, cx1 - nx2, nx1 - cx2)
            if dist_h < med_h * 0.8:
                ny1, ny2 = un['box'][1], un['box'][1] + un['box'][3]
                cy1, cy2 = ln['box'][1], ln['box'][1] + ln['box'][3]
                dist_v = max(0, cy1 - ny2, ny1 - cy2)
                
                if ny1 > cy2 - med_h * 0.2:
                    dist_v += med_h * 2.0
                    
                if dist_v < min_dist:
                    min_dist = dist_v
                    best_line = line
    if best_line:
        un['assigned'] = True
        best_line['nodes'].append(un)
        print(f"Node {un['id']} assigned to Line {best_line['id']}")

for line in lines:
    for n in line['nodes']:
        if n['id'] in [5, 11, 14]:
            print(f"Node {n['id']} is in Line {line['id']}")

for line in lines:
    line_nodes = line['nodes']
    for i in range(len(line_nodes)):
        for j in range(i + 1, len(line_nodes)):
            n1 = line_nodes[i]
            n2 = line_nodes[j]
            if 11 in [n1['id'], n2['id']] and (14 in [n1['id'], n2['id']] or 5 in [n1['id'], n2['id']]):
                b1, b2 = n1['box'], n2['box']
                dist_h = max(0, b2[0] - (b1[0] + b1[2]), b1[0] - (b2[0] + b2[2]))
                dist_v = max(0, b2[1] - (b1[1] + b1[3]), b1[1] - (b2[1] + b2[3]))
                overlap_h = max(0, min(b1[0] + b1[2], b2[0] + b2[2]) - max(b1[0], b2[0]))
                overlap_v = max(0, min(b1[1] + b1[3], b2[1] + b2[3]) - max(b1[1], b2[1]))
                print(f"Checking {n1['id']} and {n2['id']}: dist_h={dist_h}, dist_v={dist_v}, overlap_h={overlap_h}, overlap_v={overlap_v}")
