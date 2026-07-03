import cv2
import numpy as np
from skimage.filters import threshold_sauvola
import os

def debug_line_components(image_path, target_dim=1024, sauvola_window=35):
    image = cv2.imread(image_path)
    if image is None:
        print("Failed to load image")
        return

    h_orig, w_orig = image.shape[:2]
    scale = target_dim / max(h_orig, w_orig)
    image_resized = cv2.resize(image, (int(w_orig * scale), int(h_orig * scale)))

    gray = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
    thresh_val = threshold_sauvola(gray, window_size=sauvola_window)
    binary_inv = (gray < thresh_val).astype(np.uint8) * 255

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)
    
    nodes = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 5: continue
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if w > binary_inv.shape[1] * 0.9: continue 
        nodes.append({'id': i, 'box': [x, y, w, h], 'center': centroids[i], 'assigned': False, 'label_ids': [i]})

    heights = sorted([n['box'][3] for n in nodes if n['box'][3] > 10])
    med_h = np.median(heights) if heights else 20
    print(f"Median height (med_h): {med_h}")

    # Simplified line assignment based on horizontal projection (simple mode)
    h_proj = np.sum(binary_inv > 0, axis=1)
    thresh = np.mean(h_proj) * 0.1
    in_line = False; start_y = 0
    lines = []
    for y, val in enumerate(h_proj):
        if val > thresh and not in_line:
            start_y = y; in_line = True
        elif val <= thresh and in_line:
            if y - start_y > 10:
                y_min, y_max = start_y, y
                line_nodes = []
                for n in nodes:
                    if n['assigned']: continue
                    cy = n['center'][1]
                    if y_min - med_h*0.1 <= cy <= y_max + med_h*0.1:
                        n['assigned'] = True
                        line_nodes.append(n)
                if line_nodes:
                    lines.append({'nodes': line_nodes, 'y_center': (y_min+y_max)/2, 'bounds': (y_min, y_max)})
            in_line = False
            
    if in_line:
        y_min, y_max = start_y, binary_inv.shape[0]
        line_nodes = []
        for n in nodes:
            if n['assigned']: continue
            cy = n['center'][1]
            if y_min - med_h*0.1 <= cy <= y_max + med_h*0.1:
                n['assigned'] = True
                line_nodes.append(n)
        if line_nodes:
            lines.append({'nodes': line_nodes, 'y_center': (y_min+y_max)/2, 'bounds': (y_min, y_max)})

    lines.sort(key=lambda l: l['y_center'])

    # Assign diacritics
    unassigned_nodes = [n for n in nodes if not n['assigned']]
    for un in unassigned_nodes:
        best_line = None
        min_dist = med_h * 1.5
        for line in lines:
            for ln in line['nodes']:
                nx1, nx2 = un['box'][0], un['box'][0] + un['box'][2]
                cx1, cx2 = ln['box'][0], ln['box'][0] + ln['box'][2]
                dist_h = max(0, cx1 - nx2, nx1 - cx2)
                if dist_h < med_h * 0.3:
                    ny1, ny2 = un['box'][1], un['box'][1] + un['box'][3]
                    cy1, cy2 = ln['box'][1], ln['box'][1] + ln['box'][3]
                    dist_v = max(0, cy1 - ny2, ny1 - cy2)
                    if dist_v < min_dist:
                        min_dist = dist_v
                        best_line = line
        if best_line:
            un['assigned'] = True
            best_line['nodes'].append(un)

    # Output line by line
    for l_idx, line in enumerate(lines):
        print(f"\n--- Line {l_idx} --- (Center Y: {line['y_center']})")
        # Sort nodes by X
        line['nodes'].sort(key=lambda n: n['box'][0])
        for n in line['nodes']:
            bx, by, bw, bh = n['box']
            print(f"Node {n['id']:3}: Box [X:{bx:3}, Y:{by:3}, W:{bw:3}, H:{bh:3}]")

if __name__ == "__main__":
    debug_line_components(r"Z:\_Projects\2026\DIVA\episodes\EXT\EXT_0010\ai\gen\Font\small_theatre_v001.png")