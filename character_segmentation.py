import cv2
import numpy as np
from skimage.filters import threshold_sauvola


def get_perspective_transform(image, pts):
    """Straightens a tilted quadrilateral into a horizontal rectangle."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[1] - br[1]) ** 2) + ((tr[0] - br[0]) ** 2))
    heightB = np.sqrt(((tl[1] - bl[1]) ** 2) + ((tl[0] - bl[0]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped, maxHeight

def segment_characters(
    image_path,
    det_model=None,
    target_dim=1024,
    padding=2,
    sauvola_window=35,
    dot_height_ratio=0.25,
    max_dot_gap_ratio=0.8,
    horizontal_tolerance_ratio=0.3,
    min_area_threshold=5,
    dilation_iterations=0,
    method='detect',
    allow_splitting=True
):
    image = cv2.imread(image_path)
    if image is None: return []

    h_orig, w_orig = image.shape[:2]
    scale = target_dim / max(h_orig, w_orig)
    image_resized = cv2.resize(image, (int(w_orig * scale), int(h_orig * scale)))
    inv_scale = 1.0 / scale

    gray = cv2.cvtColor(image_resized, cv2.COLOR_BGR2GRAY)
    if sauvola_window > 0:
        thresh_val = threshold_sauvola(gray, window_size=sauvola_window)
        binary_inv = (gray < thresh_val).astype(np.uint8) * 255
    else:
        _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    if dilation_iterations > 0:
        kernel = np.ones((3, 3), np.uint8)
        binary_inv = cv2.dilate(binary_inv, kernel, iterations=dilation_iterations)

    # 1. Global Connected Components Analysis on the FULL image
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_inv, connectivity=8)
    
    nodes = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_area_threshold: continue
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if w > binary_inv.shape[1] * 0.9: continue # ignore full-width lines
        nodes.append({'box': [x, y, w, h], 'center': centroids[i], 'label_ids': [i], 'assigned': False, 'merged': False})

    if not nodes: return []

    # Determine global typical height
    heights = sorted([n['box'][3] for n in nodes if n['box'][3] > 10])
    med_h = np.median(heights) if heights else 20

    # Filter out merged nodes
    active_nodes = [n for n in nodes if not n['merged']]

    lines = []

    # 2. Line Detection (Unified reliable horizontal projection)
    # This proved to be more reliable than bounding box expansion
    h_proj = np.sum(binary_inv > 0, axis=1)
    thresh = np.mean(h_proj) * 0.1
    in_line = False
    start_y = 0
    gap_count = 0

    for y, val in enumerate(h_proj):
        if val > thresh:
            if not in_line:
                start_y = y
                in_line = True
            gap_count = 0
        elif val <= thresh and in_line:
            gap_count += 1
            # Bridge small vertical gaps (e.g. between a breve and the letter body)
            if gap_count > max(5, med_h * 0.25):
                y_min, y_max = start_y, y - gap_count
                if y_max - y_min > 10:
                    line_nodes = []
                    for n in active_nodes:
                        if n['assigned']: continue
                        cy = n['center'][1]
                        # Tight bounds to only catch core characters
                        if y_min - med_h*0.2 <= cy <= y_max + med_h*0.2:
                            n['assigned'] = True
                            line_nodes.append(n)
                    if line_nodes:
                        lines.append({'nodes': line_nodes, 'y_center': (y_min+y_max)/2})
                in_line = False
                gap_count = 0

    if in_line:
        y_min, y_max = start_y, binary_inv.shape[0] - gap_count
        if y_max - y_min > 10:
            line_nodes = []
            for n in active_nodes:
                if n['assigned']: continue
                cy = n['center'][1]
                if y_min - med_h*0.2 <= cy <= y_max + med_h*0.2:
                    n['assigned'] = True
                    line_nodes.append(n)
            if line_nodes:
                lines.append({'nodes': line_nodes, 'y_center': (y_min+y_max)/2})

    # Sort lines top to bottom
    lines.sort(key=lambda l: l['y_center'])

    # 3. Assign remaining nodes (those that missed the generous line capture)
    unassigned_nodes = [n for n in active_nodes if not n['assigned']]
    for un in unassigned_nodes:
        best_line = None
        min_dist = med_h * 2.0
        print(f"DEBUG: Unassigned node at {un['box']} center {un['center']}")
        
        for l_idx, line in enumerate(lines):
            for ln in line['nodes']:
                nx1, nx2 = un['box'][0], un['box'][0] + un['box'][2]
                cx1, cx2 = ln['box'][0], ln['box'][0] + ln['box'][2]
                dist_h = max(0, cx1 - nx2, nx1 - cx2)
                
                # VERY relaxed horizontal distance for extreme cursive shifts (up to 80% of median width)
                if dist_h < med_h * 0.8:
                    ny1, ny2 = un['box'][1], un['box'][1] + un['box'][3]
                    cy1, cy2 = ln['box'][1], ln['box'][1] + ln['box'][3]
                    dist_v = max(0, cy1 - ny2, ny1 - cy2)
                    
                    orig_dist_v = dist_v
                    # Directional penalty: Diacritics (like dots and breves) should be ABOVE the letter.
                    # If the unassigned node is BELOW the line node (i.e. top of node > bottom of letter - small margin),
                    # penalize it heavily so it prefers the letter physically below it.
                    if ny1 > cy2 - med_h * 0.2:
                        dist_v += med_h * 2.0
                        
                    if dist_v < min_dist:
                        print(f"  -> Better line found: Line {l_idx} (Node {ln['box']}), orig dist {orig_dist_v}, new dist {dist_v}")
                        min_dist = dist_v
                        best_line = line
                        
        if best_line:
            un['assigned'] = True
            best_line['nodes'].append(un)

    # 3.5 Fallback: Create new lines for completely isolated nodes (e.g. OCR missed them entirely)
    completely_unassigned = [n for n in active_nodes if not n['assigned']]
    if completely_unassigned:
        completely_unassigned.sort(key=lambda n: n['center'][1])
        new_lines = []
        curr_line = [completely_unassigned[0]]
        completely_unassigned[0]['assigned'] = True
        
        for i in range(1, len(completely_unassigned)):
            n = completely_unassigned[i]
            line_cy = np.mean([cn['center'][1] for cn in curr_line])
            if abs(n['center'][1] - line_cy) < med_h * 0.8:
                n['assigned'] = True
                curr_line.append(n)
            else:
                new_lines.append({'nodes': curr_line, 'y_center': line_cy})
                curr_line = [n]
                n['assigned'] = True
        
        new_lines.append({'nodes': curr_line, 'y_center': np.mean([cn['center'][1] for cn in curr_line])})
        lines.extend(new_lines)
        lines.sort(key=lambda l: l['y_center'])

    character_crops = []

    # 4. Intra-line clustering and extraction
    for line in lines:
        line_nodes = line['nodes']
        if not line_nodes: continue
        
        changed = True
        while changed:
            changed = False
            for i in range(len(line_nodes)):
                if line_nodes[i]['merged']: continue
                for j in range(i + 1, len(line_nodes)):
                    if line_nodes[j]['merged']: continue
                    
                    b1, b2 = line_nodes[i]['box'], line_nodes[j]['box']
                    dist_h = max(0, b2[0] - (b1[0] + b1[2]), b1[0] - (b2[0] + b2[2]))
                    dist_v = max(0, b2[1] - (b1[1] + b1[3]), b1[1] - (b2[1] + b2[3]))
                    overlap_h = max(0, min(b1[0] + b1[2], b2[0] + b2[2]) - max(b1[0], b2[0]))
                    overlap_v = max(0, min(b1[1] + b1[3], b2[1] + b2[3]) - max(b1[1], b2[1]))
                    
                    should_merge = False
                    # 1. Virtually touching
                    if dist_h <= 2 and dist_v <= 2:
                        should_merge = True
                    # 2. Horizontal proximity (multi-stroke parts like Ы)
                    # MUST have vertical overlap AND one part must be narrow (like a stick) to avoid merging full letters
                    elif dist_h < med_h * 0.2 and overlap_v > min(b1[3], b2[3]) * 0.6:
                        if min(b1[2], b2[2]) < med_h * 0.4:
                            should_merge = True
                    # 3. Vertically stacked elements (dots over letters, tails, shifted breves)
                    elif (overlap_h > 0 or dist_h < med_h * 0.5) and dist_v < med_h * 1.5:
                        # Allow slightly taller diacritics (up to 80% of median height)
                        is_one_small = min(b1[3], b2[3]) < med_h * 0.8
                        if is_one_small:
                            should_merge = True
                    
                    if should_merge:
                        nx = min(b1[0], b2[0]); ny = min(b1[1], b2[1])
                        nw = max(b1[0]+b1[2], b2[0]+b2[2]) - nx
                        nh = max(b1[1]+b1[3], b2[1]+b2[3]) - ny
                        line_nodes[i]['box'] = [nx, ny, nw, nh]
                        line_nodes[i]['label_ids'].extend(line_nodes[j]['label_ids'])
                        line_nodes[j]['merged'] = True
                        changed = True; break
                if changed: break
                
        clusters = [n for n in line_nodes if not n['merged']]

        clusters.sort(key=lambda c: c['box'][0])
        
        for c in clusters:
            bx, by, bw, bh = c['box']
            parts = [[bx, by, bw, bh, c['label_ids']]]
            
            # Split extremely wide blocks (to protect Ш, Щ, Ы, Ю, use 2.1)
            if allow_splitting and bw > med_h * 2.1:
                sub_bin = binary_inv[by:by+bh, bx:bx+bw]
                proj = np.sum(sub_bin > 0, axis=0)
                proj_s = np.convolve(proj, np.ones(5)/5, mode='same')
                v_idx = int(bw * 0.2) + np.argmin(proj_s[int(bw*0.2):int(bw*0.8)])
                if proj_s[v_idx] < np.mean(proj_s) * 0.05:
                    parts = [
                        [bx, by, v_idx, bh, c['label_ids']],
                        [bx + v_idx, by, bw - v_idx, bh, c['label_ids']]
                    ]

            for px, py, pw, ph, labels_id in parts:
                if pw < 5 or ph < 5: continue
                
                # Create mask strictly for this character's components (in resized scale)
                char_mask_bool = np.isin(labels, labels_id)
                char_mask_uint8 = char_mask_bool.astype(np.uint8) * 255
                
                # Dilate mask slightly in resized coords to catch soft edges
                dilate_k = np.ones((5, 5), np.uint8)
                char_mask_dilated = cv2.dilate(char_mask_uint8, dilate_k, iterations=1)
                
                # Get padded bounding box in resized coordinates
                pad = padding + 2
                x1_res, y1_res = max(0, px - pad), max(0, py - pad)
                x2_res, y2_res = min(image_resized.shape[1], px + pw + pad), min(image_resized.shape[0], py + ph + pad)
                
                # Map bounding box back to the ORIGINAL high-resolution image
                x1_orig, y1_orig = int(x1_res * inv_scale), int(y1_res * inv_scale)
                x2_orig, y2_orig = int(x2_res * inv_scale), int(y2_res * inv_scale)
                
                # Extract the sub-mask for this bounding box
                sub_mask = char_mask_dilated[y1_res:y2_res, x1_res:x2_res]
                
                # Resize the sub-mask to match the original high-res crop dimensions
                orig_w = x2_orig - x1_orig
                orig_h = y2_orig - y1_orig
                if orig_w <= 0 or orig_h <= 0: continue
                
                sub_mask_orig = cv2.resize(sub_mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                
                # Extract the crop from the ORIGINAL high-resolution image
                char_crop_orig = image[y1_orig:y2_orig, x1_orig:x2_orig].copy()
                
                # Apply the mask (turn background pixels to white)
                char_crop_orig[sub_mask_orig < 127] = 255
                
                if char_crop_orig.size > 0:
                    # Export crops proportionally to preserve relative sizes
                    # med_h represents the typical x-height in the original image
                    # We map med_h to 1024 pixels.
                    target_h = int(char_crop_orig.shape[0] * (1024.0 / med_h))
                    target_h = max(16, target_h) # Prevent 0 height
                    target_w = int(target_h * (char_crop_orig.shape[1] / char_crop_orig.shape[0]))
                    
                    char_crop = cv2.resize(char_crop_orig, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                    character_crops.append(char_crop)

    return character_crops

def SC_main(image_file='examples/good_example.jpg', output_dir=''):
    # --- Parameters ---
    import os
    from paddleocr import TextDetection
    
    MODEL_NAME = "PP-OCRv5_mobile_det"
    MODEL_PATH = r"resources\PP-OCRv5_mobile_det_infer"
    det_model = TextDetection(model_name=MODEL_NAME, model_dir=MODEL_PATH, enable_mkldnn=False)
    
    list_of_char_images = segment_characters(
        image_file,
        det_model=det_model
    )

    if list_of_char_images:
        if output_dir:
            os.makedirs(output_dir, exist_ok=True) # Create directory if it doesn't exist
            print(f"Saving individual characters to '{output_dir}/'...")
            base_filename = os.path.splitext(os.path.basename(image_file))[0]
            for i, char_img in enumerate(list_of_char_images):
                save_path = os.path.join(output_dir, f"{base_filename}_char_{i}.png") # e.g., handwritten_alphabet_char_000.png
                cv2.imwrite(save_path, char_img)
            print("Saving complete.")

    else:
        print("\nNo characters were segmented from the image.")
    
    return list_of_char_images
    
if __name__ == "__main__":
    SC_main(image_file='examples/good_example.jpg', output_dir = "segmented_characters")