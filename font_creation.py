import numpy as np
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.ttGlyphPen import TTGlyphPen
from skimage.measure import find_contours
from skimage.morphology import skeletonize, remove_small_objects
import os
from typing import List, Tuple
import cv2

def estimate_side_bearing_weights(binary_image):
    rows, cols = np.where(binary_image > 0)
    if rows.size == 0: return 0, 0
    by, bx = np.min(rows), np.min(cols)
    bh, bw = np.max(rows) - by + 1, np.max(cols) - bx + 1
    if bw == 0 or bh == 0: return 0.5, 0.5
    left_indents, right_indents = [], []
    char_pixels_only_roi = binary_image[by:by+bh, bx:bx+bw]
    for r in range(bh):
        row_pixels = char_pixels_only_roi[r, :]
        nz_indices = np.nonzero(row_pixels)[0]
        if len(nz_indices) > 0:
            left_indents.append(nz_indices[0])
            right_indents.append((bw - 1) - nz_indices[-1])
    avg_left_indent = np.mean(left_indents) if left_indents else 0
    avg_right_indent = np.mean(right_indents) if right_indents else 0
    weight_for_lsb = max(1.0, (bw / 2.0) - avg_left_indent)
    weight_for_rsb = max(1.0, (bw / 2.0) - avg_right_indent)
    total_weight = weight_for_lsb + weight_for_rsb
    if total_weight < 2.0: return 0.5, 0.5
    return weight_for_lsb / total_weight, weight_for_rsb / total_weight

def make_uniform_thickness(image, output_height=512, target_thickness=7, use_skeleton=True): 
    if image.shape[0] != output_height:
        output_width = int(output_height * image.shape[1] / image.shape[0])
        img_resized = cv2.resize(image, (output_width, output_height), interpolation=cv2.INTER_LANCZOS4)
    else:
        img_resized = image
        
    if len(img_resized.shape) == 3:
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        
    if use_skeleton:
        _, img_resized_binary = cv2.threshold(img_resized, 127, 255, cv2.THRESH_BINARY_INV)
        # Aggressive cleaning for handwritten skeletons
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))    
        img_resized_binary = cv2.morphologyEx(img_resized_binary, cv2.MORPH_OPEN, kernel)
        img_resized_binary = cv2.morphologyEx(img_resized_binary, cv2.MORPH_CLOSE, kernel)
        
        skeleton_input_bool = img_resized_binary > 127
        skeleton_bool = skeletonize(skeleton_input_bool)
        if np.count_nonzero(skeleton_bool) == 0:
            result_uint8 = (skeleton_bool.astype(np.uint8) * 255)
        else:
            radius = target_thickness / 2.0 
            img_inv_for_dt = (skeleton_bool == False).astype(np.uint8)
            dt = cv2.distanceTransform(img_inv_for_dt, cv2.DIST_L2, cv2.DIST_MASK_5)
            result_uint8 = ((dt <= radius).astype(np.uint8) * 255)
            
        result_bool_cleaned = remove_small_objects(result_uint8 > 127, min_size=max(10, int(target_thickness * 1.5)))
        result = (result_bool_cleaned.astype(np.uint8) * 255)
    else:
        # High fidelity for printed/calligraphy mode
        # DO NOT threshold to binary! We need the soft anti-aliased gray pixels 
        # so find_contours can interpolate a smooth vector curve.
        # We just invert the image so the letter is white (255) and background is black (0)
        # Assuming the input is dark text on light background (which it is for HandFonted)
        # Actually, in HandFonted, isolated images have background=255, text < 255
        result = 255 - img_resized
        
    return cv2.copyMakeBorder(result, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)

def set_font_names(font: TTFont, family_name: str, style_name: str = "Regular"):
    name_table = font['name']
    full_font_name = f"{family_name} {style_name}".strip()
    ps_family_name = "".join(c for c in family_name if c.isalnum()) or "UnknownFamily"
    ps_style_name = "".join(c for c in style_name if c.isalnum()) or "Regular"
    ps_name = f"{ps_family_name}-{ps_style_name}"
    names_to_set = {1: family_name, 2: style_name, 4: full_font_name, 6: ps_name}
    for nameID, name_string in names_to_set.items():
        name_table.setName(name_string, nameID, platformID=3, platEncID=1, langID=0x0409)
        name_table.setName(name_string, nameID, platformID=1, platEncID=0, langID=0)

def get_body_metrics(img_bin, threshold_ratio=0.15):
    """Identifies body height by horizontal density, safe for triangles like 'д'."""
    row_sums = np.sum(img_bin > 0, axis=1)
    if not np.any(row_sums): return img_bin.shape[0], 0
    nz = np.where(row_sums > 0)[0]
    full_h = nz[-1] - nz[0] + 1
    max_sum = np.max(row_sums)
    body_indices = np.where(row_sums > max_sum * threshold_ratio)[0]
    if len(body_indices) > full_h * 0.4: # Only use if body is substantial
        return (body_indices[-1] - body_indices[0] + 1), body_indices[0]
    return full_h, nz[0]

def update_font_from_images(font_path, char_image_list, output_path, desired_thickness=100, new_family_name=None, new_style_name="Regular", use_skeleton=True, smoothing=1.0):
    try:
        font = TTFont(font_path)
        cmap = font.getBestCmap()
        if not cmap: return
        glyf_table, hmtx_table = font['glyf'], font['hmtx']
        for tag in ['prep', 'cvt ', 'hdmx', 'LTSH', 'VDMX']:
            if tag in font: del font[tag]

        resized_height = 1024 # Increase internal resolution for high-fidelity calligraphy
        tail_chars = {'щ', 'ц', 'д', 'Щ', 'Ц', 'Д'}
        base_char_map = {
            'ё': 'е', 'Ё': 'Е', 'й': 'и', 'Й': 'И', 'і': 'і', 'ї': 'і',
            'ф': 'а', 'р': 'о', 'у': 'и', 'б': 'о',
            'щ': 'ш', 'ц': 'и', 'д': 'л', 'Щ': 'Ш', 'Ц': 'И', 'Д': 'Л'
        }

        for char_val, image in char_image_list:
            char_code = ord(char_val)
            if char_code not in cmap: continue
            glyph_name = cmap[char_code]
            if glyph_name not in glyf_table: continue

            original_glyph = glyf_table[glyph_name]
            original_glyph.recalcBounds(glyf_table)
            original_ymax, original_ymin = original_glyph.yMax, original_glyph.yMin
            
            ref_name = glyph_name
            if char_val in base_char_map:
                bc = base_char_map[char_val]
                if ord(bc) in cmap: ref_name = cmap[ord(bc)]
            ref_glyph = glyf_table[ref_name]
            ref_glyph.recalcBounds(glyf_table)
            orig_h = ref_glyph.yMax - ref_glyph.yMin

            gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, tb = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
            if tb.shape[0] != resized_height:
                tb = cv2.resize(tb, (int(resized_height * tb.shape[1] / tb.shape[0]), resized_height), interpolation=cv2.INTER_AREA)
            
            if char_val in {'д', 'Д'}:
                # Special logic for Д/д: find body (triangle) height by searching for the horizontal bar
                row_sums_pre = np.sum(tb > 0, axis=1)
                nz_pre = np.where(row_sums_pre > 0)[0]
                if len(nz_pre) > 0:
                    max_w_pre = np.max(row_sums_pre)
                    b_body_pre = nz_pre[-1]
                    for r in range(nz_pre[-1], nz_pre[0], -1):
                        if row_sums_pre[r] > max_w_pre * 0.4: # Bar is much wider than descenders
                            b_body_pre = r
                            break
                    bh_pre = b_body_pre - nz_pre[0] + 1
                else:
                    bh_pre = resized_height
            elif char_val in tail_chars:
                bh_pre, _ = get_body_metrics(tb)
            elif char_val in base_char_map:
                t_cnts = find_contours(tb, level=127.5)
                bh_pre = max([np.max(c[:, 0]) - np.min(c[:, 0]) for c in t_cnts]) if t_cnts else resized_height
            else:
                pts = np.column_stack(np.where(tb > 0))
                bh_pre = np.max(pts[:, 0]) - np.min(pts[:, 0]) if len(pts) > 0 else resized_height

            scale_pre = orig_h / bh_pre if bh_pre > 0 else 1.0
            resized_thick = int(desired_thickness / scale_pre)
            bin_img = make_uniform_thickness(image, output_height=resized_height, target_thickness=resized_thick, use_skeleton=use_skeleton)

            if use_skeleton:
                proc = cv2.medianBlur(bin_img, 3)
                bk = max(1, int(5 * smoothing) | 1)
                if bk > 1: proc = cv2.GaussianBlur(proc, (bk, bk), 0)
            else:
                # Do not use medianBlur on soft grayscale, but DO use GaussianBlur
                # to create a smooth sub-pixel gradient for the vectorizer
                proc = bin_img
                bk = max(1, int(5 * smoothing) | 1)
                if bk > 1: proc = cv2.GaussianBlur(proc, (bk, bk), 0)
                
            raw_cnts = find_contours(proc, level=127.5)
            if not raw_cnts: continue
            contours = []
            
            eps = 0.4 * smoothing
            for cp in raw_cnts:
                simp = cv2.approxPolyDP(cp.reshape(-1, 1, 2).astype(np.float32), eps, True).reshape(-1, 2)
                if len(simp) >= 3: contours.append(simp)
            if not contours: continue

            all_pts = np.concatenate(contours, axis=0)
            min_y, min_x = np.min(all_pts, axis=0)
            max_y, max_x = np.max(all_pts, axis=0)
            
            if char_val in {'д', 'Д'}:
                # Robust body detection for processed image of Д/д
                row_sums_img = np.sum(proc > 0, axis=1)
                nz_img = np.where(row_sums_img > 0)[0]
                if len(nz_img) > 0:
                    max_w_img = np.max(row_sums_img)
                    b_body_img = nz_img[-1]
                    for r in range(nz_img[-1], nz_img[0], -1):
                        if row_sums_img[r] > max_w_img * 0.4:
                            b_body_img = r
                            break
                    bh_img = b_body_img - nz_img[0] + 1
                    bt_img = nz_img[0] # Top of body
                else:
                    bh_img, bt_img = (max_y - min_y), min_y
                
                scale = orig_h / bh_img if bh_img > 0 else 1.0
                # Position top of body at ref_glyph.yMax
                offset_y = ref_glyph.yMax - (max_y - bt_img) * scale
            elif char_val in tail_chars:
                bh_img, bt_img = get_body_metrics(proc)
                scale = orig_h / bh_img if bh_img > 0 else 1.0
                offset_y = ref_glyph.yMax - (max_y - bt_img) * scale
            elif char_val in base_char_map:
                c_hs = [np.max(c[:, 0]) - np.min(c[:, 0]) for c in contours]
                b_idx = np.argmax(c_hs)
                bh_img, bt_img = c_hs[b_idx], np.min(contours[b_idx][:, 0])
                scale = orig_h / bh_img if bh_img > 0 else 1.0
                offset_y = ref_glyph.yMax - (max_y - bt_img) * scale
            else:
                scale = (original_ymax - original_ymin) / (max_y - min_y) if (max_y - min_y) > 0 else 1.0
                offset_y = original_ymin

            final_contours = []
            for cp in contours:
                gx = (cp[:, 1] - min_x) * scale
                gy = (max_y - cp[:, 0]) * scale + offset_y
                final_contours.append(np.vstack((gx, gy)).T)
            
            pen = TTGlyphPen(None)
            for pts in final_contours:
                if len(pts) < 3: continue
                p = pts if not np.allclose(pts[0], pts[-1]) else pts[:-1]
                n = len(p)
                mids = [((p[i][0]+p[(i+1)%n][0])/2, (p[i][1]+p[(i+1)%n][1])/2) for i in range(n)]
                pen.moveTo(mids[0])
                for i in range(n): pen.qCurveTo(tuple(p[(i+1)%n]), tuple(mids[(i+1)%n]))
                pen.closePath()
            
            new_glyph = pen.glyph()
            glyf_table[glyph_name] = new_glyph
            new_glyph.recalcBounds(glyf_table)
            new_w = new_glyph.xMax - new_glyph.xMin
            lsb_w, rsb_w = estimate_side_bearing_weights(tb)
            orig_w = original_glyph.xMax - original_glyph.xMin
            total_b = max(10, (hmtx_table[glyph_name][0] - orig_w) if new_w <= orig_w else (hmtx_table[glyph_name][0] - new_w))
            total_b = min(total_b, new_w * 0.2)
            f_lsb = int(total_b * lsb_w)
            hmtx_table[glyph_name] = (int(new_w + f_lsb + int(total_b * rsb_w)), f_lsb)
        
        if new_family_name:
            if 'name' not in font: font['name'] = newTable('name')
            set_font_names(font, new_family_name, new_style_name)
        try:
            font.save(output_path)
        except PermissionError:
            font.save(output_path.replace(".ttf", "_final.ttf"))
    finally:
        if 'font' in locals() and font: font.close()

if __name__ == "__main__":
    folder_path = "debug_simple"
    prepared_char_image_list = []
    if os.path.exists(folder_path):
        for file_name in os.listdir(folder_path):
            if not file_name.endswith(".png"): continue
            parts = file_name.split('_')
            if len(parts) >= 3:
                char_val = parts[2][0]
                image = cv2.imread(os.path.join(folder_path, file_name), cv2.IMREAD_GRAYSCALE)
                prepared_char_image_list.append((char_val, image))
    if prepared_char_image_list:
        update_font_from_images(font_path="resources/arial.ttf", char_image_list=prepared_char_image_list, output_path="output/mucha_font_all.ttf", new_family_name="Mucha Font")
