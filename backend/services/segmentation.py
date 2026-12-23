"""
Garment Segmentation Service
Isolates all types of clothing (tops, dresses, kurtas, gowns, pants, skirts, co-ords)
from arbitrary e-commerce images, matches real back-view gallery images, and synthesizes
a realistic back view when only a single front photo is provided.
"""
import io
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional, List, Dict

try:
    import rembg
except ImportError:
    rembg = None


class GarmentSegmentationService:
    def __init__(self, engine: str = "rembg"):
        self.engine = engine
        self._cloth_session = None
        self._general_session = None
        if self.engine == "rembg" and rembg is not None:
            try:
                self._cloth_session = rembg.new_session(model_name="u2net_cloth_seg")
            except Exception as e:
                print("Failed to initialize cloth seg session:", e)
            try:
                self._general_session = rembg.new_session(model_name="u2net")
            except Exception as e:
                print("Failed to initialize general u2net session:", e)

    def isolate_garment(
        self, input_image_bytes: bytes, category: str = "auto"
    ) -> Tuple[Image.Image, np.ndarray, str]:
        """
        Receives raw image bytes and returns:
        1. A PIL Image with RGBA (transparent background, trimmed to garment bounds).
        2. A float alpha mask of the isolated garment [0.0, 1.0].
        3. The detected/resolved garment category ('upper_body', 'lower_body', 'full_body').
        """
        raw_image = Image.open(io.BytesIO(input_image_bytes)).convert("RGB")

        max_dim = 1600
        if max(raw_image.size) > max_dim:
            raw_image.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        w, h = raw_image.size
        total_pixels = w * h
        cat_lower = (category or "auto").strip().lower()

        resolved_category = "upper_body"
        if any(w_key in cat_lower for w_key in ["dress", "kurta", "anarkali", "suit", "gown", "jumpsuit", "saree", "full"]):
            requested_mode = "full"
        elif any(w_key in cat_lower for w_key in ["pant", "bottom", "trouser", "jean", "skirt", "lehenga", "lower"]):
            requested_mode = "lower"
        elif any(w_key in cat_lower for w_key in ["upper", "top", "shirt", "tee", "hoodie", "jacket"]):
            requested_mode = "upper"
        else:
            requested_mode = "auto"

        general_alpha = None
        if self._general_session is not None:
            try:
                gen_masks = self._general_session.predict(raw_image)
                if gen_masks:
                    general_alpha = np.array(gen_masks[0].convert("L"), dtype=np.uint8)
            except Exception as e:
                print("General u2net prediction error:", e)

        cloth_alpha = None
        if self._cloth_session is not None:
            try:
                masks = self._cloth_session.predict(raw_image)
                if len(masks) >= 3:
                    upper_m = np.array(masks[0].convert("L"), dtype=np.uint8)
                    lower_m = np.array(masks[1].convert("L"), dtype=np.uint8)
                    full_m = np.array(masks[2].convert("L"), dtype=np.uint8)

                    area_upper = int(np.count_nonzero(upper_m > 127))
                    area_lower = int(np.count_nonzero(lower_m > 127))
                    area_full = int(np.count_nonzero(full_m > 127))

                    if requested_mode == "full":
                        cloth_alpha = np.maximum(full_m, np.maximum(upper_m, lower_m))
                        resolved_category = "full_body"
                    elif requested_mode == "lower":
                        cloth_alpha = lower_m
                        resolved_category = "lower_body"
                    elif requested_mode == "upper":
                        cloth_alpha = upper_m
                        resolved_category = "upper_body"
                    else:
                        if area_full > total_pixels * 0.025 or (
                            area_full > total_pixels * 0.012 and area_full > area_upper * 0.45
                        ):
                            cloth_alpha = np.maximum(full_m, upper_m)
                            resolved_category = "full_body"
                        elif area_lower > total_pixels * 0.03 and area_upper < total_pixels * 0.02:
                            cloth_alpha = lower_m
                            resolved_category = "lower_body"
                        elif area_upper >= total_pixels * 0.015:
                            cloth_alpha = upper_m
                            resolved_category = "upper_body"
                        elif area_lower >= total_pixels * 0.015:
                            cloth_alpha = lower_m
                            resolved_category = "lower_body"
                        else:
                            cloth_alpha = np.maximum(full_m, np.maximum(upper_m, lower_m))
                            resolved_category = "full_body"
            except Exception as e:
                print("Cloth segmentation error:", e)

        if cloth_alpha is not None and np.count_nonzero(cloth_alpha > 127) > total_pixels * 0.012:
            bin_cloth = (cloth_alpha > 127).astype(np.uint8)
            if general_alpha is not None and np.count_nonzero(general_alpha > 25) > total_pixels * 0.015:
                gen_bin = (general_alpha > 20).astype(np.uint8)
                dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                gen_dilated = cv2.dilate(gen_bin, dilate_k)
                intersection = bin_cloth & gen_dilated
                if np.count_nonzero(intersection) > total_pixels * 0.01:
                    bin_cloth = intersection

            bin_cloth = self._fill_internal_holes(bin_cloth)
            # Remove tiny stray wisps on outer border
            open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            bin_cloth = cv2.morphologyEx(bin_cloth, cv2.MORPH_OPEN, open_k)

            soft_cloth = cv2.GaussianBlur((bin_cloth * 255).astype(np.uint8), (5, 5), 0)
            if general_alpha is not None:
                gen_gate = np.clip(general_alpha.astype(np.float32) / 255.0 * 1.15, 0.0, 1.0)
                final_alpha = np.clip(soft_cloth.astype(np.float32) * gen_gate, 0, 255).astype(np.uint8)
            else:
                final_alpha = soft_cloth
        elif general_alpha is not None and np.count_nonzero(general_alpha > 25) > total_pixels * 0.015:
            final_alpha = general_alpha
            aspect = w / h if h > 0 else 1.0
            if requested_mode == "full" or aspect < 0.62:
                resolved_category = "full_body"
            elif requested_mode == "lower":
                resolved_category = "lower_body"
            else:
                resolved_category = "upper_body"
        else:
            final_alpha = np.full((h, w), 255, dtype=np.uint8)

        rgba_arr = np.dstack([np.array(raw_image), final_alpha])
        output_image = Image.fromarray(rgba_arr, mode="RGBA")
        cleaned_img, cleaned_mask = self._clean_and_crop(output_image)
        return cleaned_img, cleaned_mask, resolved_category

    def pick_best_back_candidate(
        self,
        front_img: Image.Image,
        category: str,
        candidates: List[Dict],
    ) -> Optional[Tuple[Image.Image, np.ndarray]]:
        """
        Inspects additional product gallery images from an e-commerce page to find
        the matching back-view photo of the same dress/garment.
        """
        if len(candidates) <= 1:
            return None

        front_rgb = np.array(front_img.convert("RGBA"))
        front_opaque = front_rgb[:, :, 3] > 60
        if np.count_nonzero(front_opaque) < 100:
            return None

        front_pixels = front_rgb[front_opaque][:, :3]
        front_mean_rgb = np.median(front_pixels, axis=0)
        fw, fh = front_img.size
        front_aspect = fw / max(1, fh)

        best_score = -1.0
        best_result: Optional[Tuple[Image.Image, np.ndarray]] = None

        for cand in candidates[1:]:
            try:
                cand_img, cand_mask, _ = self.isolate_garment(cand["bytes"], category=category)
                cw, ch = cand_img.size
                cand_rgba = np.array(cand_img)
                cand_opaque = cand_rgba[:, :, 3] > 60
                opaque_ratio = np.count_nonzero(cand_opaque) / max(1, cw * ch)
                if opaque_ratio < 0.12:
                    continue

                # Aspect ratio must be reasonably close to front garment
                cand_aspect = cw / max(1, ch)
                if abs(cand_aspect - front_aspect) > 0.45:
                    continue

                # Dominant fabric color similarity check (reject unrelated banners/accessories)
                cand_mean_rgb = np.median(cand_rgba[cand_opaque][:, :3], axis=0)
                color_dist = float(np.linalg.norm(front_mean_rgb - cand_mean_rgb))
                if color_dist > 85.0:
                    continue

                # Check upper-center collar depth & exposed skin in raw image above garment
                # Back-view photos generally have higher nape neckline & less exposed face/neck skin
                top_band = cand_rgba[: max(1, int(ch * 0.14)), int(cw * 0.36) : int(cw * 0.64), 3]
                top_fill = float(np.count_nonzero(top_band > 60)) / max(1, top_band.size)

                raw_rgb = np.array(Image.open(io.BytesIO(cand["bytes"])).convert("RGB"))
                rh, rw, _ = raw_rgb.shape
                upper_raw = raw_rgb[: max(1, int(rh * 0.28)), int(rw * 0.30) : int(rw * 0.70)]
                hsv = cv2.cvtColor(upper_raw, cv2.COLOR_RGB2HSV)
                # Broad skin-tone range in HSV
                skin_mask = (hsv[:, :, 0] <= 25) & (hsv[:, :, 1] >= 35) & (hsv[:, :, 1] <= 190) & (hsv[:, :, 2] >= 60)
                skin_ratio = float(np.count_nonzero(skin_mask)) / max(1, skin_mask.size)

                score = 0.0
                if cand.get("hint") == "back":
                    score += 5.0
                elif cand.get("hint") == "front":
                    score -= 3.0

                score += max(0.0, (85.0 - color_dist) / 40.0)
                score += top_fill * 1.5
                score += max(0.0, 1.0 - skin_ratio * 2.2)

                if score > best_score and score >= 1.4:
                    best_score = score
                    best_result = (cand_img, cand_mask)
            except Exception as e:
                print("Candidate back evaluation skipped:", e)
                continue

        return best_result

    @staticmethod
    def synthesize_back_view(
        front_img: Image.Image, anchors: Dict, category: str = "upper_body"
    ) -> Tuple[Image.Image, np.ndarray]:
        """
        Generates a clean back-side garment PNG from a single front garment image:
        - Mirrors horizontally for anatomical alignment when facing away
        - Raises front V/scoop necklines up to a natural back nape curve via Telea inpainting
        - Adds subtle center-back & shoulder-blade drape shading
        """
        # Mirror horizontally so asymmetrical sleeves/hems align with wearer's back
        flipped = front_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT).convert("RGBA")
        rgba = np.array(flipped)
        h, w, _ = rgba.shape

        if category != "lower_body":
            rgb = rgba[:, :, :3].copy()
            alpha = rgba[:, :, 3].copy()

            ls_x = float(anchors.get("left_shoulder", {}).get("x", 0.22))
            rs_x = float(anchors.get("right_shoulder", {}).get("x", 0.78))
            # After horizontal flip, left/right swap
            neck_x0 = int(clamp_val((1.0 - rs_x + 0.08) * w, w * 0.28, w * 0.44))
            neck_x1 = int(clamp_val((1.0 - ls_x - 0.08) * w, w * 0.56, w * 0.72))
            if neck_x1 <= neck_x0 + 6:
                neck_x0, neck_x1 = int(w * 0.36), int(w * 0.64)

            # Locate top shoulder-neck peaks on left and right of neckline
            col_l = alpha[:, max(0, neck_x0 - 8) : min(w, neck_x0 + 8)]
            col_r = alpha[:, max(0, neck_x1 - 8) : min(w, neck_x1 + 8)]
            ys_l = np.where(col_l > 60)[0]
            ys_r = np.where(col_r > 60)[0]
            top_l = int(np.min(ys_l)) if len(ys_l) > 0 else int(h * 0.04)
            top_r = int(np.min(ys_r)) if len(ys_r) > 0 else int(h * 0.04)
            nape_base_y = int((top_l + top_r) * 0.5)

            # Build shallow parabolic back nape curve & fill transparent scoop below it
            inpaint_mask = np.zeros((h, w), dtype=np.uint8)
            mid_nx = (neck_x0 + neck_x1) * 0.5
            half_nw = max(1.0, (neck_x1 - neck_x0) * 0.5)
            nape_dip = max(4, int(h * 0.032))

            max_scan_y = min(h - 1, int(anchors.get("collar_center", {}).get("y", 0.12) * h + h * 0.18))
            for x in range(neck_x0, neck_x1):
                t = (x - mid_nx) / half_nw
                curve_y = int(lerp_val(top_l, top_r, (x - neck_x0) / max(1, neck_x1 - neck_x0)) + nape_dip * (1.0 - t * t))
                curve_y = max(nape_base_y, min(h - 1, curve_y))
                col_alpha = alpha[curve_y:max_scan_y, x]
                opaque_below = np.where(col_alpha > 80)[0]
                if len(opaque_below) > 0:
                    fill_end = curve_y + int(opaque_below[0])
                    if fill_end > curve_y:
                        inpaint_mask[curve_y:fill_end, x] = 255
                        alpha[curve_y:fill_end, x] = 255

            # Also bridge small hair-bite cutouts on top shoulders
            inpaint_mask = cv2.dilate(inpaint_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            if np.count_nonzero(inpaint_mask) > 0:
                rgb_inpainted = cv2.inpaint(rgb, inpaint_mask, inpaintRadius=10, flags=cv2.INPAINT_TELEA)
                rgba[:, :, :3] = rgb_inpainted
                rgba[:, :, 3] = cv2.GaussianBlur(alpha, (3, 3), 0)

        # Subtle center-back spine crease shading so back view reads naturally
        opaque = rgba[:, :, 3] > 20
        shade_map = np.ones((h, w), dtype=np.float32)
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        center_crease = 1.0 - 0.045 * np.exp(-(xs ** 2) / 0.008)
        shade_map *= center_crease[None, :]
        for ch in range(3):
            channel = rgba[:, :, ch].astype(np.float32)
            channel[opaque] = np.clip(channel[opaque] * shade_map[opaque], 0, 255)
            rgba[:, :, ch] = channel.astype(np.uint8)

        back_img = Image.fromarray(rgba, mode="RGBA")
        return back_img, rgba[:, :, 3] / 255.0

    @staticmethod
    def _fill_internal_holes(bin_mask: np.ndarray) -> np.ndarray:
        """Closes small internal segmentation gaps inside patterned/embroidered fabrics."""
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k_close)
        h, w = closed.shape
        ff = closed.copy()
        flood_mask = np.zeros((h + 2, w + 2), np.uint8)
        cv2.floodFill(ff, flood_mask, (0, 0), 2)
        cv2.floodFill(ff, flood_mask, (w - 1, 0), 2)
        cv2.floodFill(ff, flood_mask, (0, h - 1), 2)
        cv2.floodFill(ff, flood_mask, (w - 1, h - 1), 2)
        return np.where(ff != 2, 1, 0).astype(np.uint8)

    def _clean_and_crop(self, output_image: Image.Image, pad: int = 10) -> Tuple[Image.Image, np.ndarray]:
        alpha_arr = np.array(output_image)[:, :, 3]
        bin_mask = (alpha_arr > 25).astype(np.uint8)

        if bin_mask.sum() < 50:
            return output_image, alpha_arr / 255.0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        closed_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed_mask, connectivity=8)
        if num_labels > 1:
            sorted_comps = sorted(range(1, num_labels), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
            max_label = sorted_comps[0]
            max_area = stats[max_label, cv2.CC_STAT_AREA]
            main_left = stats[max_label, cv2.CC_STAT_LEFT]
            main_right = main_left + stats[max_label, cv2.CC_STAT_WIDTH]
            main_top = stats[max_label, cv2.CC_STAT_TOP]
            main_h = stats[max_label, cv2.CC_STAT_HEIGHT]
            main_bottom = main_top + main_h

            keep_mask = np.zeros_like(bin_mask)
            keep_mask[labels == max_label] = 1

            for i in sorted_comps[1:]:
                c_area = stats[i, cv2.CC_STAT_AREA]
                c_left = stats[i, cv2.CC_STAT_LEFT]
                c_right = c_left + stats[i, cv2.CC_STAT_WIDTH]
                c_top = stats[i, cv2.CC_STAT_TOP]
                c_h = stats[i, cv2.CC_STAT_HEIGHT]
                c_bottom = c_top + c_h
                vert_gap = max(0, c_top - main_bottom, main_top - c_bottom)
                horiz_overlap = min(main_right, c_right) - max(main_left, c_left)
                if c_area >= max_area * 0.08 and vert_gap < main_h * 0.18 and horiz_overlap > 0:
                    keep_mask[labels == i] = 1

            alpha_arr = alpha_arr * keep_mask
            output_image.putalpha(Image.fromarray(alpha_arr))

        y_indices, x_indices = np.where(alpha_arr > 25)
        if len(y_indices) > 0 and len(x_indices) > 0:
            h, w = alpha_arr.shape
            min_y = max(0, int(np.min(y_indices)) - pad)
            max_y = min(h, int(np.max(y_indices)) + pad)
            min_x = max(0, int(np.min(x_indices)) - pad)
            max_x = min(w, int(np.max(x_indices)) + pad)
            cropped_image = output_image.crop((min_x, min_y, max_x, max_y))
            cropped_alpha = np.array(cropped_image)[:, :, 3] / 255.0
            return cropped_image, cropped_alpha

        return output_image, alpha_arr / 255.0


def clamp_val(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def lerp_val(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


segmentation_service = GarmentSegmentationService()
