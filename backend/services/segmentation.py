"""
Garment Segmentation Service
Isolates clothing from arbitrary e-commerce images (models, mannequins, flat-lays).
"""
import io
import cv2
import numpy as np
from PIL import Image
from typing import Tuple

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

    def isolate_garment(self, input_image_bytes: bytes, category: str = "upper_body") -> Tuple[Image.Image, np.ndarray]:
        """
        Receives raw image bytes and returns:
        1. A PIL Image with RGBA (transparent background, trimmed to garment bounds).
        2. A binary/float mask of the isolated garment.
        """
        raw_image = Image.open(io.BytesIO(input_image_bytes)).convert("RGB")
        output_image = None

        cat_lower = category.lower()
        if any(w in cat_lower for w in ["dress", "kurta", "anarkali", "suit", "gown", "jumpsuit", "full"]):
            cloth_cat = "attire"
        elif any(w in cat_lower for w in ["pant", "bottom", "trouser", "jean", "skirt", "lower"]):
            cloth_cat = "lower"
        else:
            cloth_cat = "upper"

        # 1. Try cloth segmentation first (removes model, face, skin, background)
        if self._cloth_session and rembg is not None:
            try:
                out_bytes = rembg.remove(
                    input_image_bytes,
                    session=self._cloth_session,
                    cloth_category=cloth_cat,
                    cc=cloth_cat
                )
                candidate = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
                alpha = np.array(candidate)[:, :, 3]
                # Ensure candidate has meaningful cloth coverage (> 1.5% of pixels)
                if np.count_nonzero(alpha > 25) > (alpha.size * 0.015):
                    output_image = candidate
            except Exception as e:
                print(f"Cloth segmentation error with cc={cloth_cat}:", e)

        # 2. Fallback to general background removal (for flat-lays, ghost mannequins)
        if output_image is None and self._general_session and rembg is not None:
            try:
                out_bytes = rembg.remove(input_image_bytes, session=self._general_session)
                output_image = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
            except Exception as e:
                print("General background removal error:", e)

        if output_image is None:
            output_image = raw_image.convert("RGBA")

        # 3. Clean up disconnected noise islands (shoes, shadows, stray pixels) and tightly frame
        return self._clean_and_crop(output_image)

    def _clean_and_crop(self, output_image: Image.Image, pad: int = 10) -> Tuple[Image.Image, np.ndarray]:
        alpha_arr = np.array(output_image)[:, :, 3]
        bin_mask = (alpha_arr > 25).astype(np.uint8)

        if bin_mask.sum() < 50:
            alpha_mask = alpha_arr / 255.0
            return output_image, alpha_mask

        # Morphological closing bridges open-weave mesh, knit holes, zippers, and delicate threads
        # so the entire garment forms a unified component rather than getting fragmented.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        closed_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel)

        # Connected components analysis on the bridged mask
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed_mask, connectivity=8)
        if num_labels > 1:
            sorted_comps = sorted(range(1, num_labels), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
            max_label = sorted_comps[0]
            max_area = stats[max_label, cv2.CC_STAT_AREA]
            main_top = stats[max_label, cv2.CC_STAT_TOP]
            main_h = stats[max_label, cv2.CC_STAT_HEIGHT]
            main_bottom = main_top + main_h

            keep_mask = np.zeros_like(bin_mask)
            keep_mask[labels == max_label] = 1

            for i in sorted_comps[1:]:
                c_area = stats[i, cv2.CC_STAT_AREA]
                c_top = stats[i, cv2.CC_STAT_TOP]
                c_h = stats[i, cv2.CC_STAT_HEIGHT]
                c_bottom = c_top + c_h
                vert_gap = max(0, c_top - main_bottom, main_top - c_bottom)
                # Keep components that are part of the garment (proximate to torso)
                if c_area >= max_area * 0.03 and vert_gap < main_h * 0.25:
                    keep_mask[labels == i] = 1

            # Zero out disconnected noise islands from original alpha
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

        alpha_mask = alpha_arr / 255.0
        return output_image, alpha_mask


segmentation_service = GarmentSegmentationService()

