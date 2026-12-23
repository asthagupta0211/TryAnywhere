"""
Garment Anchor Detection Service
Extracts key geometric landmarks from a segmented garment mask for tops, dresses, and bottoms.
"""
from typing import Dict, Any
import numpy as np


class GarmentAnchorService:
    @staticmethod
    def detect_anchors(alpha_mask: np.ndarray, category: str = "upper_body") -> Dict[str, Any]:
        """
        Analyzes the garment's 2D alpha mask and calculates key anchor points:
        - Collar / Neckline center (or waistband center for lower_body)
        - Left & Right shoulder seams (or left & right waist corners for lower_body)
        - Bottom left & right hem
        - Sleeve tips (when sleeves exist)
        - Aspect ratio & bounding box
        Coordinates are normalized to [0.0, 1.0].
        """
        h, w = alpha_mask.shape
        binary = (alpha_mask > 0.1).astype(np.uint8)
        y_indices, x_indices = np.where(binary > 0)

        if len(y_indices) == 0:
            return {
                "collar_center": {"x": 0.5, "y": 0.12},
                "left_shoulder": {"x": 0.25, "y": 0.18},
                "right_shoulder": {"x": 0.75, "y": 0.18},
                "left_hem": {"x": 0.28, "y": 0.92},
                "right_hem": {"x": 0.72, "y": 0.92},
                "bounds": {"min_x": 0, "max_x": w, "min_y": 0, "max_y": h},
                "aspect_ratio": round(float(w / h if h > 0 else 1.0), 4),
            }

        min_y, max_y = int(np.min(y_indices)), int(np.max(y_indices))
        min_x, max_x = int(np.min(x_indices)), int(np.max(x_indices))

        garment_h = max(1, max_y - min_y)
        garment_w = max(1, max_x - min_x)
        aspect_ratio = float(garment_w / garment_h)

        is_lower_body = category == "lower_body"
        is_long_garment = category == "full_body" or aspect_ratio < 0.62

        if is_lower_body:
            # Top waistband zone (top 2% - 10% of pants/skirt)
            top_y_min = min_y + int(garment_h * 0.02)
            top_y_max = min_y + int(garment_h * 0.10)
            top_mask = np.where((y_indices >= top_y_min) & (y_indices <= top_y_max))
            if len(top_mask[0]) > 0:
                txs = x_indices[top_mask]
                left_shoulder_x = float(np.min(txs)) / w
                right_shoulder_x = float(np.max(txs)) / w
                shoulder_y = float((top_y_min + top_y_max) * 0.5) / h
            else:
                left_shoulder_x, right_shoulder_x, shoulder_y = 0.20, 0.80, 0.05

            collar_center_x = round((left_shoulder_x + right_shoulder_x) * 0.5, 4)
            collar_center_y = round(float(min_y) / h, 4)

            hem_y_min = max_y - int(garment_h * 0.08)
            hem_mask = np.where(y_indices >= hem_y_min)
            if len(hem_mask[0]) > 0:
                hxs = x_indices[hem_mask]
                left_hem_x = round(float(np.min(hxs)) / w, 4)
                right_hem_x = round(float(np.max(hxs)) / w, 4)
                hem_y = round(float(max_y) / h, 4)
            else:
                left_hem_x, right_hem_x, hem_y = 0.20, 0.80, 0.98

            return {
                "collar_center": {"x": collar_center_x, "y": collar_center_y},
                "left_shoulder": {"x": round(left_shoulder_x, 4), "y": round(shoulder_y, 4)},
                "right_shoulder": {"x": round(right_shoulder_x, 4), "y": round(shoulder_y, 4)},
                "left_hem": {"x": left_hem_x, "y": hem_y},
                "right_hem": {"x": right_hem_x, "y": hem_y},
                "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
                "aspect_ratio": round(float(w / h), 4),
            }

        # Upper-body or Full-body dress/kurta/gown
        if is_long_garment:
            shoulder_y_min = min_y + int(garment_h * 0.04)
            shoulder_y_max = min_y + int(garment_h * 0.13)
        else:
            shoulder_y_min = min_y + int(garment_h * 0.06)
            shoulder_y_max = min_y + int(garment_h * 0.20)

        shoulder_mask_indices = np.where((y_indices >= shoulder_y_min) & (y_indices <= shoulder_y_max))
        if len(shoulder_mask_indices[0]) > 0:
            shoulder_xs = x_indices[shoulder_mask_indices]
            raw_left_x = float(np.min(shoulder_xs)) / w
            raw_right_x = float(np.max(shoulder_xs)) / w
            shoulder_y = float((shoulder_y_min + shoulder_y_max) / 2) / h
            raw_span = raw_right_x - raw_left_x

            # Constrain wide flared sleeves/raised arms to anatomical shoulder seams
            mid_shoulder_x = (raw_left_x + raw_right_x) / 2.0
            if raw_span > 0.72:
                left_shoulder_x = max(0.14, mid_shoulder_x - 0.28)
                right_shoulder_x = min(0.86, mid_shoulder_x + 0.28)
            elif raw_span < 0.30:
                left_shoulder_x = max(0.16, mid_shoulder_x - 0.25)
                right_shoulder_x = min(0.84, mid_shoulder_x + 0.25)
            else:
                left_shoulder_x = raw_left_x
                right_shoulder_x = raw_right_x
        else:
            left_shoulder_x, right_shoulder_x, shoulder_y = 0.22, 0.78, 0.10

        collar_center_x = round(float((left_shoulder_x + right_shoulder_x) / 2.0), 4)
        center_mask_indices = np.where((x_indices >= int(w * 0.40)) & (x_indices <= int(w * 0.60)))
        if len(center_mask_indices[0]) > 0:
            collar_center_y = round(float(np.min(y_indices[center_mask_indices])) / h, 4)
            collar_center_y = max(0.02, min(shoulder_y - 0.01, collar_center_y))
        else:
            collar_offset_pct = 0.02 if is_long_garment else 0.05
            collar_center_y = round(float(min_y + int(garment_h * collar_offset_pct)) / h, 4)

        # Sleeve zone: check upper torso (only record sleeve if garment extends meaningfully outside shoulder seam)
        sleeve_pct_min = 0.07 if is_long_garment else 0.16
        sleeve_pct_max = 0.26 if is_long_garment else 0.48
        sleeve_y_min = min_y + int(garment_h * sleeve_pct_min)
        sleeve_y_max = min_y + int(garment_h * sleeve_pct_max)
        sleeve_mask = np.where((y_indices >= sleeve_y_min) & (y_indices <= sleeve_y_max))
        sleeve_left = None
        sleeve_right = None
        if len(sleeve_mask[0]) > 0:
            s_xs = x_indices[sleeve_mask]
            s_ys = y_indices[sleeve_mask]
            min_s_x = float(np.min(s_xs)) / w
            max_s_x = float(np.max(s_xs)) / w
            if min_s_x < left_shoulder_x - 0.05:
                idx_l = int(np.argmin(s_xs))
                sleeve_left = {"x": round(min_s_x, 4), "y": round(float(s_ys[idx_l]) / h, 4)}
            if max_s_x > right_shoulder_x + 0.05:
                idx_r = int(np.argmax(s_xs))
                sleeve_right = {"x": round(max_s_x, 4), "y": round(float(s_ys[idx_r]) / h, 4)}

        # Hem zone: bottom 10% of garment
        hem_y_min = max_y - int(garment_h * 0.10)
        hem_mask_indices = np.where(y_indices >= hem_y_min)
        if len(hem_mask_indices[0]) > 0:
            hem_xs = x_indices[hem_mask_indices]
            left_hem_x = round(float(np.min(hem_xs)) / w, 4)
            right_hem_x = round(float(np.max(hem_xs)) / w, 4)
            hem_y = round(float(max_y) / h, 4)
        else:
            left_hem_x, right_hem_x, hem_y = 0.25, 0.75, 0.96

        result: Dict[str, Any] = {
            "collar_center": {"x": collar_center_x, "y": collar_center_y},
            "left_shoulder": {"x": round(left_shoulder_x, 4), "y": round(shoulder_y, 4)},
            "right_shoulder": {"x": round(right_shoulder_x, 4), "y": round(shoulder_y, 4)},
            "left_hem": {"x": left_hem_x, "y": hem_y},
            "right_hem": {"x": right_hem_x, "y": hem_y},
            "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
            "aspect_ratio": round(float(w / h), 4),
        }
        if sleeve_left:
            result["sleeve_left"] = sleeve_left
        if sleeve_right:
            result["sleeve_right"] = sleeve_right
        return result


anchor_service = GarmentAnchorService()
