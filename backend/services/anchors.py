"""
Garment Anchor Detection Service
Extracts key geometric landmarks from a segmented garment mask.
"""
from typing import Dict, Any
import numpy as np


class GarmentAnchorService:
    @staticmethod
    def detect_anchors(alpha_mask: np.ndarray) -> Dict[str, Any]:
        """
        Analyzes the garment's 2D alpha mask and calculates key anchor points:
        - Collar / Neckline center
        - Left & Right shoulder seams
        - Bottom left & right hem
        - Aspect ratio & bounding box
        Coordinates are normalized to [0.0, 1.0].
        """
        h, w = alpha_mask.shape
        binary = (alpha_mask > 0.1).astype(np.uint8)
        
        # Find non-zero indices (garment pixels)
        y_indices, x_indices = np.where(binary > 0)
        
        if len(y_indices) == 0:
            # Fallback for empty mask
            return {
                "collar_center": {"x": 0.5, "y": 0.15},
                "left_shoulder": {"x": 0.25, "y": 0.20},
                "right_shoulder": {"x": 0.75, "y": 0.20},
                "left_hem": {"x": 0.30, "y": 0.90},
                "right_hem": {"x": 0.70, "y": 0.90},
                "bounds": {"min_x": 0, "max_x": w, "min_y": 0, "max_y": h},
                "aspect_ratio": float(w / h if h > 0 else 1.0)
            }
        
        min_y, max_y = int(np.min(y_indices)), int(np.max(y_indices))
        min_x, max_x = int(np.min(x_indices)), int(np.max(x_indices))
        
        garment_h = max_y - min_y
        garment_w = max_x - min_x
        aspect_ratio = float(garment_w / garment_h) if garment_h > 0 else 1.0
        
        # Long garments (dresses, kurtas, coats) vs standard tops
        is_long_garment = aspect_ratio < 0.60

        if is_long_garment:
            shoulder_y_min = min_y + int(garment_h * 0.03)
            shoulder_y_max = min_y + int(garment_h * 0.14)
        else:
            shoulder_y_min = min_y + int(garment_h * 0.06)
            shoulder_y_max = min_y + int(garment_h * 0.22)
        
        shoulder_mask_indices = np.where((y_indices >= shoulder_y_min) & (y_indices <= shoulder_y_max))
        if len(shoulder_mask_indices[0]) > 0:
            shoulder_xs = x_indices[shoulder_mask_indices]
            raw_left_x = float(np.min(shoulder_xs)) / w
            raw_right_x = float(np.max(shoulder_xs)) / w
            shoulder_y = float((shoulder_y_min + shoulder_y_max) / 2) / h
            raw_span = raw_right_x - raw_left_x

            # Standard garment shoulder seam span is ~0.58 - 0.64 of width.
            # If sleeves flare out, raw_span can exceed 0.70. Constrain to anatomical shoulder points.
            mid_shoulder_x = (raw_left_x + raw_right_x) / 2.0
            if raw_span > 0.68:
                left_shoulder_x = max(0.12, mid_shoulder_x - 0.30)
                right_shoulder_x = min(0.88, mid_shoulder_x + 0.30)
            elif raw_span < 0.35:
                left_shoulder_x = max(0.15, mid_shoulder_x - 0.28)
                right_shoulder_x = min(0.85, mid_shoulder_x + 0.28)
            else:
                left_shoulder_x = raw_left_x
                right_shoulder_x = raw_right_x
        else:
            left_shoulder_x, right_shoulder_x, shoulder_y = 0.20, 0.80, 0.10

        # Collar: top center between shoulders
        collar_center_x = round(float((left_shoulder_x + right_shoulder_x) / 2.0), 4)
        
        # Look for collar neckline scoop in the center 35%-65% width
        center_mask_indices = np.where((x_indices >= int(w * 0.38)) & (x_indices <= int(w * 0.62)))
        if len(center_mask_indices[0]) > 0:
            collar_center_y = round(float(np.min(y_indices[center_mask_indices])) / h, 4)
            collar_center_y = max(0.04, min(shoulder_y - 0.015, collar_center_y))
        else:
            collar_offset_pct = 0.02 if is_long_garment else 0.06
            collar_center_y = round(float(min_y + int(garment_h * collar_offset_pct)) / h, 4)

        # Sleeve zone: outermost edges in upper half
        sleeve_pct_min = 0.08 if is_long_garment else 0.20
        sleeve_pct_max = 0.25 if is_long_garment else 0.50
        sleeve_y_min = min_y + int(garment_h * sleeve_pct_min)
        sleeve_y_max = min_y + int(garment_h * sleeve_pct_max)
        sleeve_mask = np.where((y_indices >= sleeve_y_min) & (y_indices <= sleeve_y_max))
        if len(sleeve_mask[0]) > 0:
            s_xs = x_indices[sleeve_mask]
            s_ys = y_indices[sleeve_mask]
            min_s_idx = np.argmin(s_xs)
            max_s_idx = np.argmax(s_xs)
            sleeve_left = {"x": round(float(s_xs[min_s_idx]) / w, 4), "y": round(float(s_ys[min_s_idx]) / h, 4)}
            sleeve_right = {"x": round(float(s_xs[max_s_idx]) / w, 4), "y": round(float(s_ys[max_s_idx]) / h, 4)}
        else:
            sleeve_left = {"x": round(float(min_x) / w, 4), "y": round(float(shoulder_y + 0.15), 4)}
            sleeve_right = {"x": round(float(max_x) / w, 4), "y": round(float(shoulder_y + 0.15), 4)}

        # Chest center: midpoint between shoulders and mid-torso
        chest_center_x = collar_center_x
        chest_pct = 0.08 if is_long_garment else 0.20
        chest_center_y = round(float(shoulder_y + (garment_h * chest_pct) / h), 4)

        # Hem zone: bottom 12% of garment
        hem_y_min = max_y - int(garment_h * 0.12)
        hem_mask_indices = np.where(y_indices >= hem_y_min)
        if len(hem_mask_indices[0]) > 0:
            hem_xs = x_indices[hem_mask_indices]
            left_hem_x = round(float(np.min(hem_xs)) / w, 4)
            right_hem_x = round(float(np.max(hem_xs)) / w, 4)
            hem_y = round(float(max_y) / h, 4)
        else:
            left_hem_x, right_hem_x, hem_y = 0.25, 0.75, 0.96

        return {
            "collar_center": {"x": collar_center_x, "y": collar_center_y},
            "left_shoulder": {"x": round(left_shoulder_x, 4), "y": round(shoulder_y, 4)},
            "right_shoulder": {"x": round(right_shoulder_x, 4), "y": round(shoulder_y, 4)},
            "chest_center": {"x": chest_center_x, "y": chest_center_y},
            "left_hem": {"x": left_hem_x, "y": hem_y},
            "right_hem": {"x": right_hem_x, "y": hem_y},
            "sleeve_left": sleeve_left,
            "sleeve_right": sleeve_right,
            "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
            "aspect_ratio": round(float(w / h), 4)
        }


anchor_service = GarmentAnchorService()

