"""
Generate high-fidelity transparent PNG garment assets for presets.
Creates realistic garments with alpha transparency, collar bands, sleeves, and contours,
and automatically extracts exact anchor points.
"""
import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend", "public", "garments")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def draw_tshirt(color=(25, 27, 34), accent=(50, 55, 68), logo_text="TRY ANYWHERE"):
    """Creates a realistic, high-resolution t-shirt with transparent background."""
    width, height = 800, 900
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Key contour points for a standard t-shirt
    # Top collar notch: (400, 110)
    # Left neck / shoulder seam: (320, 100)
    # Right neck / shoulder seam: (480, 100)
    # Left shoulder tip: (160, 190)
    # Left sleeve outer: (70, 310)
    # Left sleeve cuff: (150, 370)
    # Left armpit: (250, 310)
    # Left torso hem: (240, 780)
    # Bottom hem center: (400, 800)
    # Right torso hem: (560, 780)
    # Right armpit: (550, 310)
    # Right sleeve cuff: (650, 370)
    # Right sleeve outer: (730, 310)
    # Right shoulder tip: (640, 190)

    tshirt_body = [
        (320, 105),
        (230, 135),
        (160, 185),
        (70, 310),
        (140, 370),
        (245, 305),
        (240, 780),
        (320, 795),
        (400, 800),
        (480, 795),
        (560, 780),
        (555, 305),
        (660, 370),
        (730, 310),
        (640, 185),
        (570, 135),
        (480, 105),
        # Collar curve (concave)
        (440, 135),
        (400, 145),
        (360, 135),
    ]

    # Fill base garment shape
    draw.polygon(tshirt_body, fill=color + (255,))

    # Add gradient shading / subtle lighting
    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)

    # Torso chest highlight (subtle soft light)
    for r in range(120, 0, -10):
        alpha = int(12 * (1 - r / 120))
        shade_draw.ellipse(
            [400 - r * 1.5, 380 - r, 400 + r * 1.5, 380 + r],
            fill=(255, 255, 255, alpha)
        )

    # Torso side crease shadows
    shade_draw.line([(245, 320), (250, 760)], fill=(0, 0, 0, 45), width=8)
    shade_draw.line([(555, 320), (550, 760)], fill=(0, 0, 0, 45), width=8)

    # Sleeve seam folds
    shade_draw.line([(245, 305), (190, 200)], fill=(0, 0, 0, 50), width=4)
    shade_draw.line([(555, 305), (610, 200)], fill=(0, 0, 0, 50), width=4)

    # Collar ribbed band (curved)
    collar_points = [
        (320, 105), (350, 125), (400, 135), (450, 125), (480, 105),
        (475, 118), (445, 148), (400, 158), (355, 148), (325, 118)
    ]
    shade_draw.polygon(collar_points, fill=accent + (255,))
    shade_draw.line([(320, 105), (350, 125), (400, 135), (450, 125), (480, 105)], fill=(0, 0, 0, 80), width=3)
    shade_draw.line([(325, 118), (355, 148), (400, 158), (445, 148), (475, 118)], fill=accent + (255,), width=2)

    # Sleeve hems
    shade_draw.line([(70, 310), (140, 370)], fill=(0, 0, 0, 60), width=4)
    shade_draw.line([(730, 310), (660, 370)], fill=(0, 0, 0, 60), width=4)

    # Bottom hem double stitch
    shade_draw.line([(240, 770), (560, 770)], fill=(0, 0, 0, 40), width=2)
    shade_draw.line([(240, 775), (560, 775)], fill=(255, 255, 255, 25), width=1)

    # Optional chest minimal emblem / typography
    if logo_text:
        # Minimalist chest logo
        shade_draw.rectangle([360, 320, 440, 323], fill=(255, 255, 255, 80))

    # Mask shading by base garment alpha
    img = Image.alpha_composite(img, shade)

    # Trim empty borders with dynamic padding
    alpha = np.array(img)[:, :, 3]
    y_idx, x_idx = np.where(alpha > 10)
    min_x, max_x = int(x_idx.min()), int(x_idx.max())
    min_y, max_y = int(y_idx.min()), int(y_idx.max())

    cropped = img.crop((min_x, min_y, max_x, max_y))
    crop_w, crop_h = cropped.size

    # Calculate exact normalized anchors relative to cropped bounds
    anchors = {
        "collar_center": {
            "x": round((400 - min_x) / crop_w, 4),
            "y": round((145 - min_y) / crop_h, 4)
        },
        "left_shoulder": {
            "x": round((200 - min_x) / crop_w, 4),
            "y": round((155 - min_y) / crop_h, 4)
        },
        "right_shoulder": {
            "x": round((600 - min_x) / crop_w, 4),
            "y": round((155 - min_y) / crop_h, 4)
        },
        "left_hem": {
            "x": round((240 - min_x) / crop_w, 4),
            "y": round((780 - min_y) / crop_h, 4)
        },
        "right_hem": {
            "x": round((560 - min_x) / crop_w, 4),
            "y": round((780 - min_y) / crop_h, 4)
        },
        "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "aspect_ratio": round(crop_w / crop_h, 4)
    }

    return cropped, anchors


def draw_hoodie(color=(160, 28, 45), accent=(110, 18, 30)):
    """Creates a realistic hoodie with kangaroo pocket and hood collar."""
    width, height = 800, 900
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    hoodie_body = [
        (300, 110),
        (210, 140),
        (130, 200),
        (40, 360),
        (130, 420),
        (230, 330),
        (225, 800),
        (320, 815),
        (400, 820),
        (480, 815),
        (575, 800),
        (570, 330),
        (670, 420),
        (760, 360),
        (670, 200),
        (590, 140),
        (500, 110),
        # Hood inner neckline
        (460, 140),
        (400, 160),
        (340, 140),
    ]

    draw.polygon(hoodie_body, fill=color + (255,))

    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)

    # Kangaroo pocket
    pocket = [
        (280, 520), (330, 500), (470, 500), (520, 520),
        (540, 710), (260, 710)
    ]
    shade_draw.polygon(pocket, fill=accent + (255,))
    shade_draw.line(pocket + [(280, 520)], fill=(0, 0, 0, 70), width=3)

    # Hood crossover collar
    hood_neck = [
        (300, 110), (370, 175), (400, 180), (430, 175), (500, 110),
        (470, 85), (400, 75), (330, 85)
    ]
    shade_draw.polygon(hood_neck, fill=accent + (255,))
    shade_draw.line(hood_neck, fill=(0, 0, 0, 80), width=3)

    # Drawstrings
    shade_draw.line([(385, 175), (385, 310)], fill=(240, 240, 240, 230), width=5)
    shade_draw.line([(415, 175), (415, 290)], fill=(240, 240, 240, 230), width=5)
    # Aglets
    shade_draw.rectangle([382, 310, 388, 325], fill=(210, 180, 120, 255))
    shade_draw.rectangle([412, 290, 418, 305], fill=(210, 180, 120, 255))

    # Ribbed bottom hem band
    shade_draw.rectangle([225, 780, 575, 815], fill=accent + (200,))

    img = Image.alpha_composite(img, shade)

    alpha = np.array(img)[:, :, 3]
    y_idx, x_idx = np.where(alpha > 10)
    min_x, max_x = int(x_idx.min()), int(x_idx.max())
    min_y, max_y = int(y_idx.min()), int(y_idx.max())

    cropped = img.crop((min_x, min_y, max_x, max_y))
    crop_w, crop_h = cropped.size

    anchors = {
        "collar_center": {
            "x": round((400 - min_x) / crop_w, 4),
            "y": round((160 - min_y) / crop_h, 4)
        },
        "left_shoulder": {
            "x": round((180 - min_x) / crop_w, 4),
            "y": round((165 - min_y) / crop_h, 4)
        },
        "right_shoulder": {
            "x": round((620 - min_x) / crop_w, 4),
            "y": round((165 - min_y) / crop_h, 4)
        },
        "left_hem": {
            "x": round((225 - min_x) / crop_w, 4),
            "y": round((800 - min_y) / crop_h, 4)
        },
        "right_hem": {
            "x": round((575 - min_x) / crop_w, 4),
            "y": round((800 - min_y) / crop_h, 4)
        },
        "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "aspect_ratio": round(crop_w / crop_h, 4)
    }

    return cropped, anchors


def draw_jacket(color=(42, 68, 98), accent=(32, 52, 76)):
    """Creates a classic vintage denim jacket with lapel collar, pockets and buttons."""
    width, height = 800, 900
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    jacket_body = [
        (310, 110),
        (220, 140),
        (140, 200),
        (50, 360),
        (135, 410),
        (235, 320),
        (230, 780),
        (320, 790),
        (400, 795),
        (480, 790),
        (570, 780),
        (565, 320),
        (665, 410),
        (750, 360),
        (660, 200),
        (580, 140),
        (490, 110),
        # Lapel cutout notch
        (450, 150),
        (400, 170),
        (350, 150),
    ]

    draw.polygon(jacket_body, fill=color + (255,))

    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)

    # Lapel collar flaps
    left_lapel = [(310, 110), (370, 180), (330, 250), (280, 170)]
    right_lapel = [(490, 110), (430, 180), (470, 250), (520, 170)]
    shade_draw.polygon(left_lapel, fill=(54, 86, 122, 255))
    shade_draw.polygon(right_lapel, fill=(54, 86, 122, 255))
    shade_draw.line(left_lapel + [(310, 110)], fill=(20, 35, 55, 180), width=2)
    shade_draw.line(right_lapel + [(490, 110)], fill=(20, 35, 55, 180), width=2)

    # Center vertical placket with brass buttons
    shade_draw.rectangle([390, 170, 410, 780], fill=(32, 52, 76, 255))
    shade_draw.line([(390, 170), (390, 780)], fill=(210, 160, 80, 160), width=2)
    shade_draw.line([(410, 170), (410, 780)], fill=(210, 160, 80, 160), width=2)

    for btn_y in range(230, 770, 90):
        # Brass metal button
        shade_draw.ellipse([394, btn_y, 406, btn_y + 12], fill=(212, 175, 55, 255))
        shade_draw.ellipse([396, btn_y + 2, 404, btn_y + 10], fill=(160, 120, 30, 255))

    # Dual flap chest pockets with contrast orange stitching
    # Left pocket
    shade_draw.rectangle([270, 310, 350, 400], fill=(36, 58, 85, 255))
    shade_draw.polygon([(265, 310), (310, 335), (355, 310)], fill=(48, 76, 108, 255))
    shade_draw.line([(265, 310), (310, 335), (355, 310)], fill=(210, 150, 60, 200), width=2)
    shade_draw.ellipse([305, 320, 315, 330], fill=(212, 175, 55, 255))

    # Right pocket
    shade_draw.rectangle([450, 310, 530, 400], fill=(36, 58, 85, 255))
    shade_draw.polygon([(445, 310), (490, 335), (535, 310)], fill=(48, 76, 108, 255))
    shade_draw.line([(445, 310), (490, 335), (535, 310)], fill=(210, 150, 60, 200), width=2)
    shade_draw.ellipse([485, 320, 495, 330], fill=(212, 175, 55, 255))

    # Bottom waistband
    shade_draw.rectangle([230, 755, 570, 785], fill=(30, 48, 70, 255))
    shade_draw.line([(230, 755), (570, 755)], fill=(210, 150, 60, 180), width=2)

    img = Image.alpha_composite(img, shade)

    alpha = np.array(img)[:, :, 3]
    y_idx, x_idx = np.where(alpha > 10)
    min_x, max_x = int(x_idx.min()), int(x_idx.max())
    min_y, max_y = int(y_idx.min()), int(y_idx.max())

    cropped = img.crop((min_x, min_y, max_x, max_y))
    crop_w, crop_h = cropped.size

    anchors = {
        "collar_center": {
            "x": round((400 - min_x) / crop_w, 4),
            "y": round((170 - min_y) / crop_h, 4)
        },
        "left_shoulder": {
            "x": round((180 - min_x) / crop_w, 4),
            "y": round((170 - min_y) / crop_h, 4)
        },
        "right_shoulder": {
            "x": round((620 - min_x) / crop_w, 4),
            "y": round((170 - min_y) / crop_h, 4)
        },
        "left_hem": {
            "x": round((230 - min_x) / crop_w, 4),
            "y": round((780 - min_y) / crop_h, 4)
        },
        "right_hem": {
            "x": round((570 - min_x) / crop_w, 4),
            "y": round((780 - min_y) / crop_h, 4)
        },
        "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "aspect_ratio": round(crop_w / crop_h, 4)
    }

    return cropped, anchors


def draw_bomber(color=(48, 64, 46), accent=(34, 45, 32)):
    """Creates an urban olive military flight bomber jacket with metallic zipper."""
    width, height = 800, 900
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bomber_body = [
        (330, 115),
        (230, 140),
        (130, 210),
        (35, 370),
        (125, 425),
        (225, 325),
        (220, 780),
        (320, 795),
        (400, 800),
        (480, 795),
        (580, 780),
        (575, 325),
        (675, 425),
        (765, 370),
        (670, 210),
        (570, 140),
        (470, 115),
        # Ribbed baseball neck curve
        (435, 145),
        (400, 155),
        (365, 145),
    ]

    draw.polygon(bomber_body, fill=color + (255,))

    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)

    # Baseball ribbed collar
    rib_collar = [
        (330, 115), (365, 145), (400, 155), (435, 145), (470, 115),
        (460, 95), (400, 85), (340, 95)
    ]
    shade_draw.polygon(rib_collar, fill=(28, 38, 26, 255))
    shade_draw.line(rib_collar + [(330, 115)], fill=(15, 20, 14, 180), width=2)

    # Heavy industrial metal center zipper
    shade_draw.rectangle([394, 155, 406, 780], fill=(70, 75, 72, 255))
    # Zipper teeth pattern
    for zy in range(160, 775, 8):
        shade_draw.line([(393, zy), (407, zy)], fill=(180, 185, 182, 255), width=2)
    # Zipper puller
    shade_draw.rectangle([390, 260, 410, 290], fill=(210, 175, 60, 255))
    shade_draw.ellipse([395, 280, 405, 305], fill=(210, 175, 60, 255))

    # Left sleeve flight pocket with red ribbon tag
    shade_draw.rectangle([65, 270, 115, 340], fill=(36, 48, 34, 255))
    shade_draw.line([(65, 285), (115, 285)], fill=(190, 190, 190, 255), width=3)
    # Red "REMOVE BEFORE FLIGHT" tag
    shade_draw.rectangle([80, 310, 96, 385], fill=(220, 25, 35, 255))
    shade_draw.ellipse([85, 305, 91, 315], fill=(240, 240, 240, 255))

    # Slanted flap waist pockets
    # Left pocket
    shade_draw.polygon([(245, 570), (325, 520), (335, 545), (255, 595)], fill=(32, 44, 30, 255))
    # Right pocket
    shade_draw.polygon([(555, 570), (475, 520), (465, 545), (545, 595)], fill=(32, 44, 30, 255))

    # Ribbed waistband
    shade_draw.rectangle([220, 760, 580, 795], fill=(28, 38, 26, 255))
    shade_draw.line([(220, 760), (580, 760)], fill=(15, 20, 14, 180), width=2)

    img = Image.alpha_composite(img, shade)

    alpha = np.array(img)[:, :, 3]
    y_idx, x_idx = np.where(alpha > 10)
    min_x, max_x = int(x_idx.min()), int(x_idx.max())
    min_y, max_y = int(y_idx.min()), int(y_idx.max())

    cropped = img.crop((min_x, min_y, max_x, max_y))
    crop_w, crop_h = cropped.size

    anchors = {
        "collar_center": {
            "x": round((400 - min_x) / crop_w, 4),
            "y": round((155 - min_y) / crop_h, 4)
        },
        "left_shoulder": {
            "x": round((180 - min_x) / crop_w, 4),
            "y": round((165 - min_y) / crop_h, 4)
        },
        "right_shoulder": {
            "x": round((620 - min_x) / crop_w, 4),
            "y": round((165 - min_y) / crop_h, 4)
        },
        "left_hem": {
            "x": round((220 - min_x) / crop_w, 4),
            "y": round((780 - min_y) / crop_h, 4)
        },
        "right_hem": {
            "x": round((580 - min_x) / crop_w, 4),
            "y": round((780 - min_y) / crop_h, 4)
        },
        "bounds": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "aspect_ratio": round(crop_w / crop_h, 4)
    }

    return cropped, anchors


def draw_cyber_tee():
    """Creates a cyberpunk dark streetwear tee with neon holographic chest graphics."""
    base, anchors = draw_tshirt(color=(16, 18, 22), accent=(28, 32, 40), logo_text=None)
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Neon geometric chest artwork
    cx, cy = int(w * 0.5), int(h * 0.42)
    # Outer diamond
    d.polygon([(cx, cy - 65), (cx + 65, cy), (cx, cy + 65), (cx - 65, cy)], outline=(0, 240, 255, 220), width=4)
    # Inner polygon
    d.polygon([(cx, cy - 40), (cx + 40, cy), (cx, cy + 40), (cx - 40, cy)], outline=(255, 0, 128, 220), width=3)
    # Tech lines
    d.line([(cx - 95, cy), (cx + 95, cy)], fill=(0, 240, 255, 180), width=2)
    d.line([(cx, cy - 85), (cx, cy + 85)], fill=(255, 0, 128, 180), width=2)
    # Accent text bar
    d.rectangle([cx - 50, cy + 80, cx + 50, cy + 86], fill=(0, 240, 255, 230))

    final_img = Image.alpha_composite(base, overlay)
    return final_img, anchors


def draw_tshirt_back(color=(25, 27, 34), accent=(50, 55, 68)):
    """Creates back view of a t-shirt with higher nape neckline and subtle spine/shoulder-blade drape."""
    width, height = 800, 900
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    tshirt_body = [
        (320, 105),
        (230, 135),
        (160, 185),
        (70, 310),
        (140, 370),
        (245, 305),
        (240, 780),
        (320, 795),
        (400, 800),
        (480, 795),
        (560, 780),
        (555, 305),
        (660, 370),
        (730, 310),
        (640, 185),
        (570, 135),
        (480, 105),
        (440, 114),
        (400, 117),
        (360, 114),
    ]
    draw.polygon(tshirt_body, fill=color + (255,))

    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)

    # Subtle shoulder-blade highlights & spine crease
    for r in range(70, 0, -10):
        alpha = int(10 * (1 - r / 70))
        shade_draw.ellipse([300 - r, 250 - r, 300 + r, 250 + r], fill=(255, 255, 255, alpha))
        shade_draw.ellipse([500 - r, 250 - r, 500 + r, 250 + r], fill=(255, 255, 255, alpha))
    shade_draw.line([(400, 140), (400, 760)], fill=(0, 0, 0, 22), width=10)
    shade_draw.line([(245, 320), (250, 760)], fill=(0, 0, 0, 45), width=8)
    shade_draw.line([(555, 320), (550, 760)], fill=(0, 0, 0, 45), width=8)

    # Back ribbed collar band (higher nape curve)
    collar_points = [
        (320, 105), (360, 114), (400, 117), (440, 114), (480, 105),
        (476, 116), (440, 128), (400, 131), (360, 128), (324, 116)
    ]
    shade_draw.polygon(collar_points, fill=accent + (255,))
    shade_draw.line([(320, 105), (360, 114), (400, 117), (440, 114), (480, 105)], fill=(0, 0, 0, 70), width=2)

    # Sleeve & bottom hems
    shade_draw.line([(70, 310), (140, 370)], fill=(0, 0, 0, 60), width=4)
    shade_draw.line([(730, 310), (660, 370)], fill=(0, 0, 0, 60), width=4)
    shade_draw.line([(240, 770), (560, 770)], fill=(0, 0, 0, 40), width=2)

    img = Image.alpha_composite(img, shade)
    alpha = np.array(img)[:, :, 3]
    y_idx, x_idx = np.where(alpha > 10)
    min_x, max_x = int(x_idx.min()), int(x_idx.max())
    min_y, max_y = int(y_idx.min()), int(y_idx.max())
    return img.crop((min_x, min_y, max_x, max_y))


def draw_cyber_tee_back():
    """Creates back view of the cyberpunk tee with spine tech strip."""
    base = draw_tshirt_back(color=(16, 18, 22), accent=(28, 32, 40))
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    cx = int(w * 0.5)
    d.line([(cx, int(h * 0.16)), (cx, int(h * 0.62))], fill=(0, 240, 255, 160), width=3)
    d.rectangle([cx - 28, int(h * 0.22), cx + 28, int(h * 0.24)], fill=(255, 0, 128, 200))
    d.rectangle([cx - 18, int(h * 0.62), cx + 18, int(h * 0.64)], fill=(0, 240, 255, 200))
    return Image.alpha_composite(base, overlay)


def draw_hoodie_back(color=(160, 28, 45), accent=(110, 18, 30)):
    """Creates back view of the hoodie with a draped back hood and clean back panel."""
    width, height = 800, 900
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    hoodie_body = [
        (300, 110),
        (210, 140),
        (130, 200),
        (40, 360),
        (130, 420),
        (230, 330),
        (225, 800),
        (320, 815),
        (400, 820),
        (480, 815),
        (575, 800),
        (570, 330),
        (670, 420),
        (760, 360),
        (670, 200),
        (590, 140),
        (500, 110),
        (400, 90),
    ]
    draw.polygon(hoodie_body, fill=color + (255,))

    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)

    # Draped back hood resting over upper back
    hood_drape = [
        (305, 108), (330, 74), (400, 72), (470, 74), (495, 108),
        (515, 225), (465, 315), (400, 335), (335, 315), (285, 225)
    ]
    shade_draw.polygon(hood_drape, fill=accent + (255,))
    shade_draw.line(hood_drape + [(305, 108)], fill=(0, 0, 0, 95), width=3)
    shade_draw.line([(400, 74), (400, 333)], fill=(0, 0, 0, 65), width=3)

    # Ribbed bottom hem band
    shade_draw.rectangle([225, 780, 575, 815], fill=accent + (200,))
    shade_draw.line([(230, 340), (235, 775)], fill=(0, 0, 0, 40), width=7)
    shade_draw.line([(570, 340), (565, 775)], fill=(0, 0, 0, 40), width=7)

    img = Image.alpha_composite(img, shade)
    alpha = np.array(img)[:, :, 3]
    y_idx, x_idx = np.where(alpha > 10)
    min_x, max_x = int(x_idx.min()), int(x_idx.max())
    min_y, max_y = int(y_idx.min()), int(y_idx.max())
    return img.crop((min_x, min_y, max_x, max_y))


def draw_jacket_back(color=(42, 68, 98), accent=(32, 52, 76)):
    """Creates back view of the denim jacket with western yoke, vertical seams, and waist tabs."""
    width, height = 800, 900
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    jacket_body = [
        (310, 110),
        (220, 140),
        (140, 200),
        (50, 360),
        (135, 410),
        (235, 320),
        (230, 780),
        (320, 790),
        (400, 795),
        (480, 790),
        (570, 780),
        (565, 320),
        (665, 410),
        (750, 360),
        (660, 200),
        (580, 140),
        (490, 110),
        (400, 118),
    ]
    draw.polygon(jacket_body, fill=color + (255,))

    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)

    # Back collar fold
    shade_draw.polygon([(310, 110), (400, 118), (490, 110), (475, 145), (400, 152), (325, 145)], fill=(54, 86, 122, 255))
    # Horizontal western back yoke seam
    shade_draw.line([(200, 245), (400, 260), (600, 245)], fill=(210, 150, 60, 190), width=3)
    # Two vertical back panel seams
    shade_draw.line([(315, 252), (295, 755)], fill=(210, 150, 60, 175), width=2)
    shade_draw.line([(485, 252), (505, 755)], fill=(210, 150, 60, 175), width=2)
    # Bottom waistband & side cinch tabs
    shade_draw.rectangle([230, 755, 570, 785], fill=accent + (255,))
    shade_draw.line([(230, 755), (570, 755)], fill=(210, 150, 60, 180), width=2)
    shade_draw.rectangle([240, 760, 275, 780], fill=(54, 86, 122, 255))
    shade_draw.rectangle([525, 760, 560, 780], fill=(54, 86, 122, 255))

    img = Image.alpha_composite(img, shade)
    alpha = np.array(img)[:, :, 3]
    y_idx, x_idx = np.where(alpha > 10)
    min_x, max_x = int(x_idx.min()), int(x_idx.max())
    min_y, max_y = int(y_idx.min()), int(y_idx.max())
    return img.crop((min_x, min_y, max_x, max_y))


def draw_bomber_back(color=(48, 64, 46), accent=(34, 45, 32)):
    """Creates back view of the olive bomber jacket with clean center back seam."""
    width, height = 800, 900
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bomber_body = [
        (330, 115),
        (230, 140),
        (130, 210),
        (35, 370),
        (125, 425),
        (225, 325),
        (220, 780),
        (320, 795),
        (400, 800),
        (480, 795),
        (580, 780),
        (575, 325),
        (675, 425),
        (765, 370),
        (670, 210),
        (570, 140),
        (470, 115),
        (400, 120),
    ]
    draw.polygon(bomber_body, fill=color + (255,))

    shade = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)

    # Ribbed back collar
    rib_collar = [(330, 115), (400, 122), (470, 115), (460, 92), (400, 85), (340, 92)]
    shade_draw.polygon(rib_collar, fill=(28, 38, 26, 255))
    # Subtle center back seam & shoulder ruching
    shade_draw.line([(400, 122), (400, 760)], fill=accent + (180,), width=3)
    shade_draw.line([(230, 200), (225, 325)], fill=accent + (160,), width=3)
    shade_draw.line([(570, 200), (575, 325)], fill=accent + (160,), width=3)
    # Ribbed waistband
    shade_draw.rectangle([220, 760, 580, 795], fill=(28, 38, 26, 255))
    shade_draw.line([(220, 760), (580, 760)], fill=(15, 20, 14, 180), width=2)

    img = Image.alpha_composite(img, shade)
    alpha = np.array(img)[:, :, 3]
    y_idx, x_idx = np.where(alpha > 10)
    min_x, max_x = int(x_idx.min()), int(x_idx.max())
    min_y, max_y = int(y_idx.min()), int(y_idx.max())
    return img.crop((min_x, min_y, max_x, max_y))


def main():
    presets_meta = []

    # 1. Classic Matte Black Tee
    img_black, anchors_black = draw_tshirt(color=(22, 24, 29), accent=(38, 42, 50))
    path_black = os.path.join(OUTPUT_DIR, "black_tee.png")
    img_black.save(path_black, "PNG")
    draw_tshirt_back(color=(22, 24, 29), accent=(38, 42, 50)).save(
        os.path.join(OUTPUT_DIR, "black_tee_back.png"), "PNG"
    )
    print(f"Saved {path_black} ({img_black.size}) + back")
    presets_meta.append({
        "name": "Classic Black Tee",
        "category_tag": "Tops",
        "meta": {
            "garment_id": "preset_black_tee",
            "image_url": "/garments/black_tee.png",
            "back_image_url": "/garments/black_tee_back.png",
            "back_view_source": "estimated",
            "category": "upper_body",
            "anchors": anchors_black,
            "aspect_ratio": anchors_black["aspect_ratio"]
        }
    })

    # 2. Clean Minimal White Tee
    img_white, anchors_white = draw_tshirt(color=(242, 244, 247), accent=(215, 220, 228))
    path_white = os.path.join(OUTPUT_DIR, "white_tee.png")
    img_white.save(path_white, "PNG")
    draw_tshirt_back(color=(242, 244, 247), accent=(215, 220, 228)).save(
        os.path.join(OUTPUT_DIR, "white_tee_back.png"), "PNG"
    )
    print(f"Saved {path_white} ({img_white.size}) + back")
    presets_meta.append({
        "name": "Clean White Tee",
        "category_tag": "Tops",
        "meta": {
            "garment_id": "preset_white_tee",
            "image_url": "/garments/white_tee.png",
            "back_image_url": "/garments/white_tee_back.png",
            "back_view_source": "estimated",
            "category": "upper_body",
            "anchors": anchors_white,
            "aspect_ratio": anchors_white["aspect_ratio"]
        }
    })

    # 3. Navy Athletic Tee
    img_navy, anchors_navy = draw_tshirt(color=(18, 34, 62), accent=(28, 52, 92))
    path_navy = os.path.join(OUTPUT_DIR, "navy_tee.png")
    img_navy.save(path_navy, "PNG")
    draw_tshirt_back(color=(18, 34, 62), accent=(28, 52, 92)).save(
        os.path.join(OUTPUT_DIR, "navy_tee_back.png"), "PNG"
    )
    print(f"Saved {path_navy} ({img_navy.size}) + back")
    presets_meta.append({
        "name": "Navy Blue Tee",
        "category_tag": "Tops",
        "meta": {
            "garment_id": "preset_navy_tee",
            "image_url": "/garments/navy_tee.png",
            "back_image_url": "/garments/navy_tee_back.png",
            "back_view_source": "estimated",
            "category": "upper_body",
            "anchors": anchors_navy,
            "aspect_ratio": anchors_navy["aspect_ratio"]
        }
    })

    # 4. Cyberpunk Neon Graphic Tee
    img_cyber, anchors_cyber = draw_cyber_tee()
    path_cyber = os.path.join(OUTPUT_DIR, "cyber_tee.png")
    img_cyber.save(path_cyber, "PNG")
    draw_cyber_tee_back().save(
        os.path.join(OUTPUT_DIR, "cyber_tee_back.png"), "PNG"
    )
    print(f"Saved {path_cyber} ({img_cyber.size}) + back")
    presets_meta.append({
        "name": "Cyberpunk Graphic Tee",
        "category_tag": "Tops",
        "meta": {
            "garment_id": "preset_cyber_tee",
            "image_url": "/garments/cyber_tee.png",
            "back_image_url": "/garments/cyber_tee_back.png",
            "back_view_source": "estimated",
            "category": "upper_body",
            "anchors": anchors_cyber,
            "aspect_ratio": anchors_cyber["aspect_ratio"]
        }
    })

    # 5. Crimson Streetwear Hoodie
    img_hoodie, anchors_hoodie = draw_hoodie()
    path_hoodie = os.path.join(OUTPUT_DIR, "crimson_hoodie.png")
    img_hoodie.save(path_hoodie, "PNG")
    draw_hoodie_back().save(
        os.path.join(OUTPUT_DIR, "crimson_hoodie_back.png"), "PNG"
    )
    print(f"Saved {path_hoodie} ({img_hoodie.size}) + back")
    presets_meta.append({
        "name": "Crimson Hoodie",
        "category_tag": "Outerwear",
        "meta": {
            "garment_id": "preset_crimson_hoodie",
            "image_url": "/garments/crimson_hoodie.png",
            "back_image_url": "/garments/crimson_hoodie_back.png",
            "back_view_source": "estimated",
            "category": "upper_body",
            "anchors": anchors_hoodie,
            "aspect_ratio": anchors_hoodie["aspect_ratio"]
        }
    })

    # 6. Vintage Washed Denim Jacket
    img_jacket, anchors_jacket = draw_jacket()
    path_jacket = os.path.join(OUTPUT_DIR, "denim_jacket.png")
    img_jacket.save(path_jacket, "PNG")
    draw_jacket_back().save(
        os.path.join(OUTPUT_DIR, "denim_jacket_back.png"), "PNG"
    )
    print(f"Saved {path_jacket} ({img_jacket.size}) + back")
    presets_meta.append({
        "name": "Vintage Denim Jacket",
        "category_tag": "Outerwear",
        "meta": {
            "garment_id": "preset_denim_jacket",
            "image_url": "/garments/denim_jacket.png",
            "back_image_url": "/garments/denim_jacket_back.png",
            "back_view_source": "estimated",
            "category": "upper_body",
            "anchors": anchors_jacket,
            "aspect_ratio": anchors_jacket["aspect_ratio"]
        }
    })

    # 7. Urban Olive Bomber Jacket
    img_bomber, anchors_bomber = draw_bomber()
    path_bomber = os.path.join(OUTPUT_DIR, "olive_bomber.png")
    img_bomber.save(path_bomber, "PNG")
    draw_bomber_back().save(
        os.path.join(OUTPUT_DIR, "olive_bomber_back.png"), "PNG"
    )
    print(f"Saved {path_bomber} ({img_bomber.size}) + back")
    presets_meta.append({
        "name": "Urban Olive Bomber",
        "category_tag": "Outerwear",
        "meta": {
            "garment_id": "preset_olive_bomber",
            "image_url": "/garments/olive_bomber.png",
            "back_image_url": "/garments/olive_bomber_back.png",
            "back_view_source": "estimated",
            "category": "upper_body",
            "anchors": anchors_bomber,
            "aspect_ratio": anchors_bomber["aspect_ratio"]
        }
    })

    # Save presets JSON
    json_path = os.path.join(OUTPUT_DIR, "presets.json")
    with open(json_path, "w") as f:
        json.dump(presets_meta, f, indent=2)
    print(f"Saved presets metadata to {json_path}")


if __name__ == "__main__":
    main()

