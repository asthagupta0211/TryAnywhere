"""
Garment API Router
Endpoints for uploading product images, submitting shopping URLs,
and retrieving segmented front & back garment assets with anchor keypoints.
"""
import uuid
import json
from typing import Optional, List, Dict
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from config import settings
from services.segmentation import segmentation_service
from services.anchors import anchor_service
from services.scraper import scraper_service

router = APIRouter(prefix="/garments", tags=["Garments"])


class ExtractFromUrlRequest(BaseModel):
    url: str
    category: str = "auto"


class GarmentResponse(BaseModel):
    garment_id: str
    image_url: str
    back_image_url: Optional[str] = None
    category: str
    anchors: dict
    back_anchors: Optional[dict] = None
    back_view_source: str = "estimated"
    aspect_ratio: float


@router.post("/from-url", response_model=GarmentResponse)
async def process_from_url(payload: ExtractFromUrlRequest):
    print(f"\n[FROM-URL] Processing request for URL: {payload.url} (category={payload.category})")
    candidates, err_reason = await scraper_service.fetch_front_and_back_candidates(payload.url, max_images=3)
    if not candidates:
        detail = err_reason or "Could not fetch or decode a valid product image from the provided URL."
        print(f"[FROM-URL] Failed for {payload.url}: {detail}")
        raise HTTPException(status_code=400, detail=detail)

    print(f"[FROM-URL] Fetched {len(candidates)} candidate image(s) from {payload.url}")
    return _process_and_store_garment(candidates[0]["bytes"], payload.category, candidates=candidates)


@router.post("/upload", response_model=GarmentResponse)
async def process_upload(file: UploadFile = File(...), category: str = Form("auto")):
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    return _process_and_store_garment(contents, category)


@router.get("/presets")
async def get_presets():
    presets_file = settings.BASE_DIR.parent / "frontend" / "public" / "garments" / "presets.json"
    if presets_file.exists():
        with open(presets_file, "r") as f:
            return json.load(f)
    return []


@router.get("/{garment_id}/image")
async def get_garment_image(garment_id: str):
    image_path = settings.GARMENT_CACHE_DIR / f"{garment_id}.png"
    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Garment image not found.")
    return FileResponse(image_path, media_type="image/png")


@router.get("/{garment_id}/back-image")
async def get_garment_back_image(garment_id: str):
    back_path = settings.GARMENT_CACHE_DIR / f"{garment_id}_back.png"
    if not back_path.exists():
        raise HTTPException(status_code=404, detail="Back garment image not found.")
    return FileResponse(back_path, media_type="image/png")


@router.get("/{garment_id}/metadata")
async def get_garment_metadata(garment_id: str):
    meta_path = settings.GARMENT_CACHE_DIR / f"{garment_id}.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Garment metadata not found.")
    with open(meta_path, "r") as f:
        return json.load(f)


def _process_and_store_garment(
    image_bytes: bytes,
    category: str,
    candidates: Optional[List[Dict]] = None,
) -> GarmentResponse:
    garment_id = str(uuid.uuid4())

    raw_path = settings.GARMENT_CACHE_DIR / f"raw_{garment_id}.jpg"
    with open(raw_path, "wb") as f:
        f.write(image_bytes)

    # 1. Segment front garment & resolve category
    segmented_img, alpha_mask, resolved_category = segmentation_service.isolate_garment(
        image_bytes, category=category
    )
    anchors = anchor_service.detect_anchors(alpha_mask, category=resolved_category)

    img_path = settings.GARMENT_CACHE_DIR / f"{garment_id}.png"
    segmented_img.save(img_path, format="PNG")

    # 2. Extract real back view from e-commerce gallery if available, else synthesize clean back view
    back_result = None
    if candidates and len(candidates) > 1:
        back_result = segmentation_service.pick_best_back_candidate(
            segmented_img, resolved_category, candidates
        )

    if back_result is not None:
        back_img, back_alpha = back_result
        back_view_source = "gallery"
        print(f"[BACK-VIEW] Extracted real back-side photo from gallery for {garment_id}")
    else:
        back_img, back_alpha = segmentation_service.synthesize_back_view(
            segmented_img, anchors, category=resolved_category
        )
        back_view_source = "estimated"
        print(f"[BACK-VIEW] Synthesized nape-adjusted back view for {garment_id}")

    back_anchors = anchor_service.detect_anchors(back_alpha, category=resolved_category)
    back_path = settings.GARMENT_CACHE_DIR / f"{garment_id}_back.png"
    back_img.save(back_path, format="PNG")

    meta_data = {
        "garment_id": garment_id,
        "image_url": f"/api/garments/{garment_id}/image",
        "back_image_url": f"/api/garments/{garment_id}/back-image",
        "category": resolved_category,
        "anchors": anchors,
        "back_anchors": back_anchors,
        "back_view_source": back_view_source,
        "aspect_ratio": anchors["aspect_ratio"],
    }

    meta_path = settings.GARMENT_CACHE_DIR / f"{garment_id}.json"
    with open(meta_path, "w") as f:
        json.dump(meta_data, f, indent=2)

    return GarmentResponse(**meta_data)
