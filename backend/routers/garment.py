"""
Garment API Router
Endpoints for uploading product images, submitting shopping URLs,
and retrieving segmented garment assets with anchor keypoints.
"""
import uuid
import json
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, HttpUrl

from config import settings
from services.segmentation import segmentation_service
from services.anchors import anchor_service
from services.scraper import scraper_service

router = APIRouter(prefix="/garments", tags=["Garments"])


class ExtractFromUrlRequest(BaseModel):
    url: str
    category: str = "upper_body"


class GarmentResponse(BaseModel):
    garment_id: str
    image_url: str
    category: str
    anchors: dict
    aspect_ratio: float


@router.post("/from-url", response_model=GarmentResponse)
async def process_from_url(payload: ExtractFromUrlRequest):
    print(f"\n[FROM-URL] Processing request for URL: {payload.url}")
    image_bytes = await scraper_service.fetch_image_from_url(payload.url)
    if not image_bytes:
        print(f"[FROM-URL] Failed to fetch image from URL: {payload.url}")
        raise HTTPException(status_code=400, detail="Could not fetch or decode image from the provided URL.")
    
    print(f"[FROM-URL] Successfully fetched {len(image_bytes)} bytes from {payload.url}")
    return _process_and_store_garment(image_bytes, payload.category, source_url=payload.url)


@router.post("/upload", response_model=GarmentResponse)
async def process_upload(file: UploadFile = File(...), category: str = "upper_body"):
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


@router.get("/{garment_id}/metadata")
async def get_garment_metadata(garment_id: str):
    meta_path = settings.GARMENT_CACHE_DIR / f"{garment_id}.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Garment metadata not found.")
    with open(meta_path, "r") as f:
        return json.load(f)


def _process_and_store_garment(image_bytes: bytes, category: str, source_url: str = "") -> GarmentResponse:
    garment_id = str(uuid.uuid4())
    
    # Save raw input image for diagnostics
    raw_path = settings.GARMENT_CACHE_DIR / f"raw_{garment_id}.jpg"
    with open(raw_path, "wb") as f:
        f.write(image_bytes)

    # 1. Segment garment
    segmented_img, alpha_mask = segmentation_service.isolate_garment(image_bytes, category=category)
    
    # 2. Extract anchors
    anchors = anchor_service.detect_anchors(alpha_mask)
    
    # 3. Save to disk cache
    img_path = settings.GARMENT_CACHE_DIR / f"{garment_id}.png"
    segmented_img.save(img_path, format="PNG")
    
    meta_data = {
        "garment_id": garment_id,
        "image_url": f"/api/garments/{garment_id}/image",
        "category": category,
        "anchors": anchors,
        "aspect_ratio": anchors["aspect_ratio"]
    }
    
    meta_path = settings.GARMENT_CACHE_DIR / f"{garment_id}.json"
    with open(meta_path, "w") as f:
        json.dump(meta_data, f, indent=2)
        
    return GarmentResponse(**meta_data)
