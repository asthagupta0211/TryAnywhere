from pydantic_settings import BaseSettings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

class Settings(BaseSettings):
    PROJECT_NAME: str = "Universal Virtual Try-On Garment Extraction API"
    VERSION: str = "0.1.0"
    API_PREFIX: str = "/api"
    BASE_DIR: Path = BASE_DIR
    
    # Storage paths
    STORAGE_DIR: Path = BASE_DIR / "storage"
    GARMENT_CACHE_DIR: Path = STORAGE_DIR / "garments"
    
    # Model preferences
    SEGMENTATION_ENGINE: str = "rembg"  # options: 'rembg', 'birefnet', 'cloth_seg', 'sam2'
    DEVICE: str = "cpu"  # or 'cuda' if GPU available
    
    # Allowed CORS origins
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

# Ensure directories exist
settings.GARMENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
