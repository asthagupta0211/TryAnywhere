# Tech Stack Specification — Universal Live Webcam Virtual Try-On

## 1. Architectural Overview

The system is decoupled into two primary layers:
1. **Client-Side Real-Time Inference & Rendering Engine (Web/Browser)**
   * Handles user webcam input, real-time pose landmark estimation, dynamic garment warping, and compositing at 30+ FPS directly on device without frame-streaming latency.
2. **Server-Side Garment Segmentation & Preprocessing Service (Cloud/Local API)**
   * Receives arbitrary product URLs or uploaded photos from shopping websites (Myntra, Amazon, Zara, etc.), removes model/background, isolates the clothing item, detects anchor landmarks on the garment, and returns an optimized transparent asset with metadata.

---

## 2. Component-by-Component Tech Stack

### 2.1 Frontend: Client-Side Try-On Engine

| Layer | Technology | Version / Tool | Rationale |
| :--- | :--- | :--- | :--- |
| **Framework** | Vanilla TypeScript / Vite or React + Vite | React 18+ / TS 5+ | Fast bundling, hot reload, deterministic state handling for camera feeds & UI controls. |
| **Styling** | Vanilla CSS3 / CSS Modules | CSS3 / Glassmorphic Design | Modern glassmorphism, responsive canvas overlays, high-contrast HUD overlays for webcam. |
| **Pose Estimation** | Google MediaPipe Pose | `@mediapipe/tasks-vision` / `@mediapipe/pose` | Runs in browser via WebAssembly (Wasm) & WebGL; detects 33 3D body landmarks at 30–60 FPS with no server GPU needed for live video. |
| **Rendering & Warping** | HTML5 Canvas 2D + WebGL (Three.js / PixiJS optional for Phase 4) | Canvas API / WebGL Shaders | Low-overhead texture mapping, 2D affine / perspective deformation, piecewise triangular mesh warping. |
| **Smoothing & Filtering** | Custom OneEuroFilter / Kalman Filter | Mathematical JS implementation | Eliminates landmark jitter/shake between frames while preserving responsive motion. |
| **Client State** | Zustand or React Context | Lightweight state store | Manages active garment, webcam permissions, camera resolution, calibration toggles. |

---

### 2.2 Backend: Garment Extraction & Segmentation Service

| Layer | Technology | Library / Model | Rationale |
| :--- | :--- | :--- | :--- |
| **Server Framework** | Python 3.10+ / FastAPI | `fastapi`, `uvicorn` | High-throughput asynchronous HTTP API, automatic OpenAPI/Swagger docs, native typed models (`pydantic`). |
| **Image Processing** | OpenCV & Pillow | `opencv-python-headless`, `Pillow`, `numpy` | Image decoding, contour extraction, bounding box computation, alpha channel masking, normalization. |
| **Clothing Segmentation** | Specialized Neural Nets (U-2-Net Cloth / SegFormer Fashion) | `onnxruntime` or PyTorch (`torch`, `torchvision`) | Segment specific garment categories (tops, t-shirts, shirts, pants, skirts) from human models. |
| **Universal Background Removal** | BiRefNet / RMBG-1.4 / InSPyReNet | Hugging Face Transformers / ONNX | High-precision edge extraction (hair, fabric fringes, transparent labels) when product is on mannequin or plain background. |
| **Zero-Shot Segmentation (Fallback)** | Segment Anything Model 2 (SAM 2) | Meta SAM 2 (`facebook/sam2`) | Handles non-standard garments and complex multi-layered product images via point/box prompt. |
| **Scraping / Ingestion** | Playwright / HTTPX + BeautifulSoup4 | `httpx`, `beautifulsoup4` | Extracts high-resolution product image URLs from arbitrary e-commerce pages (bypassing dynamic hydration). |

---

### 2.3 Data Interchange & Asset Formats

* **Garment Asset Payload:**
  * Clean PNG with 8-bit alpha channel (transparent background).
  * JSON Metadata:
    * `category`: `upper_body` | `lower_body` | `full_body`
    * `garment_anchors`: Normalized coordinates `(x, y)` for:
      * `collar_center`
      * `left_shoulder_tip`
      * `right_shoulder_tip`
      * `left_hem`
      * `right_hem`
      * `left_sleeve_cuff` (if long sleeve)
      * `right_sleeve_cuff`
    * `aspect_ratio`: Float
    * `original_dimensions`: `{ width, height }`
* **Real-Time Client Frame Payload:**
  * Raw video frames never leave the client's browser (guarantees privacy & zero network latency).

---

### 2.4 Development & Tooling

* **Package Managers:** `pnpm` or `npm` (Frontend), `uv` or `pip` / `poetry` (Backend).
* **Environment Management:** Virtualenv (`.venv`).
* **Containerization (Optional for deployment):** Docker (`python:3.10-slim` with ONNX runtime).
