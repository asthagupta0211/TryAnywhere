# 👕 Universal Live Webcam Virtual Try-On

> **Extract any clothing item from an e-commerce website (Myntra, Amazon, Zara, AJIO) and try it on in real-time on your live webcam with dynamic body tracking.**

---

## 🌟 The Core Innovation

Unlike traditional virtual try-on systems that only work with pre-rendered 3D catalogs or require uploading static photos, this system:
1. **Takes ANY product image** from arbitrary shopping websites.
2. **Automatically segments and extracts the garment**, eliminating models, backgrounds, and skin.
3. **Calculates structural anchor points** (collar, shoulder seam, bottom hem, sleeves).
4. **Tracks the user's body in real time** via webcam (30+ FPS) using browser-based AI (MediaPipe).
5. **Dynamically warps and maps the garment** to move, stretch, and rotate with the user's natural movements.

---

## 📁 Repository Structure

```text
try_anywhere/
├── BRAIN.md                  # Comprehensive mathematical & algorithmic blueprint
├── TECH_STACK.md             # Detailed technology choices and rationale
├── README.md                 # Project documentation and quickstart guide
├── .gitignore                # Git ignore patterns
│
├── backend/                  # Python FastAPI Service (Garment Ingestion & Segmentation)
│   ├── requirements.txt      # Python dependencies
│   ├── main.py               # FastAPI entry point & API routes
│   ├── config.py             # Server settings & model paths
│   ├── services/
│   │   ├── segmentation.py   # AI background removal & cloth isolation
│   │   ├── anchors.py        # Automatic garment keypoint/anchor detection
│   │   └── scraper.py        # E-commerce image extraction & resolution enhancer
│   └── routers/
│       └── garment.py        # API endpoints for URL processing & direct upload
│
├── frontend/                 # Client-Side Try-On Application (Vite + TS + Canvas/WebGL)
│   ├── package.json          # Frontend dependencies
│   ├── tsconfig.json         # TypeScript configuration
│   ├── vite.config.ts        # Vite configuration
│   ├── index.html            # Main web page with HUD overlay
│   └── src/
│       ├── main.ts           # Application orchestrator
│       ├── style.css         # Modern dark-mode UI & HUD styling
│       ├── services/
│       │   ├── camera.ts     # Webcam stream manager (resolution & frame loop)
│       │   ├── pose.ts       # MediaPipe Pose landmark detector
│       │   ├── filter.ts     # OneEuroFilter for jitter-free tracking
│       │   └── renderer.ts   # Real-time garment warping & canvas compositing
│       └── types/
│           └── index.ts      # TypeScript interfaces for pose & garment anchors
│
└── assets/                   # Sample garments and test fixtures
    └── sample_garments/      # Pre-extracted test garments ready for instant try-on
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
* **Node.js** v18+ & `npm` / `pnpm`
* **Python** 3.10+
* A working webcam

---

### 2. Backend Setup (Garment Extraction Service)

```bash
cd backend
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Backend API will be running at: `http://localhost:8000` (Swagger docs at `/docs`).

---

### 3. Frontend Setup (Live Webcam Try-On Engine)

```bash
cd frontend
npm install
npm run dev
```
Frontend will be available at: `http://localhost:5173`.

---

## 📐 System Pipeline

```text
E-commerce Image URL
       │
       ▼
[Backend: Segment & Extract] ──► Clean PNG + Anchor JSON
                                          │
       ┌──────────────────────────────────┘
       ▼
[Frontend: Camera + MediaPipe Pose]
       │
       ▼
[Filter: OneEuro Jitter Removal]
       │
       ▼
[Warping Engine: Affine / Mesh Transform]
       │
       ▼
[Real-Time Composite on Live Webcam Feed @ 30 FPS]
```

---

## 📄 Documentation Links
* Read [BRAIN.md](./BRAIN.md) for deep-dive mathematical formulas, landmark coordinate systems, and mesh deformation algorithms.
* Read [TECH_STACK.md](./TECH_STACK.md) for technical decisions and framework choices.
