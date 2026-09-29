# BRAIN.md — Core Engineering & Algorithmic Blueprint

## Universal Live Webcam Virtual Try-On Engine

---

## 1. System Architecture Overview

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        OFFLINE / ASYNC INGESTION                       │
│                                                                        │
│   Shopping URL / Image Upload                                          │
│              │                                                         │
│              ▼                                                         │
│   [E-commerce Ingestion] ──► [Clothing Segmentation Model]             │
│                                           │                            │
│                                           ▼                            │
│                                [Alpha Cutout Generation]               │
│                                           │                            │
│                                           ▼                            │
│                                [Garment Anchor Detection]              │
│                                (Collar, Shoulders, Hem)                │
│                                           │                            │
│                                           ▼                            │
│                           Export Garment Package (PNG + JSON)          │
└───────────────────────────────────────────┬────────────────────────────┘
                                            │
                                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     REAL-TIME CLIENT ENGINE (BROWSER)                  │
│                                                                        │
│   [Webcam Feed: 720p/1080p @ 30 FPS]                                   │
│              │                                                         │
│              ▼                                                         │
│   [MediaPipe BlazePose Landmarker] (WebGL / WebAssembly)               │
│              │                                                         │
│              ▼                                                         │
│   [33 Body Keypoints (x, y, z, visibility)]                            │
│              │                                                         │
│              ▼                                                         │
│   [OneEuroFilter Temporal Smoothing] (Jitter removal & anti-lag)       │
│              │                                                         │
│              ▼                                                         │
│   [Pose Geometry & Orientation Calculator]                             │
│   - Torso Coordinate Frame                                             │
│   - Yaw / Pitch / Roll estimation from 3D coordinates                  │
│   - Shoulder-to-Hip Scale Metrics                                      │
│              │                                                         │
│              ▼                                                         │
│   [Garment Warping Engine]                                             │
│   - Level 1: Rigid Affine Alignment                                    │
│   - Level 2: Perspective / Yaw Skewing                                 │
│   - Level 3: Triangulated Mesh (Delaunay/Piecewise Affine)             │
│              │                                                         │
│              ▼                                                         │
│   [Canvas Compositing & Occlusion Masking]                             │
│              │                                                         │
│              ▼                                                         │
│   Final User View (Live Webcam + Dynamic Fit Garment)                  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Mathematical Formulations & Algorithms

### 2.1 MediaPipe Landmark Anchor Mapping
We extract 33 landmarks from MediaPipe Pose. For upper-body garments (shirts, t-shirts, jackets), the primary control landmarks are:

* `L_SHOULDER` (Landmark 11)
* `R_SHOULDER` (Landmark 12)
* `L_ELBOW` (Landmark 13)
* `R_ELBOW` (Landmark 14)
* `L_WRIST` (Landmark 15)
* `R_WRIST` (Landmark 16)
* `L_HIP` (Landmark 23)
* `R_HIP` (Landmark 24)
* `NOSE` (Landmark 0)

#### Derived Reference Points:
$$\vec{P}_{\text{mid\_shoulder}} = \frac{\vec{P}_{11} + \vec{P}_{12}}{2}$$
$$\vec{P}_{\text{mid\_hip}} = \frac{\vec{P}_{23} + \vec{P}_{24}}{2}$$
$$\vec{P}_{\text{torso\_center}} = \frac{\vec{P}_{\text{mid\_shoulder}} + \vec{P}_{\text{mid\_hip}}}{2}$$

---

### 2.2 Scale, Rotation, and Orientation Geometry

#### 1. Shoulder Span (Width Scale):
$$W_{\text{body}} = \|\vec{P}_{11} - \vec{P}_{12}\| = \sqrt{(x_{11} - x_{12})^2 + (y_{11} - y_{12})^2}$$

#### 2. Torso Height (Length Scale):
$$H_{\text{body}} = \|\vec{P}_{\text{mid\_shoulder}} - \vec{P}_{\text{mid\_hip}}\|$$

#### 3. In-Plane Rotation Angle ($\theta_{\text{roll}}$):
$$\theta_{\text{roll}} = \operatorname{atan2}(y_{12} - y_{11}, x_{12} - x_{11})$$

#### 4. Body Yaw (Turning Angle / Out-of-Plane Rotation):
Using MediaPipe’s depth coordinate $z$:
$$\Delta z = z_{11} - z_{12}$$
$$\theta_{\text{yaw}} \approx \operatorname{atan2}(\Delta z, W_{\text{body}})$$
* When $\theta_{\text{yaw}} > 0$: User is turning toward their left. The left chest compresses, right chest expands.
* When $\theta_{\text{yaw}} < 0$: User is turning toward their right.

---

### 2.3 Jitter Filtering: One Euro Filter ($1€$)

Raw landmark estimation across webcam frames has micro-jitter. Standard low-pass filters introduce lag during fast motions. The **One Euro Filter** solves this by dynamically adapting cutoff frequency based on velocity.

$$x_k = \alpha x_k + (1 - \alpha) x_{k-1}$$
$$\alpha = \frac{1}{1 + \frac{\tau}{T}}, \quad \tau = \frac{1}{2\pi f_c}$$
$$f_c = f_{c,\min} + \beta |\dot{x}_k|$$

* At low velocity (standing still): $f_c \to f_{c,\min}$, heavy smoothing eliminates jitter.
* At high velocity (moving arms, turning): $f_c$ increases, smoothing decreases, eliminating perceived lag.

---

### 2.4 Garment Warping Strategies

#### Stage 1: Rigid Affine Fit (MVP / Baseline)
* Map garment anchor points $(A_{\text{left\_shoulder}}, A_{\text{right\_shoulder}})$ to live $(P_{11}, P_{12})$.
* Compute affine transformation matrix $M_{2\times3}$:
$$\begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} s \cos\theta & -s \sin\theta & t_x \\ s \sin\theta & s \cos\theta & t_y \end{bmatrix} \begin{bmatrix} x \\ y \end{bmatrix}$$
* Fast, lightweight, suitable for quick testing.

#### Stage 2: Perspective & Depth Warp
* Uses projective transform ($3\times3$ homography) mapping a quadrilateral:
  * Top-Left: Left shoulder offset
  * Top-Right: Right shoulder offset
  * Bottom-Left: Left hip offset
  * Bottom-Right: Right hip offset
* Accounts for camera perspective and torso taper.

#### Stage 3: Triangular Mesh Deformation (Production Ready)
* Generate a 2D mesh grid over the extracted garment PNG (e.g., $10 \times 10$ vertices or skeleton-bound skinning).
* Bind core mesh vertices to torso landmarks ($P_{11}, P_{12}, P_{23}, P_{24}$).
* Bind sleeve vertices to arm landmarks:
  * Left sleeve $\to$ line segment between $P_{11}$ (shoulder) and $P_{13}$ (elbow).
  * Right sleeve $\to$ line segment between $P_{12}$ (shoulder) and $P_{14}$ (elbow).
* Compute piecewise affine transformation for each triangle via WebGL vertex shaders.

---

## 3. Garment Extraction & Anchor Detection Algorithm

When an image is provided:
1. **Pass through Clothing Segmentation Model:**
   * Generate binary/probabilistic alpha mask $M \in [0, 1]^{H \times W}$.
   * Separate garment foreground from human skin, face, lower body, and background.
2. **Crop & Bounding Box Extraction:**
   * Trim bounding rectangle with dynamic padding.
3. **Anchor Keypoint Extraction:**
   * **Collar Notch:** Top-most concave minimum between left and right upper boundaries.
   * **Left/Right Shoulder Tips:** Maximum left and right boundary peaks in the upper 25% height of the mask.
   * **Hemline Corners:** Bottom-most left and right boundary points.
   * **Store as Normalized Relative Anchors:**
     $$\hat{A}_i = \left(\frac{x_i - x_{\min}}{W}, \frac{y_i - y_{\min}}{H}\right)$$

---

## 4. Performance Budget (Target: 30 FPS / 33ms Frame Window)

| Operation | Target Budget | Execution Environment |
| :--- | :--- | :--- |
| Webcam capture to Canvas | 2 ms | Browser Main Thread |
| MediaPipe Pose Inference | 14 - 18 ms | WebWorker + WebGL / Wasm |
| One Euro Filter Smoothing | < 0.5 ms | Browser Main Thread |
| Pose Geometry Computation | < 0.5 ms | Browser Main Thread |
| Mesh Transform / WebGL Draw | 4 - 6 ms | GPU via WebGL / Canvas2D |
| **Total per frame** | **~22 - 27 ms** | **Leaves safety margin for 33.3ms (30 FPS)** |

---

## 5. Edge Cases & Resilience

1. **Partial Body Visibility (User too close):**
   * If hips ($P_{23}, P_{24}$) have visibility score $< 0.5$, extrapolate hip position based on standard human anatomical proportions:
     $$H_{\text{torso}} \approx 1.35 \times W_{\text{shoulder}}$$
2. **Extreme Turning / Occlusion (Side View):**
   * If shoulder width drops below 40% of baseline, user is side-on. Blend opacity or show silhouette hint asking user to face the camera.
3. **Lighting & Shadows:**
   * Apply dynamic brightness/contrast matching between webcam video mean luminance and garment texture for realistic visual blending.
