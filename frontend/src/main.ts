/**
 * Main Application Orchestrator
 * Connects Camera, MediaPipe Pose, Warping Engine, Wardrobe Presets,
 * Snapshot Booth, and Advanced Fit Telemetry.
 */

import { CameraService } from './services/camera';
import { PoseTracker } from './services/pose';
import { TryOnRenderer } from './services/renderer';
import { Landmark3D, GarmentMetadata, GarmentPreset } from './types';

// DOM Elements
const canvas = document.getElementById('stage-canvas') as HTMLCanvasElement;
const video = document.getElementById('hidden-video') as HTMLVideoElement;
const toggleCameraBtn = document.getElementById('toggle-camera-btn') as HTMLButtonElement;
const cameraSelect = document.getElementById('camera-select') as HTMLSelectElement;
const snapBtn = document.getElementById('snap-btn') as HTMLButtonElement;
const fullscreenBtn = document.getElementById('fullscreen-btn') as HTMLButtonElement;
const viewportStage = document.getElementById('viewport-stage') as HTMLElement;

// HUD Elements
const fpsCounter = document.getElementById('fps-counter') as HTMLElement;
const fpsDot = document.getElementById('fps-dot') as HTMLElement;
const statusText = document.getElementById('status-text') as HTMLElement;
const telemetryAngles = document.getElementById('telemetry-angles') as HTMLElement;
const fitStatusText = document.getElementById('fit-status-text') as HTMLElement;

// Countdown & Flash Overlay
const countdownOverlay = document.getElementById('countdown-overlay') as HTMLElement;
const countdownNumber = document.getElementById('countdown-number') as HTMLElement;
const flashOverlay = document.getElementById('flash-overlay') as HTMLElement;

// Snapshot Modal Elements
const snapshotModal = document.getElementById('snapshot-modal') as HTMLElement;
const snapshotPreviewImg = document.getElementById('snapshot-preview-img') as HTMLImageElement;
const modalCloseBtn = document.getElementById('modal-close-btn') as HTMLButtonElement;
const downloadSnapshotBtn = document.getElementById('download-snapshot-btn') as HTMLAnchorElement;
const copySnapshotBtn = document.getElementById('copy-snapshot-btn') as HTMLButtonElement;

// Wardrobe Elements
const presetsContainer = document.getElementById('presets-container') as HTMLElement;
const wardrobeTabs = document.getElementById('wardrobe-tabs') as HTMLElement;

// Custom Clothing Elements
const urlInput = document.getElementById('product-url-input') as HTMLInputElement;
const extractBtn = document.getElementById('extract-btn') as HTMLButtonElement;
const extractTypeTabs = document.getElementById('extract-type-tabs') as HTMLElement;
const sampleChips = document.querySelectorAll('.chip-btn');
const uploadDropzone = document.getElementById('upload-dropzone') as HTMLElement;
const uploadFileInput = document.getElementById('upload-file-input') as HTMLInputElement;

// Calibration Controls
const resetFitBtn = document.getElementById('reset-fit-btn') as HTMLButtonElement;
const fitScaleSlider = document.getElementById('fit-scale-slider') as HTMLInputElement;
const fitScaleVal = document.getElementById('fit-scale-val') as HTMLElement;
const vertOffsetSlider = document.getElementById('vert-offset-slider') as HTMLInputElement;
const vertOffsetVal = document.getElementById('vert-offset-val') as HTMLElement;
const horizOffsetSlider = document.getElementById('horiz-offset-slider') as HTMLInputElement;
const horizOffsetVal = document.getElementById('horiz-offset-val') as HTMLElement;
const widthStretchSlider = document.getElementById('width-stretch-slider') as HTMLInputElement;
const widthStretchVal = document.getElementById('width-stretch-val') as HTMLElement;
const opacitySlider = document.getElementById('opacity-slider') as HTMLInputElement;
const opacityVal = document.getElementById('opacity-val') as HTMLElement;

// Toggles
const autoLightingToggle = document.getElementById('auto-lighting-toggle') as HTMLInputElement;
const mirrorToggle = document.getElementById('mirror-toggle') as HTMLInputElement;
const debugToggle = document.getElementById('debug-toggle') as HTMLInputElement;

// Services
const camera = new CameraService(video);
const poseTracker = new PoseTracker();
const renderer = new TryOnRenderer(canvas);

// State
let isRunning = false;
let currentLandmarks: Landmark3D[] = [];
let currentSegmentationMask: CanvasImageSource | null = null;
let lastFrameTime = performance.now();
let frameCount = 0;
let fps = 0;
let allPresets: GarmentPreset[] = [];
let activePresetId: string = '';
let currentFilter: string = 'all';
let selectedExtractCategory: string = 'auto';

// Preset Loading
async function loadPresets(): Promise<void> {
  try {
    const res = await fetch('/garments/presets.json');
    if (res.ok) {
      allPresets = await res.json();
    }
  } catch (err) {
    console.warn('Could not fetch presets.json, using fallback presets:', err);
  }

  // Fallback defaults if fetch failed
  if (!allPresets || allPresets.length === 0) {
    allPresets = [
      {
        name: 'Classic Black Tee',
        category_tag: 'Tops',
        meta: {
          garment_id: 'preset_black_tee',
          image_url: '/garments/black_tee.png',
          category: 'upper_body',
          anchors: {
            collar_center: { x: 0.5, y: 0.0589 },
            left_shoulder: { x: 0.1979, y: 0.0733 },
            right_shoulder: { x: 0.8021, y: 0.0733 },
            left_hem: { x: 0.2583, y: 0.9713 },
            right_hem: { x: 0.7417, y: 0.9713 },
            bounds: { min_x: 69, max_x: 731, min_y: 104, max_y: 800 },
            aspect_ratio: 0.9511,
          },
          aspect_ratio: 0.9511,
        },
      },
    ];
  }

  renderWardrobeGrid();
}

function renderWardrobeGrid() {
  if (!presetsContainer) return;
  presetsContainer.innerHTML = '';

  const filtered = allPresets.filter((p) => {
    if (currentFilter === 'all') return true;
    return p.category_tag?.toLowerCase() === currentFilter.toLowerCase();
  });

  filtered.forEach((preset) => {
    const isActive = preset.meta.garment_id === activePresetId;
    const card = document.createElement('div');
    card.className = `garment-card ${isActive ? 'active' : ''}`;
    card.dataset.id = preset.meta.garment_id;

    card.innerHTML = `
      <img src="${preset.meta.image_url}" class="garment-thumb" alt="${preset.name}" loading="lazy" />
      <span class="garment-name" title="${preset.name}">${preset.name}</span>
      <span class="garment-tag">${preset.category_tag || 'Garment'}</span>
    `;

    card.onclick = async () => {
      document.querySelectorAll('.garment-card').forEach((c) => c.classList.remove('active'));
      card.classList.add('active');
      activePresetId = preset.meta.garment_id;
      await selectGarment(preset.meta, preset.name);
    };

    presetsContainer.appendChild(card);
  });
}

// Category Tabs
if (wardrobeTabs) {
  wardrobeTabs.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      wardrobeTabs.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      currentFilter = (btn as HTMLElement).dataset.filter || 'all';
      renderWardrobeGrid();
    });
  });
}

// Custom Extract Type Selector (Auto / Top / Dress / Bottom)
if (extractTypeTabs) {
  extractTypeTabs.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      extractTypeTabs.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      selectedExtractCategory = (btn as HTMLElement).dataset.category || 'auto';
    });
  });
}

async function selectGarment(meta: GarmentMetadata, name: string) {
  statusText.innerText = `Loading ${name}...`;
  try {
    await renderer.loadGarment(meta, meta.image_url);
    statusText.innerText = meta.back_view_source === 'estimated'
      ? `Wearing ${name} · back view is an estimate`
      : `Wearing ${name}`;
  } catch (err) {
    console.error('Failed to load garment image:', err);
    statusText.innerText = `Error loading ${name}`;
  }
}

// Available Video Cameras Setup
async function populateCameraDevices() {
  if (!cameraSelect) return;
  const devices = await camera.getVideoDevices();
  cameraSelect.innerHTML = '';

  if (devices.length === 0) {
    const opt = document.createElement('option');
    opt.value = '';
    opt.text = 'Default Webcam';
    cameraSelect.appendChild(opt);
    return;
  }

  devices.forEach((dev, idx) => {
    const opt = document.createElement('option');
    opt.value = dev.deviceId;
    opt.text = dev.label || `Camera ${idx + 1}`;
    cameraSelect.appendChild(opt);
  });

  cameraSelect.onchange = async () => {
    if (isRunning) {
      statusText.innerText = 'Switching camera...';
      const selectedId = cameraSelect.value;
      await camera.startCamera(1280, 720, selectedId);
      statusText.innerText = 'Camera switched';
    }
  };
}

// Render Loop
async function renderLoop() {
  if (!isRunning) return;

  const vid = camera.getVideo();
  if (vid.videoWidth > 0 && vid.videoHeight > 0 && (canvas.width !== vid.videoWidth || canvas.height !== vid.videoHeight)) {
    canvas.width = vid.videoWidth;
    canvas.height = vid.videoHeight;
  }

  // Process pose landmarks via MediaPipe
  await poseTracker.send(vid);

  // Render current frame with 3D mesh warping and occlusion
  renderer.renderFrame(vid, currentLandmarks, debugToggle.checked, fps, currentSegmentationMask);

  // Update HUD Telemetry
  updateTelemetryUI();

  // Calculate FPS
  frameCount++;
  const now = performance.now();
  if (now - lastFrameTime >= 1000) {
    fps = Math.round((frameCount * 1000) / (now - lastFrameTime));
    fpsCounter.innerText = `${fps} FPS`;
    frameCount = 0;
    lastFrameTime = now;
  }

  requestAnimationFrame(renderLoop);
}

function updateTelemetryUI() {
  const tel = renderer.telemetry;

  if (tel.isTracking) {
    fpsDot.className = 'dot tracking';
    telemetryAngles.innerText = `YAW: ${tel.yawDeg > 0 ? '+' : ''}${tel.yawDeg}° | ROLL: ${tel.rollDeg > 0 ? '+' : ''}${tel.rollDeg}°`;

    fitStatusText.className = '';
    if (tel.distanceStatus === 'optimal') {
      fitStatusText.innerText = 'Optimal Fit';
      fitStatusText.classList.add('fit-optimal');
    } else if (tel.distanceStatus === 'too_close') {
      fitStatusText.innerText = 'Too Close — Step Back';
      fitStatusText.classList.add('fit-close');
    } else if (tel.distanceStatus === 'too_far') {
      fitStatusText.innerText = 'Too Far — Step In';
      fitStatusText.classList.add('fit-far');
    } else if (tel.distanceStatus === 'show_torso') {
      fitStatusText.innerText = 'Show Waist and Hips for Better Fit';
      fitStatusText.classList.add('fit-far');
    }
  } else {
    fpsDot.className = 'dot warning';
    telemetryAngles.innerText = 'Searching Body...';
    fitStatusText.innerText = 'Searching';
    fitStatusText.className = 'fit-searching';
  }
}

// Start / Stop Webcam
async function start() {
  statusText.innerText = 'Initializing Pose Tracker...';
  const poseReady = await poseTracker.initialize((landmarks, segMask) => {
    currentLandmarks = landmarks;
    currentSegmentationMask = segMask ?? null;
  });

  if (!poseReady) {
    statusText.innerText = 'Pose Tracker Error';
    return;
  }

  statusText.innerText = 'Starting Camera...';
  const selectedDevId = cameraSelect?.value || undefined;
  const camReady = await camera.startCamera(1280, 720, selectedDevId);

  if (camReady) {
    isRunning = true;
    toggleCameraBtn.innerText = 'Stop Webcam';
    toggleCameraBtn.classList.remove('pulse-glow');

    // Populate camera list once permissions are granted
    await populateCameraDevices();

    // Auto-load default active garment if none selected
    if (allPresets.length > 0 && !activePresetId) {
      activePresetId = allPresets[0].meta.garment_id;
      renderWardrobeGrid();
      await selectGarment(allPresets[0].meta, allPresets[0].name);
    }

    statusText.innerText = 'Tracking Active';
    renderLoop();
  } else {
    statusText.innerText = 'Webcam Access Denied';
  }
}

function stop() {
  isRunning = false;
  camera.stopCamera();
  toggleCameraBtn.innerText = 'Start Webcam';
  toggleCameraBtn.classList.add('pulse-glow');
  statusText.innerText = 'Webcam Stopped';
  fpsCounter.innerText = '0 FPS';
  fpsDot.className = 'dot';
  telemetryAngles.innerText = 'YAW: 0° | ROLL: 0°';
  fitStatusText.innerText = 'Ready';
  fitStatusText.className = '';
}

toggleCameraBtn.onclick = () => {
  if (isRunning) stop();
  else start();
};

// Snapshot Booth Feature with 3-Second Countdown
snapBtn.onclick = () => {
  if (!isRunning) {
    alert('Please start the webcam first to take a snapshot look.');
    return;
  }

  let count = 3;
  countdownNumber.innerText = String(count);
  countdownOverlay.classList.remove('hidden');

  const timer = setInterval(() => {
    count--;
    if (count > 0) {
      countdownNumber.innerText = String(count);
    } else {
      clearInterval(timer);
      countdownOverlay.classList.add('hidden');
      executeSnapshot();
    }
  }, 900);
};

function executeSnapshot() {
  // Trigger camera shutter flash
  flashOverlay.classList.add('active');
  setTimeout(() => flashOverlay.classList.remove('active'), 120);

  // Capture high-res frame
  const snapshotDataUrl = renderer.captureSnapshot();
  snapshotPreviewImg.src = snapshotDataUrl;
  downloadSnapshotBtn.href = snapshotDataUrl;
  downloadSnapshotBtn.download = `tryanywhere-${Date.now()}.png`;

  // Open modal preview
  snapshotModal.classList.remove('hidden');
}

// Close Modal
modalCloseBtn.onclick = () => snapshotModal.classList.add('hidden');
snapshotModal.onclick = (e) => {
  if (e.target === snapshotModal) snapshotModal.classList.add('hidden');
};

// Copy Snapshot to Clipboard
copySnapshotBtn.onclick = async () => {
  try {
    const res = await fetch(snapshotPreviewImg.src);
    const blob = await res.blob();
    // @ts-ignore
    await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
    copySnapshotBtn.innerText = '✓ Copied!';
    setTimeout(() => {
      copySnapshotBtn.innerText = '📋 Copy Image';
    }, 2000);
  } catch (err) {
    console.error('Failed to copy to clipboard:', err);
    alert('Could not copy image to clipboard in this browser.');
  }
};

// Fullscreen Studio Toggle
fullscreenBtn.onclick = () => {
  if (!document.fullscreenElement) {
    viewportStage.requestFullscreen?.().catch(() => {});
  } else {
    document.exitFullscreen?.().catch(() => {});
  }
};

// Fit Calibration Sliders Handlers
fitScaleSlider.oninput = () => {
  const val = parseFloat(fitScaleSlider.value);
  renderer.settings.fitScale = val;
  fitScaleVal.innerText = `${Math.round(val * 100)}%`;
};

vertOffsetSlider.oninput = () => {
  const val = parseInt(vertOffsetSlider.value, 10);
  renderer.settings.verticalOffset = val;
  vertOffsetVal.innerText = `${val > 0 ? '+' : ''}${val}px`;
};

horizOffsetSlider.oninput = () => {
  const val = parseInt(horizOffsetSlider.value, 10);
  renderer.settings.horizontalOffset = val;
  horizOffsetVal.innerText = `${val > 0 ? '+' : ''}${val}px`;
};

widthStretchSlider.oninput = () => {
  const val = parseFloat(widthStretchSlider.value);
  renderer.settings.widthStretch = val;
  widthStretchVal.innerText = `${Math.round(val * 100)}%`;
};

opacitySlider.oninput = () => {
  const val = parseFloat(opacitySlider.value);
  renderer.settings.opacity = val;
  opacityVal.innerText = `${Math.round(val * 100)}%`;
};

autoLightingToggle.onchange = () => {
  renderer.settings.autoLighting = autoLightingToggle.checked;
};

mirrorToggle.onchange = () => {
  renderer.settings.mirror = mirrorToggle.checked;
};

// Reset Calibration
resetFitBtn.onclick = () => {
  renderer.settings = {
    fitScale: 1.05,
    verticalOffset: 0,
    horizontalOffset: 0,
    widthStretch: 1.0,
    opacity: 1.0,
    autoLighting: true,
    mirror: true,
  };
  fitScaleSlider.value = '1.05';
  fitScaleVal.innerText = '105%';
  vertOffsetSlider.value = '0';
  vertOffsetVal.innerText = '0px';
  horizOffsetSlider.value = '0';
  horizOffsetVal.innerText = '0px';
  widthStretchSlider.value = '1.0';
  widthStretchVal.innerText = '100%';
  opacitySlider.value = '1.0';
  opacityVal.innerText = '100%';
  autoLightingToggle.checked = true;
  mirrorToggle.checked = true;
};

// E-commerce URL Extraction
async function processUrl(url: string) {
  url = url.trim();
  if (!url) return;

  statusText.innerText = 'Extracting outfit from URL...';
  extractBtn.disabled = true;
  extractBtn.innerText = 'Extracting...';
  try {
    const res = await fetch('http://localhost:8000/api/garments/from-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url, category: selectedExtractCategory }),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || 'Extraction failed');
    }

    const data: GarmentMetadata = await res.json();
    const fullImageUrl = `http://localhost:8000${data.image_url}`;
    if (data.back_image_url && data.back_image_url.startsWith('/')) {
      data.back_image_url = `http://localhost:8000${data.back_image_url}`;
    }
    document.querySelectorAll('.garment-card').forEach((c) => c.classList.remove('active'));
    await renderer.loadGarment(data, fullImageUrl);
    const label = data.category === 'full_body' ? 'Dress / Full' : data.category === 'lower_body' ? 'Bottom' : 'Top';
    statusText.innerText = data.back_view_source === 'estimated'
      ? `Applied ${label} · back view is an estimate`
      : `Applied ${label} from URL!`;
  } catch (err: any) {
    console.error(err);
    statusText.innerText = `Failed: ${err.message || 'Ensure backend is running on :8000'}`;
  } finally {
    extractBtn.disabled = false;
    extractBtn.innerText = '⚡ Extract & Try On';
  }
}

extractBtn.onclick = () => processUrl(urlInput.value);
urlInput.onkeydown = (e) => {
  if (e.key === 'Enter') processUrl(urlInput.value);
};

// Quick Test Sample Chips
sampleChips.forEach((chip) => {
  chip.addEventListener('click', () => {
    const sampleUrl = (chip as HTMLElement).dataset.sample || '';
    urlInput.value = sampleUrl;
    processUrl(sampleUrl);
  });
});

// Drag and Drop Image Dropzone Handler
async function handleImageFile(file: File) {
  statusText.innerText = `Segmenting ${file.name}...`;
  try {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('category', selectedExtractCategory);

    const res = await fetch('http://localhost:8000/api/garments/upload', {
      method: 'POST',
      body: formData,
    });

    if (!res.ok) throw new Error('Segmentation failed on backend');

    const data: GarmentMetadata = await res.json();
    const fullImageUrl = `http://localhost:8000${data.image_url}`;
    if (data.back_image_url && data.back_image_url.startsWith('/')) {
      data.back_image_url = `http://localhost:8000${data.back_image_url}`;
    }
    document.querySelectorAll('.garment-card').forEach((c) => c.classList.remove('active'));
    await renderer.loadGarment(data, fullImageUrl);
    const label = data.category === 'full_body' ? 'Dress / Full' : data.category === 'lower_body' ? 'Bottom' : 'Top';
    statusText.innerText = data.back_view_source === 'estimated'
      ? `Applied ${label} (${file.name}) · back view is an estimate`
      : `Applied ${label} (${file.name})`;
  } catch (err) {
    console.error(err);
    // Client-side fallback: preview raw image with default normalized anchors
    const objectUrl = URL.createObjectURL(file);
    const fallbackMeta: GarmentMetadata = {
      garment_id: `upload_${Date.now()}`,
      image_url: objectUrl,
      category: 'upper_body',
      anchors: {
        collar_center: { x: 0.5, y: 0.08 },
        left_shoulder: { x: 0.22, y: 0.12 },
        right_shoulder: { x: 0.78, y: 0.12 },
        left_hem: { x: 0.25, y: 0.95 },
        right_hem: { x: 0.75, y: 0.95 },
        bounds: { min_x: 0, max_x: 100, min_y: 0, max_y: 100 },
        aspect_ratio: 1.0,
      },
      aspect_ratio: 1.0,
    };
    await renderer.loadGarment(fallbackMeta, objectUrl);
    statusText.innerText = `Applied local file: ${file.name} (Direct Fallback)`;
  }
}

if (uploadDropzone && uploadFileInput) {
  uploadDropzone.onclick = () => uploadFileInput.click();

  uploadFileInput.onchange = () => {
    const file = uploadFileInput.files?.[0];
    if (file) handleImageFile(file);
  };

  uploadDropzone.ondragover = (e) => {
    e.preventDefault();
    uploadDropzone.classList.add('dragover');
  };

  uploadDropzone.ondragleave = () => {
    uploadDropzone.classList.remove('dragover');
  };

  uploadDropzone.ondrop = (e) => {
    e.preventDefault();
    uploadDropzone.classList.remove('dragover');
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith('image/')) {
      handleImageFile(file);
    }
  };
}

// Initial Boot: Load presets & enumerate camera devices
loadPresets();
populateCameraDevices();
