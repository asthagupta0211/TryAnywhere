/**
 * Real-Time Virtual Garment Warping & Rendering Engine
 * Stage 2: 3D Yaw & Perspective Compensation, Adaptive Torso Hem Tracking,
 * Ambient Tone Integration, and High-Resolution Snapshot Capture.
 */

import { Landmark3D, GarmentMetadata, FitSettings, TrackingTelemetry } from '../types';
import { OneEuroFilter } from './filter';

export class TryOnRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private garmentImage: HTMLImageElement | null = null;
  private activeMetadata: GarmentMetadata | null = null;

  // Smoothing filters for core torso points (X, Y, Z)
  private filterLShoulderX = new OneEuroFilter();
  private filterLShoulderY = new OneEuroFilter();
  private filterLShoulderZ = new OneEuroFilter();
  private filterRShoulderX = new OneEuroFilter();
  private filterRShoulderY = new OneEuroFilter();
  private filterRShoulderZ = new OneEuroFilter();
  private filterLHipX = new OneEuroFilter();
  private filterLHipY = new OneEuroFilter();
  private filterRHipX = new OneEuroFilter();
  private filterRHipY = new OneEuroFilter();
  private filterYaw = new OneEuroFilter();
  private filterPitch = new OneEuroFilter();

  // Calibration settings
  public settings: FitSettings = {
    fitScale: 0.96,
    verticalOffset: 0,
    horizontalOffset: 0,
    widthStretch: 0.96,
    opacity: 1.0,
    autoLighting: true,
    mirror: true,
  };

  // Cached ambient lighting sample
  private ambientLuminance: number = 1.0;
  private lastLightSampleTime: number = 0;

  // Telemetry state
  public telemetry: TrackingTelemetry = {
    fps: 0,
    yawDeg: 0,
    pitchDeg: 0,
    rollDeg: 0,
    shoulderSpanPx: 0,
    torsoHeightPx: 0,
    isTracking: false,
    distanceStatus: 'searching',
  };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Could not get Canvas 2D context');
    this.ctx = context;
  }

  async loadGarment(metadata: GarmentMetadata, imageUrl: string): Promise<void> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        this.garmentImage = img;
        this.activeMetadata = metadata;
        resolve();
      };
      img.onerror = (e) => reject(e);
      img.src = imageUrl;
    });
  }

  renderFrame(
    video: HTMLVideoElement,
    rawLandmarks: Landmark3D[],
    debugMode = false,
    fps = 0
  ) {
    const width = this.canvas.width;
    const height = this.canvas.height;
    const ctx = this.ctx;
    const isMirrored = this.settings.mirror;

    // 1. Draw webcam video background
    ctx.save();
    ctx.clearRect(0, 0, width, height);
    if (isMirrored) {
      ctx.translate(width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, width, height);
    ctx.restore();

    if (!rawLandmarks || rawLandmarks.length < 25) {
      this.telemetry.isTracking = false;
      this.telemetry.distanceStatus = 'searching';
      this.telemetry.fps = fps;
      return;
    }

    const t = performance.now() / 1000;

    // In mirrored canvas:
    // User's anatomical left shoulder (11) is on screen viewer's left if mirrored
    // User's anatomical right shoulder (12) is on screen viewer's right if mirrored
    const rawL11 = rawLandmarks[11];
    const rawR12 = rawLandmarks[12];
    const rawL23 = rawLandmarks[23];
    const rawR24 = rawLandmarks[24];
    const rawNose0 = rawLandmarks[0];

    // Screen mapping considering mirror flip
    const mapX = (normX: number) => (isMirrored ? (1 - normX) * width : normX * width);
    const mapY = (normY: number) => normY * height;

    const screenLShoulder = {
      x: mapX(this.filterLShoulderX.filter(rawL11.x, t)),
      y: mapY(this.filterLShoulderY.filter(rawL11.y, t)),
      z: this.filterLShoulderZ.filter(rawL11.z, t),
    };
    const screenRShoulder = {
      x: mapX(this.filterRShoulderX.filter(rawR12.x, t)),
      y: mapY(this.filterRShoulderY.filter(rawR12.y, t)),
      z: this.filterRShoulderZ.filter(rawR12.z, t),
    };

    // Calculate shoulder span, roll angle, and mid-shoulder anchor
    const dx = screenRShoulder.x - screenLShoulder.x;
    const dy = screenRShoulder.y - screenLShoulder.y;
    const shoulderSpan = Math.hypot(dx, dy);

    if (shoulderSpan < 25) {
      this.telemetry.isTracking = false;
      this.telemetry.distanceStatus = 'too_far';
      return;
    }

    const rollAngle = Math.atan2(dy, dx);
    const midShoulderX = (screenLShoulder.x + screenRShoulder.x) / 2;
    const midShoulderY = (screenLShoulder.y + screenRShoulder.y) / 2;

    // Anatomical neck collar anchor calculation:
    // Landmarks 11 & 12 are lateral acromion shoulder joints (outer edge of shoulder/arm)
    // The collar of garments rests around the suprasternal notch and base of neck,
    // which is elevated superiorly (towards head) from the mid-shoulder joint line.
    let neckAnchorY = midShoulderY - (shoulderSpan * 0.17);
    if (rawNose0 && (rawNose0.visibility === undefined || rawNose0.visibility > 0.35)) {
      const noseScreenY = mapY(rawNose0.y);
      if (noseScreenY < midShoulderY) {
        const neckFromNose = midShoulderY - (midShoulderY - noseScreenY) * 0.28;
        neckAnchorY = (neckAnchorY * 0.35) + (neckFromNose * 0.65);
      }
    }

    // 2. 3D Body Yaw & Pitch estimation (MediaPipe depth z)
    // Positive dz means right shoulder is further back / left shoulder forward
    const dz = isMirrored
      ? screenLShoulder.z - screenRShoulder.z
      : screenRShoulder.z - screenLShoulder.z;

    const rawYaw = Math.atan2(dz * 2.2, (shoulderSpan / width));
    const smoothYaw = this.filterYaw.filter(rawYaw, t);
    const yawDeg = Math.round((smoothYaw * 180) / Math.PI);

    // Pitch estimation: nose depth vs mid shoulder
    const noseZ = rawNose0 ? rawNose0.z : 0;
    const midZ = (screenLShoulder.z + screenRShoulder.z) / 2;
    const rawPitch = Math.atan2((midZ - noseZ) * 2.0, 0.3);
    const smoothPitch = this.filterPitch.filter(rawPitch, t);
    const pitchDeg = Math.round((smoothPitch * 180) / Math.PI);
    const rollDeg = Math.round((rollAngle * 180) / Math.PI);

    // 3. Torso Height & Hip Tracking
    let torsoHeight = shoulderSpan * 1.35;
    let screenLHip = { x: screenLShoulder.x, y: screenLShoulder.y + torsoHeight };
    let screenRHip = { x: screenRShoulder.x, y: screenRShoulder.y + torsoHeight };
    let hipsDetected = false;

    const lHipVis = rawL23?.visibility ?? 0;
    const rHipVis = rawR24?.visibility ?? 0;

    if (lHipVis > 0.45 && rHipVis > 0.45) {
      screenLHip = {
        x: mapX(this.filterLHipX.filter(rawL23.x, t)),
        y: mapY(this.filterLHipY.filter(rawL23.y, t)),
      };
      screenRHip = {
        x: mapX(this.filterRHipX.filter(rawR24.x, t)),
        y: mapY(this.filterRHipY.filter(rawR24.y, t)),
      };
      const midHipY = (screenLHip.y + screenRHip.y) / 2;
      const detectedH = midHipY - midShoulderY;
      if (detectedH > shoulderSpan * 0.75 && detectedH < shoulderSpan * 2.4) {
        torsoHeight = detectedH;
        hipsDetected = true;
      }
    }

    // Update telemetry
    this.telemetry.isTracking = true;
    this.telemetry.fps = fps;
    this.telemetry.yawDeg = yawDeg;
    this.telemetry.pitchDeg = pitchDeg;
    this.telemetry.rollDeg = rollDeg;
    this.telemetry.shoulderSpanPx = Math.round(shoulderSpan);
    this.telemetry.torsoHeightPx = Math.round(torsoHeight);

    if (shoulderSpan > width * 0.72) {
      this.telemetry.distanceStatus = 'too_close';
    } else if (shoulderSpan < width * 0.18) {
      this.telemetry.distanceStatus = 'too_far';
    } else {
      this.telemetry.distanceStatus = 'optimal';
    }

    // 4. Sample ambient luminance for realistic tone matching
    if (this.settings.autoLighting && t - this.lastLightSampleTime > 0.3) {
      this.lastLightSampleTime = t;
      this.sampleAmbientLight(midShoulderX, midShoulderY + torsoHeight * 0.35);
    }

    // 5. Render Virtual Garment with 3D Perspective & Yaw Warping
    if (this.garmentImage && this.activeMetadata) {
      this.renderWarpedGarment(
        midShoulderX,
        neckAnchorY,
        shoulderSpan,
        torsoHeight,
        rollAngle,
        smoothYaw,
        hipsDetected
      );
    }

    // 6. Debug Visualization Overlay
    if (debugMode) {
      this.drawDebugOverlay(
        screenLShoulder,
        screenRShoulder,
        screenLHip,
        screenRHip,
        midShoulderX,
        midShoulderY,
        neckAnchorY,
        torsoHeight,
        yawDeg,
        rollDeg
      );
    }
  }

  private renderWarpedGarment(
    midX: number,
    midY: number,
    shoulderSpan: number,
    torsoHeight: number,
    rollAngle: number,
    yawAngle: number,
    hipsDetected: boolean
  ) {
    const ctx = this.ctx;
    const img = this.garmentImage!;
    const meta = this.activeMetadata!;
    const anchors = meta.anchors;

    // Relative shoulder span in garment normalized coordinates
    let garmentShoulderSpan = 0.60;
    if (anchors?.left_shoulder && anchors?.right_shoulder) {
      garmentShoulderSpan = Math.abs(anchors.right_shoulder.x - anchors.left_shoulder.x);
      // Realistic human anatomical shoulder seam span is 0.45 to 0.75
      if (garmentShoulderSpan < 0.25 || garmentShoulderSpan > 0.80) garmentShoulderSpan = 0.60;
    }

    // Basic width scaling matching user shoulder span with user calibration
    const totalScale = (shoulderSpan / garmentShoulderSpan) * this.settings.fitScale;
    let targetWidth = totalScale * this.settings.widthStretch;

    // Compute safe aspect ratio (guard against debris/stray noise aspect ratios)
    const imgAspect = (img.naturalWidth && img.naturalHeight) ? (img.naturalWidth / img.naturalHeight) : 1.0;
    let garmentAspect = meta.aspect_ratio || imgAspect;
    if (garmentAspect < 0.40 || garmentAspect > 2.2) {
      garmentAspect = (imgAspect >= 0.40 && imgAspect <= 2.2) ? imgAspect : 0.95;
    }

    let targetHeight = targetWidth / garmentAspect;

    // For upper-body garments, cap height to torso dimensions so it never stretches past waist
    const isUpperBody = !meta.category || meta.category === 'upper_body' || meta.category.includes('top');
    if (isUpperBody) {
      const maxTorsoGarmentHeight = torsoHeight * 1.15;
      targetHeight = Math.min(targetHeight, maxTorsoGarmentHeight);
    }

    // If hips are detected, slightly stretch or compress garment height to follow hem
    if (hipsDetected) {
      const naturalGarmentHemY = targetHeight * 0.92;
      const heightRatio = Math.max(0.85, Math.min(1.20, torsoHeight / naturalGarmentHemY));
      targetHeight *= heightRatio;
    }

    // Collar anchor offset inside the garment
    const collarRelX = Math.max(0.30, Math.min(0.70, anchors?.collar_center?.x ?? 0.5));
    const collarRelY = Math.max(0.02, Math.min(0.20, anchors?.collar_center?.y ?? 0.07));

    const collarOffsetX = collarRelX * targetWidth;
    const collarOffsetY = collarRelY * targetHeight;

    // 3D Yaw Compensation (Stage 2 in BRAIN.md)
    // Apply a deadband so subtle MediaPipe z-depth jitter does not shift garment off-center
    const dampedYaw = Math.abs(yawAngle) < 0.12 ? 0 : (yawAngle > 0 ? yawAngle - 0.12 : yawAngle + 0.12);
    const yawCos = Math.max(0.70, Math.cos(dampedYaw));
    const yawSin = Math.sin(dampedYaw);
    const skewY = yawSin * 0.16;
    const yawXShift = -yawSin * (targetWidth * 0.10);

    ctx.save();

    // Set garment opacity
    ctx.globalAlpha = Math.max(0.1, Math.min(1.0, this.settings.opacity));

    // Dynamic Tone Matching / Ambient Lighting
    if (this.settings.autoLighting && this.ambientLuminance > 0.1) {
      // Modulate brightness smoothly between 0.85 and 1.15 based on room light
      const brightnessVal = 0.88 + this.ambientLuminance * 0.24;
      ctx.filter = `brightness(${brightnessVal.toFixed(2)}) contrast(1.05)`;
    }

    // Position at mid-shoulder with user fine-tuning offsets
    const posX = midX + this.settings.horizontalOffset + yawXShift;
    const posY = midY + this.settings.verticalOffset;
    ctx.translate(posX, posY);

    // Apply 2D roll rotation aligned with shoulders
    ctx.rotate(rollAngle);

    // Apply 3D Yaw Perspective deformation matrix (horizontal foreshortening & vertical skew)
    ctx.transform(yawCos, skewY, 0, 1.0, 0, 0);

    // Realistic drop shadow behind garment contours
    ctx.shadowColor = 'rgba(0, 0, 0, 0.32)';
    ctx.shadowBlur = 18;
    ctx.shadowOffsetY = 10;

    // Draw garment image
    ctx.drawImage(
      img,
      -collarOffsetX,
      -collarOffsetY,
      targetWidth,
      targetHeight
    );

    ctx.restore();
  }

  private sampleAmbientLight(sampleX: number, sampleY: number) {
    try {
      const radius = 24;
      const sx = Math.max(0, Math.min(this.canvas.width - radius * 2, sampleX - radius));
      const sy = Math.max(0, Math.min(this.canvas.height - radius * 2, sampleY - radius));
      const imgData = this.ctx.getImageData(sx, sy, radius * 2, radius * 2);
      const data = imgData.data;
      let totalLuminance = 0;
      const count = data.length / 4;

      for (let i = 0; i < data.length; i += 4) {
        // Standard perceptual luminance: 0.299*R + 0.587*G + 0.114*B
        const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        totalLuminance += lum;
      }

      const avg = totalLuminance / count;
      // Normalize nominal 128 to 1.0
      this.ambientLuminance = avg / 128.0;
    } catch {
      // Ignore security errors if canvas tainted
      this.ambientLuminance = 1.0;
    }
  }

  private drawDebugOverlay(
    screenL: { x: number; y: number },
    screenR: { x: number; y: number },
    hipL: { x: number; y: number },
    hipR: { x: number; y: number },
    midX: number,
    midY: number,
    neckY: number,
    torsoH: number,
    yawDeg: number,
    rollDeg: number
  ) {
    const ctx = this.ctx;
    ctx.save();

    // 1. Shoulders
    ctx.strokeStyle = '#00f0ff';
    ctx.fillStyle = '#00f0ff';
    ctx.lineWidth = 3;

    ctx.beginPath();
    ctx.arc(screenL.x, screenL.y, 7, 0, Math.PI * 2);
    ctx.arc(screenR.x, screenR.y, 7, 0, Math.PI * 2);
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(screenL.x, screenL.y);
    ctx.lineTo(screenR.x, screenR.y);
    ctx.stroke();

    // 2. Mid Shoulder Joint Marker (Pink)
    ctx.fillStyle = '#ff0055';
    ctx.beginPath();
    ctx.arc(midX, midY, 7, 0, Math.PI * 2);
    ctx.fill();

    // 3. Anatomical Neck / Collar Anchor (Bright Cyan/Green)
    ctx.fillStyle = '#00ff88';
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(midX, neckY, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // 4. Torso Quadrilateral
    ctx.strokeStyle = 'rgba(0, 240, 255, 0.4)';
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(screenL.x, screenL.y);
    ctx.lineTo(hipL.x, hipL.y);
    ctx.lineTo(hipR.x, hipR.y);
    ctx.lineTo(screenR.x, screenR.y);
    ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);

    // 4. Hips
    ctx.fillStyle = '#ffaa00';
    ctx.beginPath();
    ctx.arc(hipL.x, hipL.y, 6, 0, Math.PI * 2);
    ctx.arc(hipR.x, hipR.y, 6, 0, Math.PI * 2);
    ctx.fill();

    // 5. Yaw & Orientation Arrow Indicator
    ctx.strokeStyle = '#ff0055';
    ctx.lineWidth = 4;
    const arrowLen = 50;
    const yawRad = (yawDeg * Math.PI) / 180;
    ctx.beginPath();
    ctx.moveTo(midX, midY);
    ctx.lineTo(midX + Math.sin(yawRad) * arrowLen, midY - Math.cos(yawRad) * 20);
    ctx.stroke();

    // 6. Text Telemetry Box
    ctx.fillStyle = 'rgba(10, 14, 24, 0.85)';
    ctx.fillRect(midX - 70, midY - 74, 140, 58);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
    ctx.strokeRect(midX - 70, midY - 74, 140, 58);

    ctx.fillStyle = '#fff';
    ctx.font = 'bold 11px monospace';
    ctx.fillText(`YAW: ${yawDeg > 0 ? '+' : ''}${yawDeg}°`, midX - 60, midY - 56);
    ctx.fillText(`ROLL: ${rollDeg > 0 ? '+' : ''}${rollDeg}°`, midX - 60, midY - 40);
    ctx.fillText(`TORSO: ${Math.round(torsoH)}px`, midX - 60, midY - 24);

    ctx.restore();

  }

  /**
   * Captures a high-resolution snapshot with studio watermark
   */
  captureSnapshot(brandTag = '⚡ TryAnywhere Live Studio'): string {
    const exportCanvas = document.createElement('canvas');
    exportCanvas.width = this.canvas.width;
    exportCanvas.height = this.canvas.height;
    const expCtx = exportCanvas.getContext('2d')!;

    // Copy current composite frame
    expCtx.drawImage(this.canvas, 0, 0);

    // Draw sleek minimalist studio watermark
    expCtx.save();
    const pad = 24;
    expCtx.fillStyle = 'rgba(15, 18, 28, 0.75)';
    expCtx.strokeStyle = 'rgba(255, 255, 255, 0.15)';
    expCtx.lineWidth = 1;
    expCtx.beginPath();
    expCtx.roundRect(pad, exportCanvas.height - 56, 260, 36, 8);
    expCtx.fill();
    expCtx.stroke();

    expCtx.font = '600 13px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto';
    expCtx.fillStyle = '#f8fafc';
    expCtx.fillText(brandTag, pad + 14, exportCanvas.height - 33);
    expCtx.restore();

    return exportCanvas.toDataURL('image/png', 0.95);
  }
}
