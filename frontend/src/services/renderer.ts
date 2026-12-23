/**
 * Real-Time Virtual Garment Warping & Rendering Engine
 * Fitting-Room Grade: Alpha-Silhouette Auto-Calibration, 11x11 Deformable Body Mesh,
 * Upper-Arm Sleeve Tracking, Directional Room Lighting & Color Temperature Matching,
 * Cloth Hem Sway, and Feathered Foreground Occlusion.
 */

import { Landmark3D, GarmentMetadata, FitSettings, TrackingTelemetry, Point2D } from '../types';
import { OneEuroFilter } from './filter';

interface MeshVertex {
  u: number;
  v: number;
  sx: number;
  sy: number;
}

interface GarmentMeshSpec {
  uCols: number[];
  vRows: number[];
  cellHasAlpha: boolean[][];
  uLS: number;
  uRS: number;
  uArmpitL: number;
  uArmpitR: number;
  uC: number;
  vC: number;
  vShoulder: number;
  vArmpit: number;
  vSleeveExtent: number;
  uLH: number;
  uRH: number;
  vHem: number;
  restSleeveAngleL: number;
  restSleeveAngleR: number;
  sleeveLenNormL: number;
  sleeveLenNormR: number;
  hasSleevesL: boolean;
  hasSleevesR: boolean;
}

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  if (Math.abs(edge1 - edge0) < 1e-5) return x >= edge1 ? 1 : 0;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function normalizeAngle(rad: number): number {
  while (rad > Math.PI) rad -= Math.PI * 2;
  while (rad < -Math.PI) rad += Math.PI * 2;
  return rad;
}

function buildSortedBreakpoints(values: number[], minGap = 0.015): number[] {
  const sorted = [...values].sort((a, b) => a - b);
  const result: number[] = [sorted[0]];
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i] - result[result.length - 1] >= minGap) {
      result.push(sorted[i]);
    }
  }
  if (result[result.length - 1] < 1.0 - 1e-4) {
    if (1.0 - result[result.length - 1] < minGap) {
      result[result.length - 1] = 1.0;
    } else {
      result.push(1.0);
    }
  }
  return result;
}

export class TryOnRenderer {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private garmentImage: HTMLImageElement | null = null;
  private backGarmentImage: HTMLImageElement | null = null;
  private activeMetadata: GarmentMetadata | null = null;
  private meshSpec: GarmentMeshSpec | null = null;
  private backMeshSpec: GarmentMeshSpec | null = null;
  private isBackViewState = false;

  // Reusable offscreen buffers
  private garmentCanvas: HTMLCanvasElement;
  private garmentCtx: CanvasRenderingContext2D;
  private occlusionCanvas: HTMLCanvasElement;
  private occlusionCtx: CanvasRenderingContext2D;
  private maskBufferCanvas: HTMLCanvasElement;
  private maskBufferCtx: CanvasRenderingContext2D;

  // Responsive One Euro Filters
  private filterLShoulderX = new OneEuroFilter(1.4, 0.018);
  private filterLShoulderY = new OneEuroFilter(1.4, 0.018);
  private filterLShoulderZ = new OneEuroFilter(1.0, 0.01);
  private filterRShoulderX = new OneEuroFilter(1.4, 0.018);
  private filterRShoulderY = new OneEuroFilter(1.4, 0.018);
  private filterRShoulderZ = new OneEuroFilter(1.0, 0.01);

  private filterLHipX = new OneEuroFilter(1.0, 0.012);
  private filterLHipY = new OneEuroFilter(1.0, 0.012);
  private filterRHipX = new OneEuroFilter(1.0, 0.012);
  private filterRHipY = new OneEuroFilter(1.0, 0.012);

  // Slightly softer hem sway filter for natural cloth inertia
  private filterHemOffsetX = new OneEuroFilter(0.75, 0.006);

  private filterLElbowX = new OneEuroFilter(1.5, 0.02);
  private filterLElbowY = new OneEuroFilter(1.5, 0.02);
  private filterRElbowX = new OneEuroFilter(1.5, 0.02);
  private filterRElbowY = new OneEuroFilter(1.5, 0.02);

  private filterLWristX = new OneEuroFilter(1.6, 0.022);
  private filterLWristY = new OneEuroFilter(1.6, 0.022);
  private filterRWristX = new OneEuroFilter(1.6, 0.022);
  private filterRWristY = new OneEuroFilter(1.6, 0.022);

  private filterNoseX = new OneEuroFilter(1.2, 0.012);
  private filterNoseY = new OneEuroFilter(1.2, 0.012);
  private filterYaw = new OneEuroFilter(1.0, 0.008);
  private filterPitch = new OneEuroFilter(1.0, 0.008);

  // Calibration settings (synced with HTML slider defaults)
  public settings: FitSettings = {
    fitScale: 1.05,
    verticalOffset: 0,
    horizontalOffset: 0,
    widthStretch: 1.0,
    opacity: 1.0,
    autoLighting: true,
    mirror: true,
  };

  // Directional room lighting & color temperature state
  private ambientLuminance = 1.0;
  private lightDirectionBias = 0.0; // -1 (left lit) to +1 (right lit)
  private ambientTint = { r: 255, g: 255, b: 255 };
  private lastLightSampleTime = 0;

  private lastDebugMesh: MeshVertex[][] = [];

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

    this.garmentCanvas = document.createElement('canvas');
    this.garmentCtx = this.garmentCanvas.getContext('2d')!;
    this.occlusionCanvas = document.createElement('canvas');
    this.occlusionCtx = this.occlusionCanvas.getContext('2d')!;
    this.maskBufferCanvas = document.createElement('canvas');
    this.maskBufferCtx = this.maskBufferCanvas.getContext('2d')!;

    this.syncScratchCanvasSizes(canvas.width, canvas.height);
  }

  async loadGarment(metadata: GarmentMetadata, imageUrl: string): Promise<void> {
    const loadImg = (src: string): Promise<HTMLImageElement> =>
      new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => resolve(img);
        img.onerror = (e) => reject(e);
        img.src = src;
      });

    const frontImg = await loadImg(imageUrl);
    this.garmentImage = frontImg;
    this.activeMetadata = metadata;
    this.meshSpec = this.buildMeshSpec(frontImg, metadata);

    this.backGarmentImage = null;
    this.backMeshSpec = null;
    if (metadata.back_image_url) {
      loadImg(metadata.back_image_url)
        .then((backImg) => {
          if (this.activeMetadata?.garment_id === metadata.garment_id) {
            this.backGarmentImage = backImg;
            const backMeta: GarmentMetadata = metadata.back_anchors
              ? { ...metadata, anchors: metadata.back_anchors }
              : metadata;
            this.backMeshSpec = this.buildMeshSpec(backImg, backMeta);
          }
        })
        .catch(() => {
          this.backGarmentImage = null;
          this.backMeshSpec = null;
        });
    }
  }

  /**
   * Analyzes the garment's real RGBA alpha silhouette alongside metadata anchors
   * to locate exact shoulder seams, armpit waist edges, collar notch, and sleeve tips.
   */
  private buildMeshSpec(img: HTMLImageElement, meta: GarmentMetadata): GarmentMeshSpec {
    const anchors = meta.anchors;
    const imgW = img.naturalWidth || 500;
    const imgH = img.naturalHeight || 500;
    const imgAspect = imgW / imgH;

    // Sample alpha map once on a 160x160 grid for silhouette introspection
    const S = 160;
    const sampleCanvas = document.createElement('canvas');
    sampleCanvas.width = S;
    sampleCanvas.height = S;
    const sCtx = sampleCanvas.getContext('2d')!;
    sCtx.drawImage(img, 0, 0, S, S);

    let alphaData: Uint8ClampedArray | null = null;
    try {
      alphaData = sCtx.getImageData(0, 0, S, S).data;
    } catch {
      alphaData = null;
    }

    const rowSpan = (r: number): [number, number] | null => {
      if (!alphaData) return null;
      let minX = S;
      let maxX = -1;
      const rowOffset = r * S * 4;
      for (let c = 0; c < S; c++) {
        if (alphaData[rowOffset + c * 4 + 3] > 20) {
          if (c < minX) minX = c;
          if (c > maxX) maxX = c;
        }
      }
      return maxX >= minX ? [minX / S, (maxX + 1) / S] : null;
    };

    let uLS = anchors?.left_shoulder?.x ?? 0.2;
    let uRS = anchors?.right_shoulder?.x ?? 0.8;
    const rawSpan = uRS - uLS;
    if (rawSpan > 0.78 || rawSpan < 0.28) {
      uLS = clamp(uLS, 0.16, 0.28);
      uRS = clamp(uRS, 0.72, 0.84);
    }

    const uC = clamp(anchors?.collar_center?.x ?? (uLS + uRS) * 0.5, uLS + 0.06, uRS - 0.06);
    const vC = clamp(anchors?.collar_center?.y ?? 0.06, 0.015, 0.22);

    const rawShoulderY =
      anchors?.left_shoulder && anchors?.right_shoulder
        ? (anchors.left_shoulder.y + anchors.right_shoulder.y) * 0.5
        : 0.12;
    const vShoulder = clamp(rawShoulderY, vC + 0.015, 0.28);

    const uLH = clamp(anchors?.left_hem?.x ?? uLS, 0.04, uC - 0.05);
    const uRH = clamp(anchors?.right_hem?.x ?? uRS, uC + 0.05, 0.96);
    const rawHemY =
      anchors?.left_hem && anchors?.right_hem
        ? (anchors.left_hem.y + anchors.right_hem.y) * 0.5
        : 0.96;
    const vHem = clamp(rawHemY, 0.72, 0.995);

    const torsoVSpan = vHem - vShoulder;
    let vArmpit = clamp(vShoulder + torsoVSpan * 0.24, vShoulder + 0.08, 0.46);

    const isLowerBody = meta.category === 'lower_body';
    const isLongDress = meta.category === 'full_body' || (!isLowerBody && imgAspect < 0.72);

    // Measure actual ribcage/armpit torso edges and sleeve tips from alpha silhouette
    let uArmpitL = lerp(uLS, uLH, isLowerBody ? 0.5 : 0.25);
    let uArmpitR = lerp(uRS, uRH, isLowerBody ? 0.5 : 0.25);
    let detectedTipL: Point2D | null = null;
    let detectedTipR: Point2D | null = null;

    if (alphaData && !isLowerBody) {
      // Sample waist/chest at 28%-38% for tall dresses, 48%-60% for standard tops
      const chestStart = isLongDress ? 0.28 : 0.48;
      const chestEnd = isLongDress ? 0.38 : 0.60;
      const chestWidths: Array<{ l: number; r: number }> = [];
      for (let r = Math.floor(S * chestStart); r <= Math.floor(S * chestEnd); r++) {
        const span = rowSpan(r);
        if (span && span[1] - span[0] > 0.20) {
          chestWidths.push({ l: span[0], r: span[1] });
        }
      }
      if (chestWidths.length > 0) {
        const avgL = chestWidths.reduce((s, w) => s + w.l, 0) / chestWidths.length;
        const avgR = chestWidths.reduce((s, w) => s + w.r, 0) / chestWidths.length;
        if (avgR - avgL >= 0.24 && avgR - avgL <= uRS - uLS + 0.10) {
          uArmpitL = clamp(avgL, uLS * 0.85, uC - 0.06);
          uArmpitR = clamp(avgR, uC + 0.06, 1 - (1 - uRS) * 0.85);
        }
      }

      // Find outermost sleeve tips in upper sleeve zone
      const sleeveScanEnd = isLongDress ? 0.38 : 0.62;
      let minSleeveU = 1.0;
      let minSleeveV = vArmpit;
      let maxSleeveU = 0.0;
      let maxSleeveV = vArmpit;

      for (let r = Math.floor(vShoulder * S); r <= Math.floor(sleeveScanEnd * S); r++) {
        const span = rowSpan(r);
        if (!span) continue;
        if (span[0] < minSleeveU) {
          minSleeveU = span[0];
          minSleeveV = r / S;
        }
        if (span[1] > maxSleeveU) {
          maxSleeveU = span[1];
          maxSleeveV = r / S;
        }
      }

      if (minSleeveU < Math.min(uLS, uArmpitL) - 0.05) {
        detectedTipL = { x: minSleeveU, y: minSleeveV };
      }
      if (maxSleeveU > Math.max(uRS, uArmpitR) + 0.05) {
        detectedTipR = { x: maxSleeveU, y: maxSleeveV };
      }

      // Refine vArmpit where silhouette transitions from sleeve back to chest width
      for (let r = Math.floor(vShoulder * S); r <= Math.floor(0.50 * S); r++) {
        const span = rowSpan(r);
        if (!span) continue;
        if (span[0] >= uArmpitL - 0.03 && span[1] <= uArmpitR + 0.03 && r / S > vShoulder + 0.08) {
          vArmpit = clamp(r / S, vShoulder + 0.08, 0.48);
          break;
        }
      }
    }

    const hasSleevesL = !isLowerBody && !!(anchors?.sleeve_left || detectedTipL);
    const hasSleevesR = !isLowerBody && !!(anchors?.sleeve_right || detectedTipR);
    const tipL = anchors?.sleeve_left ?? detectedTipL ?? { x: uLS - 0.05, y: vArmpit + 0.06 };
    const tipR = anchors?.sleeve_right ?? detectedTipR ?? { x: uRS + 0.05, y: vArmpit + 0.06 };
    const vSleeveExtent = clamp(Math.max(tipL.y, tipR.y, vArmpit) + 0.10, vArmpit + 0.06, 0.68);

    const restSleeveAngleL = Math.atan2(tipL.y - vShoulder, (tipL.x - uLS) * imgAspect);
    const restSleeveAngleR = Math.atan2(tipR.y - vShoulder, (tipR.x - uRS) * imgAspect);
    const sleeveLenNormL = Math.hypot((tipL.x - uLS) * imgAspect, tipL.y - vShoulder);
    const sleeveLenNormR = Math.hypot((tipR.x - uRS) * imgAspect, tipR.y - vShoulder);

    const uCols = buildSortedBreakpoints([
      0.0,
      uLS * 0.45,
      uLS,
      uArmpitL,
      (uArmpitL + uC) * 0.5,
      uC,
      (uC + uArmpitR) * 0.5,
      uArmpitR,
      uRS,
      uRS + (1.0 - uRS) * 0.55,
      1.0,
    ]);

    const vRows = buildSortedBreakpoints([
      0.0,
      vC,
      vShoulder,
      lerp(vShoulder, vArmpit, 0.5),
      vArmpit,
      lerp(vArmpit, vSleeveExtent, 0.55),
      vSleeveExtent,
      lerp(vSleeveExtent, vHem, 0.45),
      lerp(vSleeveExtent, vHem, 0.78),
      vHem,
      1.0,
    ]);

    const cellHasAlpha: boolean[][] = [];
    for (let r = 0; r < vRows.length - 1; r++) {
      const rowFlags: boolean[] = [];
      for (let c = 0; c < uCols.length - 1; c++) {
        if (!alphaData) {
          rowFlags.push(true);
          continue;
        }
        const x0 = Math.max(0, Math.floor(uCols[c] * S) - 1);
        const x1 = Math.min(S - 1, Math.ceil(uCols[c + 1] * S) + 1);
        const y0 = Math.max(0, Math.floor(vRows[r] * S) - 1);
        const y1 = Math.min(S - 1, Math.ceil(vRows[r + 1] * S) + 1);
        let hasOpaque = false;
        for (let py = y0; py <= y1 && !hasOpaque; py++) {
          for (let px = x0; px <= x1; px++) {
            if (alphaData[(py * S + px) * 4 + 3] > 8) {
              hasOpaque = true;
              break;
            }
          }
        }
        rowFlags.push(hasOpaque);
      }
      cellHasAlpha.push(rowFlags);
    }

    return {
      uCols,
      vRows,
      cellHasAlpha,
      uLS,
      uRS,
      uArmpitL,
      uArmpitR,
      uC,
      vC,
      vShoulder,
      vArmpit,
      vSleeveExtent,
      uLH,
      uRH,
      vHem,
      restSleeveAngleL,
      restSleeveAngleR,
      sleeveLenNormL,
      sleeveLenNormR,
      hasSleevesL,
      hasSleevesR,
    };
  }

  private syncScratchCanvasSizes(width: number, height: number) {
    if (this.garmentCanvas.width !== width || this.garmentCanvas.height !== height) {
      this.garmentCanvas.width = width;
      this.garmentCanvas.height = height;
    }
    if (this.occlusionCanvas.width !== width || this.occlusionCanvas.height !== height) {
      this.occlusionCanvas.width = width;
      this.occlusionCanvas.height = height;
    }
    if (this.maskBufferCanvas.width !== width || this.maskBufferCanvas.height !== height) {
      this.maskBufferCanvas.width = width;
      this.maskBufferCanvas.height = height;
    }
  }

  renderFrame(
    video: HTMLVideoElement,
    rawLandmarks: Landmark3D[],
    debugMode = false,
    fps = 0,
    segmentationMask: CanvasImageSource | null = null
  ) {
    const width = this.canvas.width;
    const height = this.canvas.height;
    const ctx = this.ctx;
    const isMirrored = this.settings.mirror;

    this.syncScratchCanvasSizes(width, height);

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
    const mapX = (normX: number) => (isMirrored ? (1 - normX) * width : normX * width);
    const mapY = (normY: number) => normY * height;

    const rawL11 = rawLandmarks[11];
    const rawR12 = rawLandmarks[12];
    const rawL13 = rawLandmarks[13];
    const rawR14 = rawLandmarks[14];
    const rawL15 = rawLandmarks[15];
    const rawR16 = rawLandmarks[16];
    const rawL23 = rawLandmarks[23];
    const rawR24 = rawLandmarks[24];
    const rawNose0 = rawLandmarks[0];

    const anatLShoulder = {
      x: mapX(this.filterLShoulderX.filter(rawL11.x, t)),
      y: mapY(this.filterLShoulderY.filter(rawL11.y, t)),
      z: this.filterLShoulderZ.filter(rawL11.z, t),
      vis: rawL11.visibility ?? 1,
    };
    const anatRShoulder = {
      x: mapX(this.filterRShoulderX.filter(rawR12.x, t)),
      y: mapY(this.filterRShoulderY.filter(rawR12.y, t)),
      z: this.filterRShoulderZ.filter(rawR12.z, t),
      vis: rawR12.visibility ?? 1,
    };
    const anatLElbow = {
      x: mapX(this.filterLElbowX.filter(rawL13.x, t)),
      y: mapY(this.filterLElbowY.filter(rawL13.y, t)),
      z: rawL13.z,
      vis: rawL13.visibility ?? 0,
    };
    const anatRElbow = {
      x: mapX(this.filterRElbowX.filter(rawR14.x, t)),
      y: mapY(this.filterRElbowY.filter(rawR14.y, t)),
      z: rawR14.z,
      vis: rawR14.visibility ?? 0,
    };
    const anatLWrist = {
      x: mapX(this.filterLWristX.filter(rawL15.x, t)),
      y: mapY(this.filterLWristY.filter(rawL15.y, t)),
      z: rawL15.z,
      vis: rawL15.visibility ?? 0,
    };
    const anatRWrist = {
      x: mapX(this.filterRWristX.filter(rawR16.x, t)),
      y: mapY(this.filterRWristY.filter(rawR16.y, t)),
      z: rawR16.z,
      vis: rawR16.visibility ?? 0,
    };
    const anatLHip = {
      x: mapX(this.filterLHipX.filter(rawL23.x, t)),
      y: mapY(this.filterLHipY.filter(rawL23.y, t)),
      z: rawL23.z,
      vis: rawL23.visibility ?? 0,
    };
    const anatRHip = {
      x: mapX(this.filterRHipX.filter(rawR24.x, t)),
      y: mapY(this.filterRHipY.filter(rawR24.y, t)),
      z: rawR24.z,
      vis: rawR24.visibility ?? 0,
    };

    // Always order viewer-left vs viewer-right by actual screen X so the garment
    // never flips 180° upside down when turning around (back view) or toggling mirror.
    const anatLeftIsOnViewerLeft = anatLShoulder.x <= anatRShoulder.x;
    const shoulderOrderFlipped = anatLeftIsOnViewerLeft !== isMirrored;

    const vLeftShoulder = anatLeftIsOnViewerLeft ? anatLShoulder : anatRShoulder;
    const vRightShoulder = anatLeftIsOnViewerLeft ? anatRShoulder : anatLShoulder;
    const vLeftElbow = anatLeftIsOnViewerLeft ? anatLElbow : anatRElbow;
    const vRightElbow = anatLeftIsOnViewerLeft ? anatRElbow : anatLElbow;
    const vLeftWrist = anatLeftIsOnViewerLeft ? anatLWrist : anatRWrist;
    const vRightWrist = anatLeftIsOnViewerLeft ? anatRWrist : anatLWrist;
    const vLeftHip = anatLeftIsOnViewerLeft ? anatLHip : anatRHip;
    const vRightHip = anatLeftIsOnViewerLeft ? anatRHip : anatLHip;

    const dx = vRightShoulder.x - vLeftShoulder.x;
    const dy = vRightShoulder.y - vLeftShoulder.y;
    const shoulderSpan = Math.hypot(dx, dy);

    if (shoulderSpan < 12) {
      this.telemetry.isTracking = false;
      this.telemetry.distanceStatus = 'too_far';
      return;
    }

    const uHat: Point2D = { x: dx / shoulderSpan, y: dy / shoulderSpan };
    const downPerp: Point2D = { x: -uHat.y, y: uHat.x };
    const rollAngle = Math.atan2(dy, dx);
    const midShoulderX = (vLeftShoulder.x + vRightShoulder.x) * 0.5;
    const midShoulderY = (vLeftShoulder.y + vRightShoulder.y) * 0.5;
    const midShoulderZ = (vLeftShoulder.z + vRightShoulder.z) * 0.5;

    // 2. Nose, Ears & Chin/Nape estimation + Front/Back view hysteresis
    const noseScreen = rawNose0
      ? {
          x: mapX(this.filterNoseX.filter(rawNose0.x, t)),
          y: mapY(this.filterNoseY.filter(rawNose0.y, t)),
          z: rawNose0.z,
          vis: rawNose0.visibility ?? 1,
        }
      : { x: midShoulderX, y: midShoulderY - shoulderSpan * 0.65, z: midShoulderZ, vis: 0 };

    // Update front vs back orientation state cleanly (with hysteresis above 7% frame width)
    if (shoulderSpan > width * 0.07) {
      this.isBackViewState = shoulderOrderFlipped;
    } else if (noseScreen.vis > 0.5 && noseScreen.z > midShoulderZ + 0.05) {
      this.isBackViewState = true;
    }
    const isBackView = this.isBackViewState;

    const earL = rawLandmarks[7];
    const earR = rawLandmarks[8];
    let headCenterX = noseScreen.x;
    let earMidY = midShoulderY - shoulderSpan * 0.55;
    if (earL && earR && (earL.visibility ?? 0) > 0.25 && (earR.visibility ?? 0) > 0.25) {
      headCenterX = (mapX(earL.x) + mapX(earR.x)) * 0.5;
      earMidY = (mapY(earL.y) + mapY(earR.y)) * 0.5;
    }

    let chinY = midShoulderY - shoulderSpan * 0.24;
    const mouthL = rawLandmarks[9];
    const mouthR = rawLandmarks[10];
    if (!isBackView && mouthL && mouthR && (mouthL.visibility ?? 0) > 0.35 && (mouthR.visibility ?? 0) > 0.35) {
      const mouthY = mapY((mouthL.y + mouthR.y) * 0.5);
      chinY = mouthY + shoulderSpan * 0.11;
    } else if (!isBackView && noseScreen.vis > 0.35 && noseScreen.y < midShoulderY) {
      chinY = noseScreen.y + (midShoulderY - noseScreen.y) * 0.42;
    } else if (isBackView) {
      // In back view, use ear/head base to locate nape of the neck
      chinY = earMidY + shoulderSpan * 0.16;
    }

    // Front collar sits at clavicle notch; back collar sits higher on nape of the neck
    const desiredNotchLift = isBackView ? shoulderSpan * 0.085 : shoulderSpan * 0.03;
    const maxSafeLift = Math.max(0, midShoulderY - (chinY + shoulderSpan * 0.06));
    const collarLift = isBackView ? desiredNotchLift : Math.min(desiredNotchLift, maxSafeLift);
    const neckAnchor: Point2D = {
      x: midShoulderX - downPerp.x * collarLift,
      y: midShoulderY - downPerp.y * collarLift,
    };

    // 3. 3D Body Yaw & Pitch estimation
    const dz = vLeftShoulder.z - vRightShoulder.z;
    const rawYaw = Math.atan2(dz * 2.1, shoulderSpan / width);
    const smoothYaw = this.filterYaw.filter(rawYaw, t);
    const yawDeg = Math.round((smoothYaw * 180) / Math.PI);

    const rawPitch = Math.atan2((midShoulderZ - noseScreen.z) * 2.0, 0.3);
    const smoothPitch = this.filterPitch.filter(rawPitch, t);
    const pitchDeg = Math.round((smoothPitch * 180) / Math.PI);
    const rollDeg = Math.round((rollAngle * 180) / Math.PI);

    // 4. Torso Spine & Hip Tracking with subtle cloth hem inertia
    const hipsDetected = vLeftHip.vis > 0.40 && vRightHip.vis > 0.40;
    let spineDir: Point2D = { ...downPerp };
    let detectedTorsoH = shoulderSpan * 1.38;
    let hipUnit: Point2D = { ...uHat };

    if (hipsDetected) {
      const midHipX = (vLeftHip.x + vRightHip.x) * 0.5;
      const midHipY = (vLeftHip.y + vRightHip.y) * 0.5;
      const sdx = midHipX - midShoulderX;
      const sdy = midHipY - midShoulderY;
      const len = Math.hypot(sdx, sdy);
      if (len > shoulderSpan * 0.65 && len < shoulderSpan * 2.5) {
        detectedTorsoH = len;
        spineDir = { x: sdx / len, y: sdy / len };
      }

      const hdx = vRightHip.x - vLeftHip.x;
      const hdy = vRightHip.y - vLeftHip.y;
      const hLen = Math.hypot(hdx, hdy);
      if (hLen > 15) {
        const rawHipUnit = { x: hdx / hLen, y: hdy / hLen };
        const bx = lerp(uHat.x, rawHipUnit.x, 0.65);
        const by = lerp(uHat.y, rawHipUnit.y, 0.65);
        const bLen = Math.hypot(bx, by) || 1;
        hipUnit = { x: bx / bLen, y: by / bLen };
      }
    }

    // Subtle cloth hem sway when user shifts sideways
    const rawHemCenterOffsetX = spineDir.x * detectedTorsoH;
    const swayedHemOffsetX = this.filterHemOffsetX.filter(rawHemCenterOffsetX, t);
    const swayDeltaX = (swayedHemOffsetX - rawHemCenterOffsetX) * 0.35;

    // Update Telemetry
    this.telemetry.isTracking = true;
    this.telemetry.fps = fps;
    this.telemetry.yawDeg = yawDeg;
    this.telemetry.pitchDeg = pitchDeg;
    this.telemetry.rollDeg = rollDeg;
    this.telemetry.shoulderSpanPx = Math.round(shoulderSpan);
    this.telemetry.torsoHeightPx = Math.round(detectedTorsoH);

    if (shoulderSpan > width * 0.72) {
      this.telemetry.distanceStatus = 'too_close';
    } else if (shoulderSpan < width * 0.18) {
      this.telemetry.distanceStatus = 'too_far';
    } else if (!hipsDetected) {
      // Hip landmarks stabilize torso length and prevent the garment hem from being guessed.
      this.telemetry.distanceStatus = 'show_torso';
    } else {
      this.telemetry.distanceStatus = 'optimal';
    }

    // 5. Sample directional lighting & color temperature from room
    if (this.settings.autoLighting && t - this.lastLightSampleTime > 0.25) {
      this.lastLightSampleTime = t;
      this.sampleRoomLighting(
        midShoulderX,
        midShoulderY,
        shoulderSpan,
        detectedTorsoH,
        spineDir
      );
    }

    // Smooth fade when edge-on during a 360-degree turn so garment doesn't flatten to a line
    const sideTurnFade = smoothstep(width * 0.025, width * 0.11, shoulderSpan);

    // 6. Render Deformable Fitting-Room Garment Mesh (Front or Back, Top / Dress / Bottom)
    if (this.garmentImage && this.activeMetadata && this.meshSpec && sideTurnFade > 0.02) {
      const lKneeRaw = rawLandmarks[25];
      const rKneeRaw = rawLandmarks[26];
      const kneesVis = (lKneeRaw?.visibility ?? 0) > 0.35 && (rKneeRaw?.visibility ?? 0) > 0.35;
      const midKnee = kneesVis
        ? { x: mapX((lKneeRaw.x + rKneeRaw.x) * 0.5), y: mapY((lKneeRaw.y + rKneeRaw.y) * 0.5) }
        : null;

      this.renderMeshGarment({
        vLeftShoulder,
        vRightShoulder,
        vLeftElbow,
        vRightElbow,
        vLeftWrist,
        vRightWrist,
        vLeftHip,
        vRightHip,
        midKnee,
        neckAnchor,
        midShoulder: { x: midShoulderX, y: midShoulderY },
        uHat,
        downPerp,
        spineDir,
        hipUnit,
        shoulderSpan,
        detectedTorsoH,
        hipsDetected,
        yawAngle: smoothYaw,
        pitchAngle: smoothPitch,
        swayDeltaX,
        isBackView,
        opacityMultiplier: sideTurnFade,
      });

      // 7. Feathered Foreground Occlusion (Head/Chin/Hair + Foreground Arms/Hands)
      if (segmentationMask) {
        this.applyForegroundOcclusion(
          video,
          segmentationMask,
          isMirrored,
          isBackView,
          this.activeMetadata.category === 'lower_body',
          { x: headCenterX, y: earMidY, vis: Math.max(noseScreen.vis, 0.5) },
          noseScreen,
          chinY,
          neckAnchor,
          shoulderSpan,
          midShoulderZ,
          vLeftElbow,
          vLeftWrist,
          vRightElbow,
          vRightWrist,
          rawLandmarks
        );
      }
    }

    // 8. Debug Visualization Overlay
    if (debugMode) {
      const visHipL = hipsDetected
        ? vLeftHip
        : { x: vLeftShoulder.x + spineDir.x * detectedTorsoH, y: vLeftShoulder.y + spineDir.y * detectedTorsoH };
      const visHipR = hipsDetected
        ? vRightHip
        : { x: vRightShoulder.x + spineDir.x * detectedTorsoH, y: vRightShoulder.y + spineDir.y * detectedTorsoH };
      this.drawDebugOverlay(
        vLeftShoulder,
        vRightShoulder,
        visHipL,
        visHipR,
        midShoulderX,
        midShoulderY,
        neckAnchor.y,
        detectedTorsoH,
        yawDeg,
        rollDeg,
        isBackView
      );
    }
  }

  private renderMeshGarment(params: {
    vLeftShoulder: { x: number; y: number; vis: number };
    vRightShoulder: { x: number; y: number; vis: number };
    vLeftElbow: { x: number; y: number; vis: number };
    vRightElbow: { x: number; y: number; vis: number };
    vLeftWrist: { x: number; y: number; vis: number };
    vRightWrist: { x: number; y: number; vis: number };
    vLeftHip: { x: number; y: number; vis: number };
    vRightHip: { x: number; y: number; vis: number };
    midKnee: Point2D | null;
    neckAnchor: Point2D;
    midShoulder: Point2D;
    uHat: Point2D;
    downPerp: Point2D;
    spineDir: Point2D;
    hipUnit: Point2D;
    shoulderSpan: number;
    detectedTorsoH: number;
    hipsDetected: boolean;
    yawAngle: number;
    pitchAngle: number;
    swayDeltaX: number;
    isBackView: boolean;
    opacityMultiplier: number;
  }) {
    const useBackAsset =
      params.isBackView && this.backGarmentImage !== null && this.backMeshSpec !== null;
    const img = useBackAsset ? this.backGarmentImage! : this.garmentImage!;
    const meta = this.activeMetadata!;
    const spec = useBackAsset ? this.backMeshSpec! : this.meshSpec!;
    const {
      vLeftShoulder,
      vRightShoulder,
      vLeftElbow,
      vRightElbow,
      vLeftWrist,
      vRightWrist,
      vLeftHip,
      vRightHip,
      midKnee,
      neckAnchor,
      midShoulder,
      uHat,
      downPerp,
      spineDir,
      hipUnit,
      shoulderSpan,
      detectedTorsoH,
      hipsDetected,
      yawAngle,
      pitchAngle,
      swayDeltaX,
      opacityMultiplier,
    } = params;

    const imgW = img.naturalWidth || 500;
    const imgH = img.naturalHeight || 500;
    const imgAspect = imgW / imgH;

    const scaleX = this.settings.fitScale * this.settings.widthStretch;
    const offX = this.settings.horizontalOffset;
    const offY = this.settings.verticalOffset;
    const isLowerBody = meta.category === 'lower_body';

    const garmentShoulderUVSpan = spec.uRS - spec.uLS;
    const garmentTorsoV = spec.vHem - spec.vShoulder;
    const naturalTorsoAspect = (garmentTorsoV / imgAspect) / garmentShoulderUVSpan;
    const isLongGarment = !isLowerBody && (meta.category === 'full_body' || naturalTorsoAspect > 1.75);

    let bodyShoulderL: Point2D;
    let bodyShoulderR: Point2D;
    let bodyCollar: Point2D;
    let bodyShoulderSpan: number;
    let finalTorsoH: number;
    let midHem: Point2D;
    let activeTopAxis = uHat;
    let activeSpineDir = spineDir;

    if (isLowerBody) {
      // Lower-body garments (pants, jeans, skirts) anchor at the hips/waistband and drape down the legs
      const hipAnchorL = hipsDetected
        ? vLeftHip
        : { x: vLeftShoulder.x + spineDir.x * detectedTorsoH, y: vLeftShoulder.y + spineDir.y * detectedTorsoH };
      const hipAnchorR = hipsDetected
        ? vRightHip
        : { x: vRightShoulder.x + spineDir.x * detectedTorsoH, y: vRightShoulder.y + spineDir.y * detectedTorsoH };
      const hipSpan = Math.max(40, Math.hypot(hipAnchorR.x - hipAnchorL.x, hipAnchorR.y - hipAnchorL.y));
      activeTopAxis = hipUnit;
      const waistPad = hipSpan * 0.24 * scaleX;
      const waistRise = hipSpan * 0.14 * this.settings.fitScale;
      const hipDown: Point2D = { x: -hipUnit.y, y: hipUnit.x };

      bodyShoulderL = {
        x: hipAnchorL.x - hipUnit.x * waistPad - hipDown.x * waistRise + offX,
        y: hipAnchorL.y - hipUnit.y * waistPad - hipDown.y * waistRise + offY,
      };
      bodyShoulderR = {
        x: hipAnchorR.x + hipUnit.x * waistPad - hipDown.x * waistRise + offX,
        y: hipAnchorR.y + hipUnit.y * waistPad - hipDown.y * waistRise + offY,
      };
      const midWaistX = (bodyShoulderL.x + bodyShoulderR.x) * 0.5;
      const midWaistY = (bodyShoulderL.y + bodyShoulderR.y) * 0.5;
      bodyCollar = { x: midWaistX, y: midWaistY };
      bodyShoulderSpan = Math.hypot(bodyShoulderR.x - bodyShoulderL.x, bodyShoulderR.y - bodyShoulderL.y);
      finalTorsoH = bodyShoulderSpan * naturalTorsoAspect * 0.92;

      if (midKnee) {
        const legDx = midKnee.x + offX - midWaistX;
        const legDy = midKnee.y + offY - midWaistY;
        const legLen = Math.hypot(legDx, legDy);
        if (legLen > 25) {
          activeSpineDir = { x: legDx / legLen, y: legDy / legLen };
        }
      } else {
        activeSpineDir = hipDown;
      }

      midHem = {
        x: midWaistX + activeSpineDir.x * finalTorsoH + swayDeltaX,
        y: midWaistY + activeSpineDir.y * finalTorsoH,
      };
    } else {
      // Upper-body & Full-body dresses anchor at tailored shoulders + collarbone/nape
      const deltoidPad = shoulderSpan * 0.085 * scaleX;
      const trapLift = shoulderSpan * 0.045 * this.settings.fitScale;

      bodyShoulderL = {
        x: vLeftShoulder.x - uHat.x * deltoidPad - downPerp.x * trapLift + offX,
        y: vLeftShoulder.y - uHat.y * deltoidPad - downPerp.y * trapLift + offY,
      };
      bodyShoulderR = {
        x: vRightShoulder.x + uHat.x * deltoidPad - downPerp.x * trapLift + offX,
        y: vRightShoulder.y + uHat.y * deltoidPad - downPerp.y * trapLift + offY,
      };
      bodyCollar = {
        x: neckAnchor.x + offX,
        y: neckAnchor.y + offY,
      };
      bodyShoulderSpan = Math.hypot(
        bodyShoulderR.x - bodyShoulderL.x,
        bodyShoulderR.y - bodyShoulderL.y
      );

      const pitchFactor = clamp(Math.cos(clamp(pitchAngle * 0.5, -0.45, 0.45)), 0.88, 1.0);
      const expectedTorsoH = shoulderSpan * naturalTorsoAspect * this.settings.fitScale * pitchFactor;
      finalTorsoH = expectedTorsoH;

      if (hipsDetected && !isLongGarment) {
        finalTorsoH = clamp(
          lerp(expectedTorsoH, detectedTorsoH * 1.12, 0.58),
          expectedTorsoH * 0.80,
          expectedTorsoH * 1.20
        );
      }

      // Steer long dress hem gently toward knees if visible
      let dressSpine = spineDir;
      if (isLongGarment && midKnee) {
        const kx = midKnee.x + offX - (bodyShoulderL.x + bodyShoulderR.x) * 0.5;
        const ky = midKnee.y + offY - (bodyShoulderL.y + bodyShoulderR.y) * 0.5;
        const kLen = Math.hypot(kx, ky);
        if (kLen > detectedTorsoH * 0.8) {
          const blendX = lerp(spineDir.x, kx / kLen, 0.45);
          const blendY = lerp(spineDir.y, ky / kLen, 0.45);
          const bLen = Math.hypot(blendX, blendY) || 1;
          dressSpine = { x: blendX / bLen, y: blendY / bLen };
        }
      }
      activeSpineDir = dressSpine;

      midHem = {
        x: midShoulder.x + activeSpineDir.x * finalTorsoH + offX + swayDeltaX,
        y: midShoulder.y + activeSpineDir.y * finalTorsoH + offY,
      };
    }

    const bodyMidShoulder: Point2D = {
      x: (bodyShoulderL.x + bodyShoulderR.x) * 0.5,
      y: (bodyShoulderL.y + bodyShoulderR.y) * 0.5,
    };

    // Allow flared A-line dresses, anarkalis & skirts up to 3.2x shoulder width
    const hemUVSpan = spec.uRH - spec.uLH;
    const maxHemRatio = isLongGarment || isLowerBody ? 3.2 : 1.45;
    const hemToShoulderRatio = clamp(hemUVSpan / garmentShoulderUVSpan, 0.70, maxHemRatio);
    const bodyHemSpan = bodyShoulderSpan * hemToShoulderRatio;

    // 3D Yaw parameters
    const dampedYaw =
      Math.abs(yawAngle) < 0.08 ? 0 : yawAngle > 0 ? yawAngle - 0.08 : yawAngle + 0.08;
    const yawClamped = clamp(dampedYaw, -0.65, 0.65);
    const cylHalfArc = 0.60;
    const normCyl = Math.sin(cylHalfArc);

    // Compute live upper-arm & forearm angles ONLY when the garment actually has sleeves
    const rollAngle = Math.atan2(activeTopAxis.y, activeTopAxis.x);
    let deltaArmL = 0;
    let deltaArmR = 0;
    let forearmBendL = 0;
    let forearmBendR = 0;
    let armScaleL = 1.0;
    let armScaleR = 1.0;

    if (spec.hasSleevesL && vLeftElbow.vis > 0.45) {
      const liveDxL = vLeftElbow.x - vLeftShoulder.x;
      const liveDyL = vLeftElbow.y - vLeftShoulder.y;
      const liveAngleL = Math.atan2(liveDyL, liveDxL);
      const expectedRestL = rollAngle + spec.restSleeveAngleL;
      deltaArmL = clamp(normalizeAngle(liveAngleL - expectedRestL), -0.75, 0.85);

      const upperArmLenL = Math.hypot(liveDxL, liveDyL);
      const expectedArmLen = shoulderSpan * 1.15;
      if (expectedArmLen > 20) {
        armScaleL = clamp(upperArmLenL / expectedArmLen, 0.72, 1.20);
      }
      if (spec.sleeveLenNormL > 0.30 && vLeftWrist.vis > 0.45) {
        const foreAngleL = Math.atan2(vLeftWrist.y - vLeftElbow.y, vLeftWrist.x - vLeftElbow.x);
        forearmBendL = clamp(normalizeAngle(foreAngleL - liveAngleL), -0.70, 0.70);
      }
    }
    if (spec.hasSleevesR && vRightElbow.vis > 0.45) {
      const liveDxR = vRightElbow.x - vRightShoulder.x;
      const liveDyR = vRightElbow.y - vRightShoulder.y;
      const liveAngleR = Math.atan2(liveDyR, liveDxR);
      const expectedRestR = rollAngle + spec.restSleeveAngleR;
      deltaArmR = clamp(normalizeAngle(liveAngleR - expectedRestR), -0.85, 0.75);

      const upperArmLenR = Math.hypot(liveDxR, liveDyR);
      const expectedArmLen = shoulderSpan * 1.15;
      if (expectedArmLen > 20) {
        armScaleR = clamp(upperArmLenR / expectedArmLen, 0.72, 1.20);
      }
      if (spec.sleeveLenNormR > 0.30 && vRightWrist.vis > 0.45) {
        const foreAngleR = Math.atan2(vRightWrist.y - vRightElbow.y, vRightWrist.x - vRightElbow.x);
        forearmBendR = clamp(normalizeAngle(foreAngleR - liveAngleR), -0.70, 0.70);
      }
    }

    const rows = spec.vRows.length;
    const cols = spec.uCols.length;
    const grid: MeshVertex[][] = [];

    const pxPerUV_X = bodyShoulderSpan / garmentShoulderUVSpan;
    const pxPerUV_Y = finalTorsoH / garmentTorsoV;

    for (let r = 0; r < rows; r++) {
      const v = spec.vRows[r];
      const ty = (v - spec.vShoulder) / garmentTorsoV;
      const tyClamped = clamp(ty, 0, 1);

      // Torso boundary at this vertical slice (shoulder seam -> armpit -> hem)
      const uLeftTorso =
        v <= spec.vArmpit
          ? lerp(spec.uLS, spec.uArmpitL, smoothstep(spec.vShoulder, spec.vArmpit, v))
          : lerp(spec.uArmpitL, spec.uLH, smoothstep(spec.vArmpit, spec.vHem, v));
      const uRightTorso =
        v <= spec.vArmpit
          ? lerp(spec.uRS, spec.uArmpitR, smoothstep(spec.vShoulder, spec.vArmpit, v))
          : lerp(spec.uArmpitR, spec.uRH, smoothstep(spec.vArmpit, spec.vHem, v));

      // Quadratic spine curve for natural torso posture
      const spineMidCurveX = (bodyMidShoulder.x + midHem.x) * 0.5 + swayDeltaX * 0.4;
      const spineMidCurveY = (bodyMidShoulder.y + midHem.y) * 0.5;
      const oneMinusT = 1 - ty;
      const curveCenterX =
        ty >= 0 && ty <= 1
          ? oneMinusT * oneMinusT * bodyMidShoulder.x +
            2 * oneMinusT * ty * spineMidCurveX +
            ty * ty * midHem.x
          : lerp(bodyMidShoulder.x, midHem.x, ty);
      const curveCenterY =
        ty >= 0 && ty <= 1
          ? oneMinusT * oneMinusT * bodyMidShoulder.y +
            2 * oneMinusT * ty * spineMidCurveY +
            ty * ty * midHem.y
          : lerp(bodyMidShoulder.y, midHem.y, ty);

      // Subtle anatomical chest-to-waist taper (ribcage slightly fuller around chest, tapered slightly at waist)
      const waistTaper = 1.0 - 0.035 * Math.sin(tyClamped * Math.PI);
      const sliceHalfSpan = lerp(bodyShoulderSpan * 0.5, bodyHemSpan * 0.5, ty) * waistTaper;
      const sliceAxisX = lerp(activeTopAxis.x, hipUnit.x, tyClamped);
      const sliceAxisY = lerp(activeTopAxis.y, hipUnit.y, tyClamped);
      const sliceAxisLen = Math.hypot(sliceAxisX, sliceAxisY) || 1;
      const sliceRightVec: Point2D = {
        x: (sliceAxisX / sliceAxisLen) * sliceHalfSpan,
        y: (sliceAxisY / sliceAxisLen) * sliceHalfSpan,
      };

      const rowVerts: MeshVertex[] = [];

      for (let c = 0; c < cols; c++) {
        const u = spec.uCols[c];
        let sx = 0;
        let sy = 0;

        if (u >= uLeftTorso && u <= uRightTorso) {
          const torsoUVWidth = Math.max(0.1, uRightTorso - uLeftTorso);
          const tx = ((u - uLeftTorso) / torsoUVWidth) * 2 - 1;
          const cylTx =
            (Math.sin(tx * cylHalfArc + yawClamped * 0.85) -
              Math.sin(yawClamped * 0.85) * 0.28) /
            normCyl;

          const depthCurveShift =
            (1 - Math.abs(tx)) * Math.sin(yawClamped) * 0.03 * bodyShoulderSpan;

          sx = curveCenterX + sliceRightVec.x * cylTx + activeSpineDir.x * depthCurveShift;
          sy = curveCenterY + sliceRightVec.y * cylTx + activeSpineDir.y * depthCurveShift;

          // Pull front collar notch onto anatomical clavicle base while leaving hood/back collar rising behind neck
          if (!isLowerBody && v <= spec.vShoulder + 0.02) {
            const collarWeight =
              (1 - smoothstep(0.0, 0.65, Math.abs(tx))) *
              (1 - smoothstep(spec.vC, spec.vShoulder + 0.02, v));
            if (collarWeight > 0) {
              const targetCollarX =
                bodyCollar.x +
                sliceRightVec.x * cylTx * 0.42 +
                activeSpineDir.x * ((v - spec.vC) * pxPerUV_Y);
              const targetCollarY =
                bodyCollar.y +
                sliceRightVec.y * cylTx * 0.42 +
                activeSpineDir.y * ((v - spec.vC) * pxPerUV_Y);
              sx = lerp(sx, targetCollarX, collarWeight * 0.90);
              sy = lerp(sy, targetCollarY, collarWeight * 0.90);
            }
          }
        } else if (u < uLeftTorso) {
          const du = u - uLeftTorso;
          const cylLeftEdge =
            (Math.sin(-cylHalfArc + yawClamped * 0.85) -
              Math.sin(yawClamped * 0.85) * 0.28) /
            normCyl;
          const baseEdgeX = curveCenterX + sliceRightVec.x * cylLeftEdge;
          const baseEdgeY = curveCenterY + sliceRightVec.y * cylLeftEdge;

          const yawScaleL = clamp(Math.cos(clamp(yawClamped + 0.3, -1.1, 1.1)), 0.55, 1.1);
          const extX = du * pxPerUV_X * yawScaleL;

          sx = baseEdgeX + activeTopAxis.x * extX;
          sy = baseEdgeY + activeTopAxis.y * extX;

          // Skin sleeve along left upper arm + forearm cuff bend
          if (spec.hasSleevesL && v <= spec.vSleeveExtent) {
            const armW =
              smoothstep(0.0, 0.07, uLeftTorso - u) *
              (1 - smoothstep(spec.vArmpit, spec.vSleeveExtent, v));
            if (armW > 0.01) {
              const cuffFactor = smoothstep(spec.uLS * 0.45, 0.0, u) * smoothstep(spec.vArmpit * 0.7, spec.vSleeveExtent, v);
              const ang = (deltaArmL + forearmBendL * cuffFactor * 0.65) * armW;
              const cosA = Math.cos(ang);
              const sinA = Math.sin(ang);
              const rx = (sx - bodyShoulderL.x) * lerp(1.0, armScaleL, armW);
              const ry = (sy - bodyShoulderL.y) * lerp(1.0, armScaleL, armW);
              sx = bodyShoulderL.x + rx * cosA - ry * sinA;
              sy = bodyShoulderL.y + rx * sinA + ry * cosA;
            }
          }
        } else {
          const du = u - uRightTorso;
          const cylRightEdge =
            (Math.sin(cylHalfArc + yawClamped * 0.85) -
              Math.sin(yawClamped * 0.85) * 0.28) /
            normCyl;
          const baseEdgeX = curveCenterX + sliceRightVec.x * cylRightEdge;
          const baseEdgeY = curveCenterY + sliceRightVec.y * cylRightEdge;

          const yawScaleR = clamp(Math.cos(clamp(yawClamped - 0.3, -1.1, 1.1)), 0.55, 1.1);
          const extX = du * pxPerUV_X * yawScaleR;

          sx = baseEdgeX + activeTopAxis.x * extX;
          sy = baseEdgeY + activeTopAxis.y * extX;

          // Skin sleeve along right upper arm + forearm cuff bend
          if (spec.hasSleevesR && v <= spec.vSleeveExtent) {
            const armW =
              smoothstep(0.0, 0.07, u - uRightTorso) *
              (1 - smoothstep(spec.vArmpit, spec.vSleeveExtent, v));
            if (armW > 0.01) {
              const cuffFactor = smoothstep(spec.uRS + (1 - spec.uRS) * 0.55, 1.0, u) * smoothstep(spec.vArmpit * 0.7, spec.vSleeveExtent, v);
              const ang = (deltaArmR + forearmBendR * cuffFactor * 0.65) * armW;
              const cosA = Math.cos(ang);
              const sinA = Math.sin(ang);
              const rx = (sx - bodyShoulderR.x) * lerp(1.0, armScaleR, armW);
              const ry = (sy - bodyShoulderR.y) * lerp(1.0, armScaleR, armW);
              sx = bodyShoulderR.x + rx * cosA - ry * sinA;
              sy = bodyShoulderR.y + rx * sinA + ry * cosA;
            }
          }
        }

        rowVerts.push({ u, v, sx, sy });
      }
      grid.push(rowVerts);
    }

    this.lastDebugMesh = grid;

    // 1. Render textured mesh onto offscreen garmentCanvas
    const gCtx = this.garmentCtx;
    gCtx.clearRect(0, 0, this.garmentCanvas.width, this.garmentCanvas.height);
    gCtx.imageSmoothingEnabled = true;
    gCtx.imageSmoothingQuality = 'high';

    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        if (!spec.cellHasAlpha[r][c]) continue;

        const v00 = grid[r][c];
        const v10 = grid[r][c + 1];
        const v01 = grid[r + 1][c];
        const v11 = grid[r + 1][c + 1];

        this.drawTexturedTriangle(gCtx, img, imgW, imgH, v00, v10, v11);
        this.drawTexturedTriangle(gCtx, img, imgW, imgH, v00, v11, v01);
      }
    }

    // 2. Apply directional 3D cylindrical torso shading + ambient room color tint
    gCtx.save();
    gCtx.globalCompositeOperation = 'source-atop';

    const shadeSpan = bodyShoulderSpan * 0.78;
    const gx0 = bodyMidShoulder.x - uHat.x * shadeSpan;
    const gy0 = bodyMidShoulder.y - uHat.y * shadeSpan;
    const gx1 = bodyMidShoulder.x + uHat.x * shadeSpan;
    const gy1 = bodyMidShoulder.y + uHat.y * shadeSpan;
    const grad = gCtx.createLinearGradient(gx0, gy0, gx1, gy1);

    const lightBias = this.settings.autoLighting ? this.lightDirectionBias : 0;
    const highlightPos = clamp(0.5 + lightBias * 0.22 - yawClamped * 0.25, 0.2, 0.8);
    const leftShadow = clamp(0.14 + Math.max(0, yawClamped) * 0.16 + Math.max(0, lightBias) * 0.08, 0.06, 0.30);
    const rightShadow = clamp(0.14 + Math.max(0, -yawClamped) * 0.16 + Math.max(0, -lightBias) * 0.08, 0.06, 0.30);

    grad.addColorStop(0.0, `rgba(0, 0, 0, ${leftShadow.toFixed(3)})`);
    grad.addColorStop(highlightPos, 'rgba(255, 255, 255, 0.06)');
    grad.addColorStop(1.0, `rgba(0, 0, 0, ${rightShadow.toFixed(3)})`);
    gCtx.fillStyle = grad;
    gCtx.fillRect(0, 0, this.garmentCanvas.width, this.garmentCanvas.height);

    // Subtle vertical chest-to-hem gravity shading & neck chin shadow
    const vGrad = gCtx.createLinearGradient(
      bodyCollar.x,
      bodyCollar.y,
      midHem.x,
      midHem.y
    );
    vGrad.addColorStop(0.0, 'rgba(0, 0, 0, 0.14)');
    vGrad.addColorStop(0.14, 'rgba(255, 255, 255, 0.03)');
    vGrad.addColorStop(0.85, 'rgba(0, 0, 0, 0.02)');
    vGrad.addColorStop(1.0, 'rgba(0, 0, 0, 0.10)');
    gCtx.fillStyle = vGrad;
    gCtx.fillRect(0, 0, this.garmentCanvas.width, this.garmentCanvas.height);

    // Subtle room color-temperature tint
    if (this.settings.autoLighting) {
      gCtx.globalCompositeOperation = 'source-atop';
      gCtx.fillStyle = `rgba(${this.ambientTint.r}, ${this.ambientTint.g}, ${this.ambientTint.b}, 0.08)`;
      gCtx.fillRect(0, 0, this.garmentCanvas.width, this.garmentCanvas.height);
    }

    gCtx.restore();

    // 3. Composite garment onto live webcam stage with contact shadow & room exposure matching
    const ctx = this.ctx;
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.globalAlpha = clamp(this.settings.opacity * opacityMultiplier, 0.02, 1.0);
    if (this.settings.autoLighting && this.ambientLuminance > 0.1) {
      const brightnessVal = clamp(0.84 + this.ambientLuminance * 0.28, 0.65, 1.25);
      ctx.filter = `brightness(${brightnessVal.toFixed(2)}) contrast(1.04)`;
    }
    ctx.shadowColor = 'rgba(0, 0, 0, 0.40)';
    ctx.shadowBlur = 14;
    ctx.shadowOffsetY = 6;
    ctx.drawImage(this.garmentCanvas, 0, 0);
    ctx.restore();
  }

  private drawTexturedTriangle(
    ctx: CanvasRenderingContext2D,
    img: HTMLImageElement,
    imgW: number,
    imgH: number,
    p0: MeshVertex,
    p1: MeshVertex,
    p2: MeshVertex
  ) {
    const u0 = p0.u * imgW;
    const v0 = p0.v * imgH;
    const u1 = p1.u * imgW;
    const v1 = p1.v * imgH;
    const u2 = p2.u * imgW;
    const v2 = p2.v * imgH;

    const det = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
    if (Math.abs(det) < 1e-3) return;

    const area2 = Math.abs(
      (p1.sx - p0.sx) * (p2.sy - p0.sy) - (p2.sx - p0.sx) * (p1.sy - p0.sy)
    );
    if (area2 < 0.5) return;

    const cx = (p0.sx + p1.sx + p2.sx) / 3;
    const cy = (p0.sy + p1.sy + p2.sy) / 3;
    const expand = (px: number, py: number): Point2D => {
      const dx = px - cx;
      const dy = py - cy;
      const len = Math.hypot(dx, dy) || 1;
      return { x: px + (dx / len) * 0.65, y: py + (dy / len) * 0.65 };
    };
    const e0 = expand(p0.sx, p0.sy);
    const e1 = expand(p1.sx, p1.sy);
    const e2 = expand(p2.sx, p2.sy);

    const a = ((p1.sx - p0.sx) * (v2 - v0) - (p2.sx - p0.sx) * (v1 - v0)) / det;
    const b = ((p1.sy - p0.sy) * (v2 - v0) - (p2.sy - p0.sy) * (v1 - v0)) / det;
    const c = ((p2.sx - p0.sx) * (u1 - u0) - (p1.sx - p0.sx) * (u2 - u0)) / det;
    const d = ((p2.sy - p0.sy) * (u1 - u0) - (p1.sy - p0.sy) * (u2 - u0)) / det;
    const e = p0.sx - a * u0 - c * v0;
    const f = p0.sy - b * u0 - d * v0;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(e0.x, e0.y);
    ctx.lineTo(e1.x, e1.y);
    ctx.lineTo(e2.x, e2.y);
    ctx.closePath();
    ctx.clip();

    ctx.transform(a, b, c, d, e, f);
    ctx.drawImage(img, 0, 0);
    ctx.restore();
  }

  /**
   * Composites feathered head/chin/hair/nape and foreground forearms/hands back over the garment.
   */
  private applyForegroundOcclusion(
    video: HTMLVideoElement,
    segmentationMask: CanvasImageSource,
    isMirrored: boolean,
    isBackView: boolean,
    isLowerBody: boolean,
    headAnchor: { x: number; y: number; vis: number },
    nose: { x: number; y: number; vis: number },
    chinY: number,
    neckAnchor: Point2D,
    shoulderSpan: number,
    midShoulderZ: number,
    elbowL: { x: number; y: number; z: number; vis: number },
    wristL: { x: number; y: number; z: number; vis: number },
    elbowR: { x: number; y: number; z: number; vis: number },
    wristR: { x: number; y: number; z: number; vis: number },
    rawLandmarks: Landmark3D[]
  ) {
    const w = this.occlusionCanvas.width;
    const h = this.occlusionCanvas.height;
    const mCtx = this.maskBufferCtx;
    const oCtx = this.occlusionCtx;

    // 1. Build occlusion zone shapes on maskBufferCanvas with subtle edge feathering
    mCtx.save();
    mCtx.clearRect(0, 0, w, h);
    mCtx.fillStyle = '#fff';
    mCtx.strokeStyle = '#fff';
    mCtx.lineCap = 'round';
    mCtx.lineJoin = 'round';
    mCtx.filter = 'blur(2px)';

    if (!isLowerBody && isBackView) {
      // Back view: cover back of head, ears, hair, and nape column without overlapping dress shoulders
      const cx = headAnchor.x;
      const headTopY = Math.max(0, headAnchor.y - shoulderSpan * 0.65);
      const napeBottomY = neckAnchor.y + this.settings.verticalOffset + shoulderSpan * 0.02;
      const halfHeadW = shoulderSpan * 0.50;
      const halfNeckW = shoulderSpan * 0.24;

      mCtx.beginPath();
      mCtx.moveTo(cx - halfHeadW, headTopY);
      mCtx.lineTo(cx + halfHeadW, headTopY);
      mCtx.lineTo(cx + halfNeckW, napeBottomY - shoulderSpan * 0.05);
      mCtx.quadraticCurveTo(
        neckAnchor.x + this.settings.horizontalOffset,
        napeBottomY + shoulderSpan * 0.02,
        cx - halfNeckW,
        napeBottomY - shoulderSpan * 0.05
      );
      mCtx.closePath();
      mCtx.fill();
    } else if (!isLowerBody && nose.vis > 0.3) {
      // Front view: cover face, chin & neck column only (keep shoulders covered by garment)
      const headCenterX = nose.x;
      const headTopY = Math.max(0, nose.y - shoulderSpan * 0.78);
      const collarBottomY = clamp(
        neckAnchor.y + this.settings.verticalOffset,
        chinY + shoulderSpan * 0.02,
        chinY + shoulderSpan * 0.14
      );
      const halfHeadW = shoulderSpan * 0.48;
      const halfNeckW = shoulderSpan * 0.22;

      mCtx.beginPath();
      mCtx.moveTo(headCenterX - halfHeadW, headTopY);
      mCtx.lineTo(headCenterX + halfHeadW, headTopY);
      mCtx.lineTo(headCenterX + halfNeckW, collarBottomY - shoulderSpan * 0.06);
      mCtx.quadraticCurveTo(
        neckAnchor.x + this.settings.horizontalOffset,
        collarBottomY + shoulderSpan * 0.03,
        headCenterX - halfNeckW,
        collarBottomY - shoulderSpan * 0.06
      );
      mCtx.closePath();
      mCtx.fill();
    }

    const armThickness = clamp(shoulderSpan * 0.24, 18, 64);
    const drawForegroundArm = (
      elbow: { x: number; y: number; z: number; vis: number },
      wrist: { x: number; y: number; z: number; vis: number },
      handIndices: number[]
    ) => {
      if (wrist.vis < 0.45) return;
      const inFront = wrist.z < midShoulderZ - 0.045 || elbow.z < midShoulderZ - 0.06;
      if (!inFront) return;

      let handTipX = wrist.x;
      let handTipY = wrist.y;
      if (elbow.vis > 0.45) {
        handTipX = wrist.x + (wrist.x - elbow.x) * 0.36;
        handTipY = wrist.y + (wrist.y - elbow.y) * 0.36;
      }
      for (const idx of handIndices) {
        const lm = rawLandmarks[idx];
        if (lm && (lm.visibility ?? 0) > 0.4) {
          const lx = isMirrored ? (1 - lm.x) * w : lm.x * w;
          const ly = lm.y * h;
          handTipX = (handTipX + lx) * 0.5;
          handTipY = (handTipY + ly) * 0.5;
        }
      }

      mCtx.lineWidth = armThickness;
      mCtx.beginPath();
      if (elbow.vis > 0.45) {
        mCtx.moveTo(elbow.x, elbow.y);
        mCtx.lineTo(wrist.x, wrist.y);
      } else {
        mCtx.moveTo(wrist.x, wrist.y);
      }
      mCtx.lineTo(handTipX, handTipY);
      mCtx.stroke();

      mCtx.beginPath();
      mCtx.arc(handTipX, handTipY, armThickness * 0.65, 0, Math.PI * 2);
      mCtx.fill();
    };

    drawForegroundArm(elbowL, wristL, isMirrored ? [17, 19] : [18, 20]);
    drawForegroundArm(elbowR, wristR, isMirrored ? [18, 20] : [17, 19]);
    mCtx.restore();

    // 2. Intersect zone mask with MediaPipe person silhouette & fill with live webcam pixels
    oCtx.save();
    oCtx.clearRect(0, 0, w, h);
    oCtx.drawImage(this.maskBufferCanvas, 0, 0);

    oCtx.globalCompositeOperation = 'source-in';
    if (isMirrored) {
      oCtx.translate(w, 0);
      oCtx.scale(-1, 1);
    }
    oCtx.drawImage(segmentationMask, 0, 0, w, h);

    oCtx.globalCompositeOperation = 'source-in';
    oCtx.drawImage(video, 0, 0, w, h);
    oCtx.restore();

    this.ctx.drawImage(this.occlusionCanvas, 0, 0);
  }

  private sampleRoomLighting(
    midShoulderX: number,
    midShoulderY: number,
    shoulderSpan: number,
    torsoH: number,
    spineDir: Point2D
  ) {
    try {
      const samplePatch = (cx: number, cy: number) => {
        const radius = 18;
        const sx = clamp(cx - radius, 0, this.canvas.width - radius * 2);
        const sy = clamp(cy - radius, 0, this.canvas.height - radius * 2);
        const data = this.ctx.getImageData(sx, sy, radius * 2, radius * 2).data;
        let rSum = 0;
        let gSum = 0;
        let bSum = 0;
        let lumSum = 0;
        const count = data.length / 4;
        for (let i = 0; i < data.length; i += 4) {
          rSum += data[i];
          gSum += data[i + 1];
          bSum += data[i + 2];
          lumSum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        }
        return {
          r: rSum / count,
          g: gSum / count,
          b: bSum / count,
          lum: lumSum / count,
        };
      };

      const center = samplePatch(
        midShoulderX + spineDir.x * torsoH * 0.25,
        midShoulderY + spineDir.y * torsoH * 0.25
      );
      const left = samplePatch(midShoulderX - shoulderSpan * 0.45, midShoulderY);
      const right = samplePatch(midShoulderX + shoulderSpan * 0.45, midShoulderY);

      const targetLum = ((center.lum + left.lum + right.lum) / 3) / 128.0;
      const targetBias = clamp((right.lum - left.lum) / 55.0, -1.0, 1.0);

      // Smooth EMA transitions so exposure & color never flicker
      this.ambientLuminance = lerp(this.ambientLuminance, targetLum, 0.25);
      this.lightDirectionBias = lerp(this.lightDirectionBias, targetBias, 0.25);
      this.ambientTint = {
        r: Math.round(lerp(this.ambientTint.r, center.r, 0.20)),
        g: Math.round(lerp(this.ambientTint.g, center.g, 0.20)),
        b: Math.round(lerp(this.ambientTint.b, center.b, 0.20)),
      };
    } catch {
      this.ambientLuminance = 1.0;
      this.lightDirectionBias = 0.0;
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
    rollDeg: number,
    isBackView: boolean
  ) {
    const ctx = this.ctx;
    ctx.save();

    if (this.lastDebugMesh.length > 1) {
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.35)';
      ctx.lineWidth = 1;
      const rows = this.lastDebugMesh.length;
      const cols = this.lastDebugMesh[0].length;
      for (let r = 0; r < rows - 1; r++) {
        for (let c = 0; c < cols - 1; c++) {
          const p00 = this.lastDebugMesh[r][c];
          const p10 = this.lastDebugMesh[r][c + 1];
          const p01 = this.lastDebugMesh[r + 1][c];
          ctx.beginPath();
          ctx.moveTo(p00.sx, p00.sy);
          ctx.lineTo(p10.sx, p10.sy);
          ctx.moveTo(p00.sx, p00.sy);
          ctx.lineTo(p01.sx, p01.sy);
          ctx.stroke();
        }
      }
    }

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

    ctx.fillStyle = '#ff0055';
    ctx.beginPath();
    ctx.arc(midX, midY, 7, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#00ff88';
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(midX, neckY, 8, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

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

    ctx.fillStyle = '#ffaa00';
    ctx.beginPath();
    ctx.arc(hipL.x, hipL.y, 6, 0, Math.PI * 2);
    ctx.arc(hipR.x, hipR.y, 6, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#ff0055';
    ctx.lineWidth = 4;
    const arrowLen = 50;
    const yawRad = (yawDeg * Math.PI) / 180;
    ctx.beginPath();
    ctx.moveTo(midX, midY);
    ctx.lineTo(midX + Math.sin(yawRad) * arrowLen, midY - Math.cos(yawRad) * 20);
    ctx.stroke();

    ctx.fillStyle = 'rgba(10, 14, 24, 0.85)';
    ctx.fillRect(midX - 70, midY - 74, 145, 72);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
    ctx.strokeRect(midX - 70, midY - 74, 145, 72);

    ctx.fillStyle = isBackView ? '#38bdf8' : '#10b981';
    ctx.font = 'bold 11px monospace';
    ctx.fillText(`VIEW: ${isBackView ? 'BACK' : 'FRONT'}`, midX - 60, midY - 58);
    ctx.fillStyle = '#fff';
    ctx.fillText(`YAW: ${yawDeg > 0 ? '+' : ''}${yawDeg}°`, midX - 60, midY - 42);
    ctx.fillText(`ROLL: ${rollDeg > 0 ? '+' : ''}${rollDeg}°`, midX - 60, midY - 26);
    ctx.fillText(`TORSO: ${Math.round(torsoH)}px`, midX - 60, midY - 10);

    ctx.restore();
  }

  captureSnapshot(brandTag = '⚡ TryAnywhere Live Studio'): string {
    const exportCanvas = document.createElement('canvas');
    exportCanvas.width = this.canvas.width;
    exportCanvas.height = this.canvas.height;
    const expCtx = exportCanvas.getContext('2d')!;

    expCtx.drawImage(this.canvas, 0, 0);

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
