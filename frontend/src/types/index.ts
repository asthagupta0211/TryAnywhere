export interface Point2D {
  x: number;
  y: number;
}

export interface Landmark3D {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface GarmentAnchors {
  collar_center: Point2D;
  left_shoulder: Point2D;
  right_shoulder: Point2D;
  left_hem: Point2D;
  right_hem: Point2D;
  chest_center?: Point2D;
  sleeve_left?: Point2D;
  sleeve_right?: Point2D;
  bounds: {
    min_x: number;
    max_x: number;
    min_y: number;
    max_y: number;
  };
  aspect_ratio: number;
}

export interface GarmentMetadata {
  garment_id: string;
  image_url: string;
  back_image_url?: string;
  category: 'upper_body' | 'lower_body' | 'full_body';
  anchors: GarmentAnchors;
  back_anchors?: GarmentAnchors;
  /** gallery = extracted from product gallery; estimated = generated from front image. */
  back_view_source?: 'gallery' | 'estimated' | 'unknown';
  aspect_ratio: number;
}

export interface GarmentPreset {
  name: string;
  category_tag?: string;
  meta: GarmentMetadata;
}

export interface FitSettings {
  fitScale: number;
  verticalOffset: number;
  horizontalOffset: number;
  widthStretch: number;
  opacity: number;
  autoLighting: boolean;
  mirror: boolean;
}

export interface TrackingTelemetry {
  fps: number;
  yawDeg: number;
  pitchDeg: number;
  rollDeg: number;
  shoulderSpanPx: number;
  torsoHeightPx: number;
  isTracking: boolean;
  distanceStatus: 'optimal' | 'too_close' | 'too_far' | 'show_torso' | 'searching';
}

export interface TryOnState {
  isCameraActive: boolean;
  isModelLoaded: boolean;
  fps: number;
  activeGarment: GarmentMetadata | null;
  debugMode: boolean;
  settings: FitSettings;
  telemetry: TrackingTelemetry;
}
