/**
 * Pose Tracking Service
 * Wraps MediaPipe BlazePose to output 33 3D keypoints per frame.
 */

import { Landmark3D } from '../types';

export class PoseTracker {
  private pose: any = null;
  private isLoaded = false;

  async initialize(
    onResultsCallback: (landmarks: Landmark3D[], segmentationMask?: CanvasImageSource | null) => void
  ): Promise<boolean> {
    try {
      // Use global Pose from CDN if loaded, otherwise dynamic import
      // @ts-ignore
      const PoseClass = (window as any).Pose || (await import('@mediapipe/pose')).Pose;
      if (!PoseClass) {
        throw new Error('Pose constructor not found on window or module');
      }

      this.pose = new PoseClass({
        locateFile: (file: string) => `https://cdn.jsdelivr.net/npm/@mediapipe/pose/${file}`,
      });

      this.pose.setOptions({
        modelComplexity: 1,
        smoothLandmarks: true,
        enableSegmentation: true,
        smoothSegmentation: true,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });

      this.pose.onResults((results: any) => {
        if (results.poseLandmarks) {
          onResultsCallback(results.poseLandmarks, results.segmentationMask || null);
        } else {
          onResultsCallback([], null);
        }
      });

      this.isLoaded = true;
      return true;
    } catch (err) {
      console.error('Failed to initialize MediaPipe Pose:', err);
      return false;
    }
  }

  async send(videoElement: HTMLVideoElement) {
    if (this.isLoaded && this.pose && videoElement.readyState >= 2) {
      await this.pose.send({ image: videoElement });
    }
  }
}
