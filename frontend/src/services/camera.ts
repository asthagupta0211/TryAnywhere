/**
 * Camera Stream Service
 * Manages user webcam permissions, resolution negotiation, device enumeration, and frame delivery.
 */

export class CameraService {
  private videoElement: HTMLVideoElement;
  private stream: MediaStream | null = null;
  private currentDeviceId: string | null = null;

  constructor(videoElement: HTMLVideoElement) {
    this.videoElement = videoElement;
  }

  async getVideoDevices(): Promise<MediaDeviceInfo[]> {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      return devices.filter((d) => d.kind === 'videoinput');
    } catch (err) {
      console.warn('Could not enumerate video devices:', err);
      return [];
    }
  }

  async startCamera(width = 1280, height = 720, deviceId?: string): Promise<boolean> {
    this.stopCamera();

    const constraints: MediaStreamConstraints = {
      audio: false,
      video: {
        width: { ideal: width },
        height: { ideal: height },
        ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: 'user' }),
      },
    };

    try {
      this.stream = await navigator.mediaDevices.getUserMedia(constraints);
      this.currentDeviceId = deviceId || null;
      this.videoElement.srcObject = this.stream;
      await this.videoElement.play();
      return true;
    } catch (err) {
      console.error('Failed to access webcam:', err);
      // Fallback: try basic video without exact constraints
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        this.videoElement.srcObject = this.stream;
        await this.videoElement.play();
        return true;
      } catch (fallbackErr) {
        console.error('Webcam fallback also failed:', fallbackErr);
        return false;
      }
    }
  }

  stopCamera() {
    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }
    this.videoElement.srcObject = null;
  }

  getVideo(): HTMLVideoElement {
    return this.videoElement;
  }

  get isStreaming(): boolean {
    return !!this.stream && this.stream.active;
  }

  getCurrentDeviceId(): string | null {
    return this.currentDeviceId;
  }
}
