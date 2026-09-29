/**
 * 1€ (One Euro) Filter for real-time landmark smoothing and jitter removal
 * References: Casiez, G., Roussel, N. and Vogel, D. (2012)
 */

class LowPassFilter {
  private y: number | null = null;
  private s: number | null = null;

  setAlpha(alpha: number) {
    if (alpha <= 0 || alpha > 1) {
      throw new Error(`Alpha must be in (0, 1], got ${alpha}`);
    }
  }

  filter(value: number, alpha: number): number {
    if (this.y === null) {
      this.s = value;
      this.y = value;
    } else {
      this.y = alpha * value + (1.0 - alpha) * (this.s ?? value);
      this.s = this.y;
    }
    return this.y;
  }

  hasLast(): boolean {
    return this.y !== null;
  }

  last(): number {
    return this.y ?? 0;
  }

  reset() {
    this.y = null;
    this.s = null;
  }
}

export class OneEuroFilter {
  private mincutoff: number;
  private beta: number;
  private dcutoff: number;
  private xFilter = new LowPassFilter();
  private dxFilter = new LowPassFilter();
  private lastTime: number | null = null;

  constructor(mincutoff = 1.0, beta = 0.007, dcutoff = 1.0) {
    this.mincutoff = mincutoff;
    this.beta = beta;
    this.dcutoff = dcutoff;
  }

  private alpha(cutoff: number, dt: number): number {
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / dt);
  }

  filter(value: number, timestamp = performance.now() / 1000): number {
    if (this.lastTime === null) {
      this.lastTime = timestamp;
      return this.xFilter.filter(value, 1.0);
    }

    const dt = Math.max(timestamp - this.lastTime, 1e-4);
    this.lastTime = timestamp;

    const dx = this.xFilter.hasLast() ? (value - this.xFilter.last()) / dt : 0;
    const edx = this.dxFilter.filter(dx, this.alpha(this.dcutoff, dt));
    const cutoff = this.mincutoff + this.beta * Math.abs(edx);

    return this.xFilter.filter(value, this.alpha(cutoff, dt));
  }

  reset() {
    this.xFilter.reset();
    this.dxFilter.reset();
    this.lastTime = null;
  }
}
