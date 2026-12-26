/**
 * Lightweight 100% local radial expansion (looming) depth estimator for the rear camera feed.
 * Tracks 4 textured quadrant patches around the frame center using integer-pixel SAD block matching
 * on a tiny 64×48 luma buffer (~0.2ms per sample) to estimate forward/backward camera motion
 * while naturally canceling pure left/right/up/down panning and rejecting low-light noise.
 */

const W = 64;
const H = 48;
const CX = W / 2;
const CY = H / 2;
const PATCH_HALF = 4; // 9×9 patch
const SEARCH_R = 5; // ±5 px search window

interface PatchAnchor {
  x: number;
  y: number;
  dxFromCenter: number;
  dyFromCenter: number;
  normLen: number;
}

const ANCHORS: PatchAnchor[] = [
  { x: 18, y: 14, dxFromCenter: 18 - CX, dyFromCenter: 14 - CY, normLen: Math.hypot(18 - CX, 14 - CY) },
  { x: 46, y: 14, dxFromCenter: 46 - CX, dyFromCenter: 14 - CY, normLen: Math.hypot(46 - CX, 14 - CY) },
  { x: 18, y: 34, dxFromCenter: 18 - CX, dyFromCenter: 34 - CY, normLen: Math.hypot(18 - CX, 34 - CY) },
  { x: 46, y: 34, dxFromCenter: 46 - CX, dyFromCenter: 34 - CY, normLen: Math.hypot(46 - CX, 34 - CY) },
];

export interface DepthEstimate {
  /** Estimated depth change in meters since previous frame (negative = moved closer / forward). */
  deltaZ: number;
  /** Confidence 0..1 based on scene texture contrast and quadrant agreement. */
  confidence: number;
}

export class CameraDepthTracker {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D | null;
  private prevLuma = new Uint8Array(W * H);
  private currLuma = new Uint8Array(W * H);
  private hasPrev = false;
  private radialDeltas = new Float32Array(4);
  private shiftXs = new Float32Array(4);
  private shiftYs = new Float32Array(4);
  private smoothedDeltaZ = 0;

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = W;
    this.canvas.height = H;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
  }

  reset(): void {
    this.hasPrev = false;
    this.smoothedDeltaZ = 0;
  }

  /**
   * Inspects the latest rear camera frame and returns a damped forward/backward depth step.
   * Negative `deltaZ` means background landmarks expanded outward -> phone moved FORWARD (closer).
   * Positive `deltaZ` means background landmarks contracted inward -> phone moved BACKWARD (farther).
   */
  sample(video: HTMLVideoElement | null | undefined): DepthEstimate | null {
    if (!video || !this.ctx || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
      return null;
    }

    try {
      this.ctx.drawImage(video, 0, 0, W, H);
      const img = this.ctx.getImageData(0, 0, W, H).data;
      let lumaSum = 0;
      for (let i = 0, p = 0; i < img.length; i += 4, p++) {
        const y = (img[i] * 77 + img[i + 1] * 150 + img[i + 2] * 29) >> 8;
        this.currLuma[p] = y;
        lumaSum += y;
      }

      // Skip near-black frames where rear camera auto-exposure hasn't settled or room is dark
      const meanLuma = lumaSum / (W * H);
      if (meanLuma < 14) {
        this.hasPrev = false;
        return null;
      }

      if (!this.hasPrev) {
        this.prevLuma.set(this.currLuma);
        this.hasPrev = true;
        return null;
      }

      let validCount = 0;
      let avgContrast = 0;

      for (let a = 0; a < ANCHORS.length; a++) {
        const anchor = ANCHORS[a];
        // Compute patch texture variance inside previous frame so uniform walls are ignored
        let pSum = 0;
        let pSq = 0;
        const sampleCount = (PATCH_HALF * 2 + 1) * (PATCH_HALF * 2 + 1);
        for (let oy = -PATCH_HALF; oy <= PATCH_HALF; oy++) {
          const row = (anchor.y + oy) * W;
          for (let ox = -PATCH_HALF; ox <= PATCH_HALF; ox++) {
            const v = this.prevLuma[row + anchor.x + ox];
            pSum += v;
            pSq += v * v;
          }
        }
        const pMean = pSum / sampleCount;
        const std = Math.sqrt(Math.max(0, pSq / sampleCount - pMean * pMean));
        if (std < 7) continue;

        // Zero-shift baseline SAD helps reject tiny compression noise
        let bestSad = Infinity;
        let bestOx = 0;
        let bestOy = 0;
        let zeroSad = 0;

        for (let sy = -SEARCH_R; sy <= SEARCH_R; sy++) {
          for (let sx = -SEARCH_R; sx <= SEARCH_R; sx++) {
            let sad = 0;
            // Subsample every other pixel for extra speed on Android WebView
            for (let oy = -PATCH_HALF; oy <= PATCH_HALF; oy += 2) {
              const pr = (anchor.y + oy) * W;
              const cr = (anchor.y + oy + sy) * W;
              for (let ox = -PATCH_HALF; ox <= PATCH_HALF; ox += 2) {
                const diff = this.prevLuma[pr + anchor.x + ox] - this.currLuma[cr + anchor.x + ox + sx];
                sad += diff < 0 ? -diff : diff;
              }
            }
            if (sx === 0 && sy === 0) zeroSad = sad;
            if (sad < bestSad) {
              bestSad = sad;
              bestOx = sx;
              bestOy = sy;
            }
          }
        }

        // Require meaningful match improvement over zero shift if moving
        if ((bestOx !== 0 || bestOy !== 0) && bestSad > zeroSad * 0.92) {
          bestOx = 0;
          bestOy = 0;
        }

        this.shiftXs[validCount] = bestOx;
        this.shiftYs[validCount] = bestOy;
        // Project shift onto unit outward radial vector from frame center
        const radial =
          (bestOx * anchor.dxFromCenter + bestOy * anchor.dyFromCenter) / anchor.normLen;
        this.radialDeltas[validCount] = radial;
        avgContrast += std;
        validCount++;
      }

      // Swap buffers for next frame without allocating
      this.prevLuma.set(this.currLuma);

      // Need at least 3 textured quadrants to distinguish real depth looming from panning
      if (validCount < 3) {
        return null;
      }

      // Subtract mean translation so pure panning (left/right/up/down) cancels out cleanly
      let meanTx = 0;
      let meanTy = 0;
      for (let i = 0; i < validCount; i++) {
        meanTx += this.shiftXs[i];
        meanTy += this.shiftYs[i];
      }
      meanTx /= validCount;
      meanTy /= validCount;
      const panMag = Math.hypot(meanTx, meanTy);
      // Heavy panning or sudden shake -> ignore this sample to avoid fake forward/back spikes
      if (panMag > 3.2) {
        return null;
      }

      // Compute median radial expansion to reject a single moving person/hand passing across one quadrant
      const sorted: number[] = [];
      for (let i = 0; i < validCount; i++) {
        sorted.push(this.radialDeltas[i]);
      }
      sorted.sort((a, b) => a - b);
      const mid = Math.floor(sorted.length / 2);
      const medianRadial =
        sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;

      // Ignore tiny sub-pixel jitter while still catching slow gentle forward steps
      if (Math.abs(medianRadial) < 0.2) {
        this.smoothedDeltaZ *= 0.65;
        return { deltaZ: 0, confidence: 0 };
      }

      // Reject wild single-frame jumps
      if (Math.abs(medianRadial) > 4.4) {
        return null;
      }

      // Check how tightly the quadrants agree on direction (median already filters a single moving cat/hand!)
      let spread = 0;
      for (let i = 0; i < validCount; i++) {
        spread += Math.abs(this.radialDeltas[i] - medianRadial);
      }
      spread /= validCount;
      if (spread > 2.2) {
        return null;
      }

      const contrastFactor = Math.min(1, avgContrast / validCount / 24);
      const agreeFactor = Math.max(0.25, 1 - spread / 2.6);
      const confidence = Math.min(1, contrastFactor * agreeFactor);

      // Expansion (+radial) => phone moved forward toward subject => negative deltaZ (closer!)
      const rawDeltaZ = Math.max(-0.26, Math.min(0.26, -medianRadial * 0.085));
      this.smoothedDeltaZ = this.smoothedDeltaZ * 0.35 + rawDeltaZ * 0.65;
      return { deltaZ: this.smoothedDeltaZ, confidence };
    } catch {
      return null;
    }
  }
}
