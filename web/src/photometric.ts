// Follows the camera's exposure and white-balance drift, so the plate does not show up as a
// window of a different brightness. Mirrors cloak/plate/photometric.py, in 0..1 units.

export const FIT_WIDTH = 64;
export const FIT_HEIGHT = 36;

export interface FitSamples {
  frame: Float32Array; // RGB per pixel
  plate: Float32Array; // RGB per pixel
  weight: Float32Array; // 1 where the pixel shows plain background
}

/** frame = gain * plate + offset, per RGB channel. */
export interface ColorTransform {
  gain: [number, number, number];
  offset: [number, number, number];
}

export const IDENTITY: ColorTransform = { gain: [1, 1, 1], offset: [0, 0, 0] };

const MIN_SAMPLES = 300; // 13% of the 2304 pixels
const OUTLIER_SIGMAS = 2.5;
const MIN_VARIANCE = 4 / 255 ** 2; // a flatter background cannot tell gain from offset
const GAIN_RANGE = [0.5, 2] as const;
const MAX_OFFSET = 60 / 255;
const SMOOTHING = 0.8; // share of the previous transform kept each frame

/** Least-squares fit on visible background, smoothed over time; `prev` if too little shows. */
export function fitColorTransform(samples: FitSamples, prev: ColorTransform): ColorTransform {
  const visible: number[] = [];
  samples.weight.forEach((w, i) => {
    if (w > 0.99) visible.push(i);
  });
  if (visible.length < MIN_SAMPLES) return prev;

  const next: ColorTransform = { gain: [1, 1, 1], offset: [0, 0, 0] };
  for (const c of [0, 1, 2] as const) {
    const x = Float64Array.from(visible, (i) => samples.plate[i * 3 + c] ?? 0);
    const y = Float64Array.from(visible, (i) => samples.frame[i * 3 + c] ?? 0);
    const rough = fitLine(x, y, () => true);
    const residual = (i: number) => (y[i] ?? 0) - (rough.gain * (x[i] ?? 0) + rough.offset);
    let sum = 0;
    let squares = 0;
    for (let i = 0; i < x.length; i++) {
      sum += residual(i);
      squares += residual(i) ** 2;
    }
    const spread = Math.sqrt(Math.max(squares / x.length - (sum / x.length) ** 2, 0));
    // One refit without outliers: things that moved since the plate was taken.
    const limit = OUTLIER_SIGMAS * spread + 1e-5;
    const fit = fitLine(x, y, (i) => Math.abs(residual(i)) <= limit);
    const gain = Math.min(Math.max(fit.gain, GAIN_RANGE[0]), GAIN_RANGE[1]);
    const offset = Math.min(Math.max(fit.offset, -MAX_OFFSET), MAX_OFFSET);
    next.gain[c] = prev.gain[c] + (1 - SMOOTHING) * (gain - prev.gain[c]);
    next.offset[c] = prev.offset[c] + (1 - SMOOTHING) * (offset - prev.offset[c]);
  }
  return next;
}

function fitLine(x: Float64Array, y: Float64Array, use: (i: number) => boolean) {
  let n = 0;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < x.length; i++) {
    if (!use(i)) continue;
    const a = x[i] ?? 0;
    const b = y[i] ?? 0;
    n++;
    sx += a;
    sy += b;
    sxx += a * a;
    sxy += a * b;
  }
  if (n === 0) return { gain: 1, offset: 0 };
  const meanX = sx / n;
  const meanY = sy / n;
  const variance = sxx / n - meanX * meanX;
  if (variance < MIN_VARIANCE) return { gain: 1, offset: meanY - meanX };
  const gain = (sxy / n - meanX * meanY) / variance;
  return { gain, offset: meanY - gain * meanX };
}
