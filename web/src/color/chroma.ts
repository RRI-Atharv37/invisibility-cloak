// Cloth colour as a Gaussian mixture over Lab a*b*, mirroring cloak/color/chroma_model.py.

export interface ChromaComponent {
  weight: number;
  mean: [number, number];
  /** a, b, c of the symmetric inverse covariance [[a, b], [b, c]]. */
  invCov: [number, number, number];
}

export interface ChromaModel {
  components: ChromaComponent[];
  kScale: number;
  /** Unit a*b* vector toward the dominant colour; zero for a colourless cloth. */
  dir: [number, number];
}

export const DEFAULT_K_SCALE = 2.0;
export const MIN_CHROMA = 6.0; // below this the hue of a pixel is mostly noise
export const DARK_L = 20.0;
const MAX_FIT_SAMPLES = 20_000;
const EM_ITERATIONS = 40;
const EM_TOLERANCE_PER_SAMPLE = 1e-4;
const COV_FLOOR = 4.0; // added to the diagonal, squared a*b* units; covers sensor noise
const KMEANS_ITERATIONS = 20;
const KMEANS_ATTEMPTS = 3;

const LINEAR = new Float64Array(256).map((_, i) => {
  const c = i / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
});

/** sRGB 0..255 to CIE Lab (D65) in true units. shaders/lab.glsl does the same on the GPU. */
export function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const lr = LINEAR[r] ?? 0;
  const lg = LINEAR[g] ?? 0;
  const lb = LINEAR[b] ?? 0;
  const fx = labCurve((0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047);
  const fy = labCurve(0.2126729 * lr + 0.7151522 * lg + 0.072175 * lb);
  const fz = labCurve((0.0193339 * lr + 0.119192 * lg + 0.9503041 * lb) / 1.08883);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function labCurve(t: number): number {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
}

/** Seeded generator, so the same cloth always gives the same model. */
export function mulberry32(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Gaussian {
  weight: number;
  a: number;
  b: number;
  saa: number;
  sab: number;
  sbb: number;
}

/**
 * Fits 1..maxK components by EM to interleaved a, b samples and keeps the lowest-BIC mixture.
 */
export function fitChromaModel(samplesAB: Float32Array, maxK = 3): ChromaModel {
  const random = mulberry32(0);
  const samples = subsample(samplesAB, MAX_FIT_SAMPLES, random);
  const n = samples.length / 2;
  let best: Gaussian[] = [];
  let bestBic = Infinity;
  for (let k = 1; k <= maxK; k++) {
    const fit = fitMixture(samples, k, random);
    const bic = -2 * fit.logLikelihood + (6 * k - 1) * Math.log(n);
    if (bic < bestBic) {
      best = fit.mixture;
      bestBic = bic;
    }
  }

  const heaviest = best.reduce((top, g) => (g.weight > top.weight ? g : top));
  const chroma = Math.hypot(heaviest.a, heaviest.b);
  return {
    components: best.map((g) => {
      const det = g.saa * g.sbb - g.sab * g.sab;
      return {
        weight: g.weight,
        mean: [g.a, g.b],
        invCov: [g.sbb / det, -g.sab / det, g.saa / det],
      };
    }),
    kScale: DEFAULT_K_SCALE,
    dir: chroma >= MIN_CHROMA ? [heaviest.a / chroma, heaviest.b / chroma] : [0, 0],
  };
}

function subsample(samples: Float32Array, limit: number, random: () => number): Float32Array {
  const n = samples.length / 2;
  if (n <= limit) return samples;
  const order = new Uint32Array(n).map((_, i) => i);
  const out = new Float32Array(limit * 2);
  for (let i = 0; i < limit; i++) {
    const j = i + Math.floor(random() * (n - i));
    const picked = order[j] ?? 0;
    order[j] = order[i] ?? 0;
    out[2 * i] = samples[2 * picked] ?? 0;
    out[2 * i + 1] = samples[2 * picked + 1] ?? 0;
  }
  return out;
}

function fitMixture(samples: Float32Array, k: number, random: () => number) {
  const n = samples.length / 2;
  const responsibilities = new Float64Array(n * k);
  kMeans(samples, k, random).forEach((label, i) => {
    responsibilities[i * k + label] = 1;
  });
  let mixture = maximise(samples, responsibilities, k);

  let previous = -Infinity;
  let logLikelihood = previous;
  const logJoint = new Float64Array(k);
  for (let iteration = 0; iteration < EM_ITERATIONS; iteration++) {
    const terms = mixture.map((g) => {
      const det = g.saa * g.sbb - g.sab * g.sab;
      return {
        ...g,
        det,
        constant: Math.log(g.weight) - 0.5 * Math.log(det) - Math.log(2 * Math.PI),
      };
    });
    logLikelihood = 0;
    for (let i = 0; i < n; i++) {
      const a = samples[2 * i] ?? 0;
      const b = samples[2 * i + 1] ?? 0;
      let peak = -Infinity;
      terms.forEach((g, j) => {
        const da = a - g.a;
        const db = b - g.b;
        const d2 = (g.sbb * da * da - 2 * g.sab * da * db + g.saa * db * db) / g.det;
        const value = g.constant - 0.5 * d2;
        logJoint[j] = value;
        peak = Math.max(peak, value);
      });
      let sum = 0;
      for (const value of logJoint) sum += Math.exp(value - peak);
      const total = peak + Math.log(sum);
      logLikelihood += total;
      for (let j = 0; j < k; j++) {
        responsibilities[i * k + j] = Math.exp((logJoint[j] ?? 0) - total);
      }
    }
    if (Math.abs(logLikelihood - previous) < EM_TOLERANCE_PER_SAMPLE * n) break;
    previous = logLikelihood;
    mixture = maximise(samples, responsibilities, k);
  }
  return { mixture, logLikelihood };
}

function maximise(samples: Float32Array, responsibilities: Float64Array, k: number): Gaussian[] {
  const n = samples.length / 2;
  const mixture: Gaussian[] = [];
  let total = 0;
  for (let j = 0; j < k; j++) {
    let count = 1e-9; // a component can end up owning nothing
    let sumA = 0;
    let sumB = 0;
    for (let i = 0; i < n; i++) {
      const r = responsibilities[i * k + j] ?? 0;
      count += r;
      sumA += r * (samples[2 * i] ?? 0);
      sumB += r * (samples[2 * i + 1] ?? 0);
    }
    const a = sumA / count;
    const b = sumB / count;
    let saa = 0;
    let sab = 0;
    let sbb = 0;
    for (let i = 0; i < n; i++) {
      const r = responsibilities[i * k + j] ?? 0;
      const da = (samples[2 * i] ?? 0) - a;
      const db = (samples[2 * i + 1] ?? 0) - b;
      saa += r * da * da;
      sab += r * da * db;
      sbb += r * db * db;
    }
    total += count;
    mixture.push({
      weight: count,
      a,
      b,
      saa: saa / count + COV_FLOOR,
      sab: sab / count,
      sbb: sbb / count + COV_FLOOR,
    });
  }
  for (const g of mixture) g.weight /= total;
  return mixture;
}

/** Lloyd's algorithm with k-means++ seeding, best of a few attempts. */
function kMeans(samples: Float32Array, k: number, random: () => number): Uint8Array {
  const n = samples.length / 2;
  const distance = (i: number, centre: [number, number]) =>
    ((samples[2 * i] ?? 0) - centre[0]) ** 2 + ((samples[2 * i + 1] ?? 0) - centre[1]) ** 2;
  const sample = (i: number): [number, number] => [samples[2 * i] ?? 0, samples[2 * i + 1] ?? 0];

  let bestLabels = new Uint8Array(n);
  let bestSpread = Infinity;
  for (let attempt = 0; attempt < KMEANS_ATTEMPTS; attempt++) {
    const centres = [sample(Math.floor(random() * n))];
    const nearest = new Float64Array(n).fill(Infinity);
    while (centres.length < k) {
      const last = centres[centres.length - 1] ?? [0, 0];
      let total = 0;
      for (let i = 0; i < n; i++) {
        nearest[i] = Math.min(nearest[i] ?? 0, distance(i, last));
        total += nearest[i] ?? 0;
      }
      let remaining = random() * total;
      let pick = 0;
      while (pick < n - 1 && remaining > (nearest[pick] ?? 0)) remaining -= nearest[pick++] ?? 0;
      centres.push(sample(pick));
    }

    const labels = new Uint8Array(n);
    let spread = 0;
    for (let iteration = 0; iteration < KMEANS_ITERATIONS; iteration++) {
      const sums = centres.map(() => ({ a: 0, b: 0, count: 0 }));
      spread = 0;
      for (let i = 0; i < n; i++) {
        let label = 0;
        let best = Infinity;
        centres.forEach((centre, j) => {
          const d = distance(i, centre);
          if (d < best) {
            best = d;
            label = j;
          }
        });
        labels[i] = label;
        spread += best;
        const sum = sums[label];
        if (sum) {
          sum.a += samples[2 * i] ?? 0;
          sum.b += samples[2 * i + 1] ?? 0;
          sum.count++;
        }
      }
      sums.forEach((sum, j) => {
        if (sum.count > 0) centres[j] = [sum.a / sum.count, sum.b / sum.count];
      });
    }
    if (spread < bestSpread) {
      bestSpread = spread;
      bestLabels = labels;
    }
  }
  return bestLabels;
}
