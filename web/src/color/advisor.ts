// Which cloth colour would be easiest to tell apart from this particular background.
// Mirrors cloak/color/advisor.py.

import { PROC } from "../frame";
import type { PlateImage } from "../plate/capture";
import { PERSON_HEIGHT, PERSON_WIDTH } from "../segmenter";
import { type ChromaModel, DARK_L, MIN_CHROMA, rgbToLab } from "./chroma";

export interface ColorAdvice {
  name: string;
  css: string;
  score: number;
  verdict: "good" | "risky" | "avoid";
}

// name, typical a*b* of the cloth, display colour
const CANDIDATES: readonly [string, number, number, string][] = [
  ["green", -50, 40, "#3caa3c"],
  ["blue", 15, -55, "#1e5ac8"],
  ["red", 60, 40, "#c82828"],
  ["magenta", 60, -35, "#be3cb4"],
  ["yellow", -5, 70, "#e6d228"],
  ["orange", 35, 60, "#f0821e"],
  ["cyan", -35, -20, "#28c8c8"],
  ["purple", 35, -45, "#6e3296"],
];
const CLOTH_SIGMA = 10; // assumed colour spread of a plain cloth, a*b* units
const CONFUSION_SIGMAS = 3;
const WORST_FRACTION = 0.02; // this much of the background looking like the cloth scores zero
const NO_PERSON_PROB = 0.2;

/** Scores each candidate against the coloured part of the background, best first. */
export function rankClothColors(plate: PlateImage, person: Float32Array | null): ColorAdvice[] {
  const background: [number, number][] = [];
  forEachBackgroundPixel(plate, person, (_, a, b) => {
    if (Math.hypot(a, b) >= MIN_CHROMA) background.push([a, b]);
  });
  const reach = (CONFUSION_SIGMAS * CLOTH_SIGMA) ** 2;
  return CANDIDATES.map(([name, a, b, css]) => {
    let close = 0;
    for (const [x, y] of background) if ((x - a) ** 2 + (y - b) ** 2 < reach) close++;
    const fraction = background.length > 0 ? close / background.length : 0;
    const score = 1 - Math.min(fraction / WORST_FRACTION, 1);
    const verdict = score >= 0.8 ? "good" : score >= 0.4 ? "risky" : "avoid";
    return { name, css, score, verdict } as const;
  }).sort((x, y) => y.score - x.score);
}

/** Fraction of the background that the calibrated model would mistake for cloth. */
export function modelBackgroundLeak(
  model: ChromaModel,
  plate: PlateImage,
  person: Float32Array | null,
): number {
  let total = 0;
  let leaking = 0;
  const limit = 2 * model.kScale ** 2 * Math.LN2; // squared distance at which probability is 0.5
  forEachBackgroundPixel(plate, person, (L, a, b) => {
    total++;
    if (L < DARK_L && Math.hypot(a, b) < MIN_CHROMA) return;
    const near = model.components.some(({ mean, invCov: [p, q, r] }) => {
      const da = a - mean[0];
      const db = b - mean[1];
      return da * (p * da + 2 * q * db) + r * db * db <= limit;
    });
    if (near) leaking++;
  });
  return total > 0 ? leaking / total : 0;
}

/** Visits the plate at processing resolution, skipping pixels that show a person. */
function forEachBackgroundPixel(
  plate: PlateImage,
  person: Float32Array | null,
  visit: (L: number, a: number, b: number) => void,
): void {
  for (let y = 0; y < PROC.height; y++) {
    for (let x = 0; x < PROC.width; x++) {
      if (person) {
        const px = Math.floor((x * PERSON_WIDTH) / PROC.width);
        const py = Math.floor((y * PERSON_HEIGHT) / PROC.height);
        if ((person[py * PERSON_WIDTH + px] ?? 0) >= NO_PERSON_PROB) continue;
      }
      const row = Math.floor((y * plate.height) / PROC.height);
      const column = Math.floor((x * plate.width) / PROC.width);
      const i = (row * plate.width + column) * 4;
      visit(...rgbToLab(plate.rgba[i] ?? 0, plate.rgba[i + 1] ?? 0, plate.rgba[i + 2] ?? 0));
    }
  }
}
