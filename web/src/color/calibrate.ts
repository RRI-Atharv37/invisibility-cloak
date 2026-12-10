import { CAP, coverCrop } from "../frame";
import { type ChromaModel, fitChromaModel, MIN_CHROMA, rgbToLab } from "./chroma";

/** Where the cloth is held, in capture coordinates, unmirrored. */
export const CALIBRATION_BOX = { x: 480, y: 220, width: 320, height: 280 };
const DURATION_MS = 2000;
const L_PERCENTILES = [0.05, 0.95] as const; // trims deep shadow and specular highlights
// Samples are taken at half the box size, matching the Python app's processing resolution.
const SAMPLE_WIDTH = CALIBRATION_BOX.width / 2;
const SAMPLE_HEIGHT = CALIBRATION_BOX.height / 2;
const MIN_USABLE_PER_FRAME = 2000; // about 9% of the box

export class CalibrationSession {
  private readonly context: OffscreenCanvasRenderingContext2D;
  private readonly lightness: number[] = [];
  private readonly ab: number[] = [];
  private frames = 0;
  private start: number | null = null;
  private elapsedMs = 0;

  constructor() {
    const canvas = new OffscreenCanvas(SAMPLE_WIDTH, SAMPLE_HEIGHT);
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) throw new Error("No 2D canvas for calibration");
    this.context = context;
  }

  add(video: HTMLVideoElement, now: number): void {
    this.start ??= now;
    this.elapsedMs = now - this.start;
    const crop = coverCrop(video);
    const scale = crop.width / CAP.width;
    const box = CALIBRATION_BOX;
    this.context.drawImage(
      video,
      crop.x + box.x * scale,
      crop.y + box.y * scale,
      box.width * scale,
      box.height * scale,
      0,
      0,
      SAMPLE_WIDTH,
      SAMPLE_HEIGHT,
    );
    const { data } = this.context.getImageData(0, 0, SAMPLE_WIDTH, SAMPLE_HEIGHT);
    for (let i = 0; i < data.length; i += 4) {
      const [L, a, b] = rgbToLab(data[i] ?? 0, data[i + 1] ?? 0, data[i + 2] ?? 0);
      this.lightness.push(L);
      this.ab.push(a, b);
    }
    this.frames++;
  }

  get progress(): number {
    return Math.min(this.elapsedMs / DURATION_MS, 1);
  }

  /** The fitted model, or null if the box did not hold enough coloured cloth. */
  finish(): ChromaModel | null {
    // Same precision as the values compared against it, or a flat colour can fall outside.
    const sorted = Float64Array.from(this.lightness).sort();
    const [low, high] = L_PERCENTILES.map((p) => sorted[Math.floor(p * (sorted.length - 1))] ?? 0);
    const usable: number[] = [];
    this.lightness.forEach((L, i) => {
      const a = this.ab[2 * i] ?? 0;
      const b = this.ab[2 * i + 1] ?? 0;
      if (L >= (low ?? 0) && L <= (high ?? 100) && Math.hypot(a, b) >= MIN_CHROMA) {
        usable.push(a, b);
      }
    });
    // Counted per frame: summed over two seconds, even a thumb-sized scrap would pass.
    if (this.frames === 0 || usable.length / 2 / this.frames < MIN_USABLE_PER_FRAME) return null;
    return fitChromaModel(Float32Array.from(usable));
  }
}
