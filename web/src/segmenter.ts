import { FilesetResolver, ImageSegmenter } from "@mediapipe/tasks-vision";
import { CAP, type Crop } from "./frame";
import type { GlEnv } from "./gl/context";
import { readTargetRGBA } from "./gl/reduce";
import { createTarget, destroyTarget } from "./gl/target";
import { createDownsamplePass } from "./passes/downsample";

export const PERSON_WIDTH = 256;
export const PERSON_HEIGHT = 144;

export interface PersonSegmenter {
  /** How likely each pixel is a person, from the last call to `segment`. */
  readonly texture: WebGLTexture;
  readonly delegate: "GPU" | "CPU";
  /** `crop` is the part of the source to keep, in 0..1. */
  segment(source: HTMLVideoElement | ImageData, crop: Crop): void;
  /** The last result on the CPU, PERSON_WIDTH x PERSON_HEIGHT, row 0 first. */
  read(): Float32Array;
  dispose(): void;
}

/** MediaPipe selfie segmentation sharing our WebGL context, or null if it cannot start. */
export async function createPersonSegmenter(env: GlEnv): Promise<PersonSegmenter | null> {
  // MediaPipe hands its masks over as float textures, on either delegate.
  if (env.floatTargets === "none") return null;
  const base = import.meta.env.BASE_URL;
  const canvas = env.gl.canvas as HTMLCanvasElement;
  let created: { segmenter: ImageSegmenter; delegate: "GPU" | "CPU" } | null = null;
  for (const delegate of ["GPU", "CPU"] as const) {
    try {
      const files = await FilesetResolver.forVisionTasks(`${base}mediapipe/1.3.0`);
      const segmenter = await ImageSegmenter.createFromOptions(files, {
        baseOptions: {
          modelAssetPath: `${base}models/selfie_segmenter_landscape.tflite`,
          delegate,
        },
        canvas,
        runningMode: "VIDEO",
        outputConfidenceMasks: true,
        outputCategoryMask: false,
      });
      created = { segmenter, delegate };
      break;
    } catch (error) {
      // MediaPipe does not document what it throws; either way the next option is tried.
      console.warn(`Person segmentation could not start on the ${delegate}`, error);
    }
  }
  if (!created) return null;

  const { segmenter, delegate } = created;
  const copy = createDownsamplePass(env);
  const target = createTarget(env, PERSON_WIDTH, PERSON_HEIGHT, "r16f");
  const pixels = new Float32Array(PERSON_WIDTH * PERSON_HEIGHT * 4);
  let lastTimestamp = 0;

  return {
    texture: target.tex,
    delegate,
    segment(source, crop) {
      // VIDEO mode rejects a timestamp that does not increase.
      lastTimestamp = Math.max(lastTimestamp + 1, Math.round(performance.now()));
      segmenter.segmentForVideo(source, lastTimestamp, (result) => {
        // This model has a single output channel, which is the person. The mask is only valid
        // inside this callback, so it is copied into a texture of our own.
        const mask = result.confidenceMasks?.[0];
        if (mask) copy.run(mask.getAsWebGLTexture(), target, crop);
      });
      // MediaPipe resizes a shared canvas to match its input.
      if (canvas.width !== CAP.width || canvas.height !== CAP.height) {
        canvas.width = CAP.width;
        canvas.height = CAP.height;
      }
    },
    read() {
      readTargetRGBA(env.gl, target, pixels);
      return Float32Array.from(
        { length: PERSON_WIDTH * PERSON_HEIGHT },
        (_, i) => pixels[i * 4] ?? 0,
      );
    },
    dispose() {
      segmenter.close();
      copy.dispose();
      destroyTarget(env.gl, target);
    },
  };
}
