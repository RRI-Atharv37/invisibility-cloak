import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { readTargetRGBA } from "../gl/reduce";
import { bindTarget, createTarget, destroyTarget } from "../gl/target";
import { FIT_HEIGHT, FIT_WIDTH, type FitSamples } from "../photometric";
import source from "../shaders/photometricSample.frag.glsl?raw";
import { createPassProgram } from "./shader";

/** Shrinks frame, plate and background weight to 64x36 and reads them back for the fit. */
export function createPhotometricPass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "photometricSample");
  const atlas = createTarget(env, FIT_WIDTH * 3, FIT_HEIGHT, "rgba16f");
  const pixels = new Float32Array(atlas.w * atlas.h * 4);
  const count = FIT_WIDTH * FIT_HEIGHT;
  const samples: FitSamples = {
    frame: new Float32Array(count * 3),
    plate: new Float32Array(count * 3),
    weight: new Float32Array(count),
  };
  return {
    run(
      frame: WebGLTexture,
      plate: WebGLTexture,
      alpha: WebGLTexture,
      person: WebGLTexture | null,
      prob: WebGLTexture,
    ): FitSamples {
      bindTarget(gl, atlas);
      program.use();
      program.setTexture("u_frame", 0, frame);
      program.setTexture("u_plate", 1, plate);
      program.setTexture("u_alpha", 2, alpha);
      program.setTexture("u_person", 3, person ?? alpha);
      program.set1i("u_hasPerson", person ? 1 : 0);
      program.setTexture("u_prob", 4, prob);
      drawFullscreen(gl);
      readTargetRGBA(gl, atlas, pixels);
      for (let i = 0; i < count; i++) {
        const x = i % FIT_WIDTH;
        const row = Math.floor(i / FIT_WIDTH) * atlas.w;
        for (let c = 0; c < 3; c++) {
          samples.frame[i * 3 + c] = pixels[(row + x) * 4 + c] ?? 0;
          samples.plate[i * 3 + c] = pixels[(row + x + FIT_WIDTH) * 4 + c] ?? 0;
        }
        samples.weight[i] = pixels[(row + x + 2 * FIT_WIDTH) * 4] ?? 0;
      }
      return samples;
    },
    dispose(): void {
      program.dispose();
      destroyTarget(gl, atlas);
    },
  };
}
