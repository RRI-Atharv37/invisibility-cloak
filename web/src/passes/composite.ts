import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, type Target } from "../gl/target";
import type { ColorTransform } from "../photometric";
import source from "../shaders/composite.frag.glsl?raw";
import { createPassProgram } from "./shader";

export interface CompositeInput {
  frame: WebGLTexture;
  plate: WebGLTexture;
  alpha: WebGLTexture;
  presence: number;
  transform: ColorTransform;
  /** Cloth hue in a*b*; [0, 0] switches despill off. */
  despillDir: [number, number];
}

/** Shows the colour-matched plate where the cloth is, and removes its colour cast nearby. */
export function createCompositePass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "composite");
  return {
    run(input: CompositeInput, output: Target): void {
      bindTarget(gl, output);
      program.use();
      program.setTexture("u_frame", 0, input.frame);
      program.setTexture("u_plate", 1, input.plate);
      program.setTexture("u_alpha", 2, input.alpha);
      program.set1f("u_presence", input.presence);
      program.set3f("u_gain", ...input.transform.gain);
      program.set3f("u_offset", ...input.transform.offset);
      program.set2f("u_dir", ...input.despillDir);
      drawFullscreen(gl);
    },
    dispose: () => {
      program.dispose();
    },
  };
}
