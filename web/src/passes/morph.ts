import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, type PingPong } from "../gl/target";
import source from "../shaders/morph.frag.glsl?raw";
import { createPassProgram } from "./shader";

const CLOSE_STEPS = [false, false, true, true]; // two 3x3 dilations, then two erosions

/** Morphological close of `mask.read`, sealing pinholes and thin cracks. */
export function createClosePass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "morph");
  return {
    run(mask: PingPong): void {
      program.use();
      for (const erode of CLOSE_STEPS) {
        bindTarget(gl, mask.write);
        program.setTexture("u_mask", 0, mask.read.tex);
        program.set1i("u_erode", erode ? 1 : 0);
        drawFullscreen(gl);
        mask.swap();
      }
    },
    dispose: () => {
      program.dispose();
    },
  };
}
