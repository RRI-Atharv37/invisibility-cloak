import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, type PingPong } from "../gl/target";
import type { ColorTransform } from "../photometric";
import source from "../shaders/plateUpdate.frag.glsl?raw";
import { createPassProgram } from "./shader";

/** Blends visible, still background into the plate, so a changed room does not show. */
export function createPlateUpdatePass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "plateUpdate");
  return {
    run(
      plate: PingPong,
      frame: WebGLTexture,
      alpha: WebGLTexture,
      person: WebGLTexture,
      prob: WebGLTexture,
      transform: ColorTransform,
    ): void {
      bindTarget(gl, plate.write);
      program.use();
      program.setTexture("u_plate", 0, plate.read.tex);
      program.setTexture("u_frame", 1, frame);
      program.setTexture("u_alpha", 2, alpha);
      program.setTexture("u_person", 3, person);
      program.setTexture("u_prob", 4, prob);
      program.set3f("u_gain", ...transform.gain);
      program.set3f("u_offset", ...transform.offset);
      drawFullscreen(gl);
      plate.swap();
    },
    dispose: () => {
      program.dispose();
    },
  };
}
