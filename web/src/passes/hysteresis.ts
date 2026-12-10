import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, type PingPong } from "../gl/target";
import source from "../shaders/hysteresis.frag.glsl?raw";
import { createPassProgram } from "./shader";

const ITERATIONS = 6; // each lets a strong region claim one more ring of weak pixels

/** Keeps weak pixels only where they connect to a strong one. The result is `state.read`. */
export function createHysteresisPass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "hysteresis");
  return {
    run(prob: WebGLTexture, state: PingPong): void {
      program.use();
      for (let i = 0; i <= ITERATIONS; i++) {
        bindTarget(gl, state.write);
        program.setTexture("u_prob", 0, prob);
        program.setTexture("u_state", 1, state.read.tex);
        program.set1i("u_first", i === 0 ? 1 : 0);
        drawFullscreen(gl);
        state.swap();
      }
    },
    dispose: () => {
      program.dispose();
    },
  };
}
