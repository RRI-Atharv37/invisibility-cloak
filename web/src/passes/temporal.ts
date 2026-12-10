import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, type PingPong } from "../gl/target";
import source from "../shaders/temporal.frag.glsl?raw";
import { createPassProgram } from "./shader";

export interface TemporalInput {
  mask: WebGLTexture;
  frame: WebGLTexture;
  prevFrame: WebGLTexture;
  /** Null switches the person guard off. */
  person: WebGLTexture | null;
  smooth: boolean;
  /** True on the first frame, when there is no history to blend with. */
  reset: boolean;
}

/** Person guard, then a motion-adaptive average over time. The result is `alpha.read`. */
export function createTemporalPass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "temporal");
  return {
    run(input: TemporalInput, alpha: PingPong): void {
      bindTarget(gl, alpha.write);
      program.use();
      program.setTexture("u_mask", 0, input.mask);
      program.setTexture("u_frame", 1, input.frame);
      program.setTexture("u_prevFrame", 2, input.prevFrame);
      program.setTexture("u_prevAlpha", 3, alpha.read.tex);
      program.setTexture("u_person", 4, input.person ?? input.mask);
      program.set1i("u_guard", input.person ? 1 : 0);
      program.set1i("u_smooth", input.smooth ? 1 : 0);
      program.set1i("u_reset", input.reset ? 1 : 0);
      drawFullscreen(gl);
      alpha.swap();
    },
    dispose: () => {
      program.dispose();
    },
  };
}
