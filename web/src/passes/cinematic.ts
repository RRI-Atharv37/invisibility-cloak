import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, type Target } from "../gl/target";
import source from "../shaders/cinematic.frag.glsl?raw";
import type { CompositeInput } from "./composite";
import { createPassProgram } from "./shader";

/** Heat-haze look: the hidden cloth bends the background behind it. */
export function createCinematicPass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "cinematic");
  return {
    run(composite: WebGLTexture, input: CompositeInput, seconds: number, output: Target): void {
      bindTarget(gl, output);
      program.use();
      program.setTexture("u_composite", 0, composite);
      program.setTexture("u_plate", 1, input.plate);
      program.setTexture("u_alpha", 2, input.alpha);
      program.set1f("u_presence", input.presence);
      program.set3f("u_gain", ...input.transform.gain);
      program.set3f("u_offset", ...input.transform.offset);
      program.set1f("u_time", seconds);
      drawFullscreen(gl);
    },
    dispose: () => {
      program.dispose();
    },
  };
}
