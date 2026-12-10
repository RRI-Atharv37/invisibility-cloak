import type { ChromaModel } from "../color/chroma";
import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, type Target } from "../gl/target";
import source from "../shaders/chroma.frag.glsl?raw";
import { createPassProgram } from "./shader";

/** Per-pixel likelihood that the frame shows the calibrated cloth. */
export function createChromaPass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "chroma");
  return {
    run(frame: WebGLTexture, model: ChromaModel, output: Target): void {
      bindTarget(gl, output);
      program.use();
      program.setTexture("u_frame", 0, frame);
      program.set1i("u_count", model.components.length);
      program.set2fv("u_mean", new Float32Array(model.components.flatMap((c) => c.mean)));
      program.set3fv("u_inv", new Float32Array(model.components.flatMap((c) => c.invCov)));
      program.set1f("u_kScale", model.kScale);
      drawFullscreen(gl);
    },
    dispose: () => {
      program.dispose();
    },
  };
}
