import type { Crop } from "../frame";
import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, type Target } from "../gl/target";
import source from "../shaders/downsample.frag.glsl?raw";
import { createPassProgram } from "./shader";

const WHOLE: Crop = { x: 0, y: 0, width: 1, height: 1 };

/** Resamples a texture into a target, optionally taking only `crop` (in 0..1) of it. */
export function createDownsamplePass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "downsample");
  return {
    run(input: WebGLTexture, output: Target, crop: Crop = WHOLE): void {
      bindTarget(gl, output);
      program.use();
      program.setTexture("u_source", 0, input);
      program.set2f("u_offset", crop.x, crop.y);
      program.set2f("u_scale", crop.width, crop.height);
      drawFullscreen(gl);
    },
    dispose: () => {
      program.dispose();
    },
  };
}
