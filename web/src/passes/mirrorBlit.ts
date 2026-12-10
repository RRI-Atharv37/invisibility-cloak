import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import source from "../shaders/blit.frag.glsl?raw";
import { createPassProgram } from "./shader";

/** Draws a texture to the canvas, mirrored like a selfie camera. */
export function createMirrorBlitPass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "blit");
  return {
    run(input: WebGLTexture): void {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      program.use();
      program.setTexture("u_source", 0, input);
      drawFullscreen(gl);
    },
    dispose: () => {
      program.dispose();
    },
  };
}
