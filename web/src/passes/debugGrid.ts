import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import source from "../shaders/debugGrid.frag.glsl?raw";
import { createPassProgram } from "./shader";

export interface DebugLayers {
  frame: WebGLTexture;
  prob: WebGLTexture;
  mask: WebGLTexture;
  person: WebGLTexture;
  plate: WebGLTexture;
  output: WebGLTexture;
}

/** In the order the grid shows them. */
export const DEBUG_LABELS = [
  "Camera",
  "Cloth likelihood",
  "Mask",
  "Person",
  "Background",
  "Output",
];

/** Draws the six processing layers as a 3x2 grid on the canvas. */
export function createDebugGridPass(env: GlEnv) {
  const { gl } = env;
  const program = createPassProgram(env, source, "debugGrid");
  return {
    run(layers: DebugLayers): void {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
      program.use();
      program.setTexture("u_frame", 0, layers.frame);
      program.setTexture("u_prob", 1, layers.prob);
      program.setTexture("u_mask", 2, layers.mask);
      program.setTexture("u_person", 3, layers.person);
      program.setTexture("u_plate", 4, layers.plate);
      program.setTexture("u_output", 5, layers.output);
      drawFullscreen(gl);
    },
    dispose: () => {
      program.dispose();
    },
  };
}
