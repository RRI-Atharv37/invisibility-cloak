import type { GlEnv } from "../gl/context";
import { drawFullscreen } from "../gl/program";
import { bindTarget, createTarget, destroyTarget, type Target } from "../gl/target";
import boxfilter from "../shaders/boxfilter.frag.glsl?raw";
import apply from "../shaders/guidedApply.frag.glsl?raw";
import coefficients from "../shaders/guidedCoef.frag.glsl?raw";
import { createPassProgram } from "./shader";

/**
 * Gray-guide guided filter: snaps the mask edge to edges in the frame. Needs float targets,
 * because its coefficients are signed.
 */
export function createGuidedPass(env: GlEnv, width: number, height: number) {
  const { gl } = env;
  const box = createPassProgram(env, boxfilter, "boxfilter");
  const coef = createPassProgram(env, coefficients, "guidedCoef");
  const out = createPassProgram(env, apply, "guidedApply");
  const first = createTarget(env, width, height, "rgba16f");
  const second = createTarget(env, width, height, "rgba16f");

  const blur = (
    input: WebGLTexture,
    frame: WebGLTexture,
    output: Target,
    axis: "x" | "y",
    pack = false,
  ) => {
    bindTarget(gl, output);
    box.use();
    box.setTexture("u_source", 0, input);
    box.setTexture("u_frame", 1, frame);
    box.set2f("u_step", axis === "x" ? 1 / width : 0, axis === "y" ? 1 / height : 0);
    box.set1i("u_pack", pack ? 1 : 0);
    drawFullscreen(gl);
  };

  return {
    /** `alpha` holds the mask in r and motion in g; so does `output`. */
    run(alpha: WebGLTexture, frame: WebGLTexture, output: Target): void {
      blur(alpha, frame, first, "x", true);
      blur(first.tex, frame, second, "y");
      bindTarget(gl, first);
      coef.use();
      coef.setTexture("u_means", 0, second.tex);
      drawFullscreen(gl);
      blur(first.tex, frame, second, "x");
      blur(second.tex, frame, first, "y");
      bindTarget(gl, output);
      out.use();
      out.setTexture("u_coefficients", 0, first.tex);
      out.setTexture("u_frame", 1, frame);
      out.setTexture("u_motion", 2, alpha);
      drawFullscreen(gl);
    },
    dispose(): void {
      for (const program of [box, coef, out]) program.dispose();
      destroyTarget(gl, first);
      destroyTarget(gl, second);
    },
  };
}
