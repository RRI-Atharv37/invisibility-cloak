export interface GlEnv {
  gl: WebGL2RenderingContext;
  floatTargets: "f16" | "f32" | "none";
  linearFloat: boolean;
}

export function createGl(canvas: HTMLCanvasElement): GlEnv | null {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false });
  if (!gl) return null;
  let floatTargets: GlEnv["floatTargets"] = "none";
  if (gl.getExtension("EXT_color_buffer_half_float")) floatTargets = "f16";
  else if (gl.getExtension("EXT_color_buffer_float")) floatTargets = "f32";
  return { gl, floatTargets, linearFloat: gl.getExtension("OES_texture_float_linear") !== null };
}
