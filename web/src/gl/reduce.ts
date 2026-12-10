import type { Target } from "./target";

/**
 * Reads a small target back to the CPU as RGBA in 0..1, row 0 first. `into` must hold
 * w * h * 4 values. This waits for the GPU, so only use it on targets of a few thousand pixels.
 */
export function readTargetRGBA(
  gl: WebGL2RenderingContext,
  target: Target,
  into: Float32Array,
): Float32Array {
  gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
  gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  if (target.format === "rgba8") {
    const bytes = new Uint8Array(into.length);
    gl.readPixels(0, 0, target.w, target.h, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    for (let i = 0; i < bytes.length; i++) into[i] = (bytes[i] ?? 0) / 255;
  } else {
    gl.readPixels(0, 0, target.w, target.h, gl.RGBA, gl.FLOAT, into);
  }
  return into;
}
