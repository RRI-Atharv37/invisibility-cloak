import type { GlEnv } from "./context";

export type TargetFormat = "rgba8" | "rgba16f" | "r16f";

export interface Target {
  tex: WebGLTexture;
  fbo: WebGLFramebuffer;
  w: number;
  h: number;
  format: TargetFormat;
}

export interface PingPong {
  read: Target;
  write: Target;
  swap(): void;
}

export function createTexture(gl: WebGL2RenderingContext): WebGLTexture {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return texture;
}

/** A texture that can be rendered into. Float formats degrade to rgba8 where unsupported. */
export function createTarget(env: GlEnv, w: number, h: number, format: TargetFormat): Target {
  const { gl } = env;
  const actual = env.floatTargets === "none" ? "rgba8" : format;
  const internal = { rgba8: gl.RGBA8, rgba16f: gl.RGBA16F, r16f: gl.R16F }[actual];
  const tex = createTexture(gl);
  gl.texStorage2D(gl.TEXTURE_2D, 1, internal, w, h);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    throw new Error(`Cannot render into a ${actual} texture (status ${status})`);
  }
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  return { tex, fbo, w, h, format: actual };
}

export function createPingPong(env: GlEnv, w: number, h: number, format: TargetFormat): PingPong {
  const pair: PingPong = {
    read: createTarget(env, w, h, format),
    write: createTarget(env, w, h, format),
    swap: () => {
      [pair.read, pair.write] = [pair.write, pair.read];
    },
  };
  return pair;
}

export function bindTarget(gl: WebGL2RenderingContext, target: Target): void {
  gl.bindFramebuffer(gl.FRAMEBUFFER, target.fbo);
  gl.viewport(0, 0, target.w, target.h);
}

export function destroyTarget(gl: WebGL2RenderingContext, target: Target): void {
  gl.deleteFramebuffer(target.fbo);
  gl.deleteTexture(target.tex);
}
