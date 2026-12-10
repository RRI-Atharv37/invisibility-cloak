export interface Program {
  use(): void;
  set1f(name: string, x: number): void;
  set2f(name: string, x: number, y: number): void;
  set3f(name: string, x: number, y: number, z: number): void;
  set1i(name: string, x: number): void;
  set2fv(name: string, values: Float32Array): void;
  set3fv(name: string, values: Float32Array): void;
  setTexture(name: string, unit: number, texture: WebGLTexture): void;
  dispose(): void;
}

export function createProgram(
  gl: WebGL2RenderingContext,
  vert: string,
  frag: string,
  name: string,
): Program {
  const program = gl.createProgram();
  const shaders = [
    compile(gl, gl.VERTEX_SHADER, vert, name),
    compile(gl, gl.FRAGMENT_SHADER, frag, name),
  ];
  for (const shader of shaders) gl.attachShader(program, shader);
  gl.linkProgram(program);
  for (const shader of shaders) gl.deleteShader(shader);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(`Shader "${name}" did not link: ${gl.getProgramInfoLog(program) ?? ""}`);
  }

  const locations = new Map<string, WebGLUniformLocation | null>();
  const at = (uniform: string): WebGLUniformLocation | null => {
    let location = locations.get(uniform);
    if (location === undefined) {
      location = gl.getUniformLocation(program, uniform);
      locations.set(uniform, location);
    }
    return location;
  };

  return {
    use: () => {
      gl.useProgram(program);
    },
    set1f: (n, x) => {
      gl.uniform1f(at(n), x);
    },
    set2f: (n, x, y) => {
      gl.uniform2f(at(n), x, y);
    },
    set3f: (n, x, y, z) => {
      gl.uniform3f(at(n), x, y, z);
    },
    set1i: (n, x) => {
      gl.uniform1i(at(n), x);
    },
    set2fv: (n, values) => {
      gl.uniform2fv(at(n), values);
    },
    set3fv: (n, values) => {
      gl.uniform3fv(at(n), values);
    },
    setTexture: (n, unit, texture) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      // A sampler object left bound by another user of the context would override our filtering.
      gl.bindSampler(unit, null);
      gl.uniform1i(at(n), unit);
    },
    dispose: () => {
      gl.deleteProgram(program);
    },
  };
}

function compile(gl: WebGL2RenderingContext, type: number, source: string, name: string) {
  const shader = gl.createShader(type);
  if (!shader) throw new Error(`Could not create a shader for "${name}"`);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(`Shader "${name}" did not compile: ${gl.getShaderInfoLog(shader) ?? ""}`);
  }
  return shader;
}

/** Draws one triangle that covers the viewport; the vertex shader builds it from gl_VertexID. */
export function drawFullscreen(gl: WebGL2RenderingContext): void {
  // MediaPipe shares this context and leaves its own state behind.
  gl.bindVertexArray(null);
  gl.disable(gl.BLEND);
  gl.disable(gl.SCISSOR_TEST);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.STENCIL_TEST);
  gl.disable(gl.CULL_FACE);
  gl.colorMask(true, true, true, true);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}
