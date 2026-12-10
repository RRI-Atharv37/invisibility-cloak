#version 300 es
precision highp float;

uniform sampler2D u_mask;
uniform bool u_erode;
out vec4 o_color;

void main() {
  ivec2 at = ivec2(gl_FragCoord.xy);
  ivec2 last = textureSize(u_mask, 0) - 1;
  float result = u_erode ? 1.0 : 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      float v = texelFetch(u_mask, clamp(at + ivec2(x, y), ivec2(0), last), 0).r;
      result = u_erode ? min(result, v) : max(result, v);
    }
  }
  o_color = vec4(result, 0.0, 0.0, 1.0);
}
