#version 300 es
precision highp float;

uniform sampler2D u_prob;
uniform sampler2D u_state;
uniform bool u_first;
out vec4 o_color;

const float STRONG = 0.5;
const float WEAK = 0.2;

void main() {
  ivec2 at = ivec2(gl_FragCoord.xy);
  float p = texelFetch(u_prob, at, 0).r;
  bool on = p >= STRONG;
  if (!u_first && !on && p >= WEAK) {
    ivec2 last = textureSize(u_state, 0) - 1;
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        on = on || texelFetch(u_state, clamp(at + ivec2(x, y), ivec2(0), last), 0).r >= 0.5;
      }
    }
  }
  o_color = vec4(on ? 1.0 : 0.0, 0.0, 0.0, 1.0);
}
