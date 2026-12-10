#version 300 es
precision highp float;

uniform sampler2D u_means; // mean of (I, p, Ip, II)
in vec2 v_uv;
out vec4 o_color;

const float EPS = 1e-3;

// He et al., "Guided Image Filtering": the local linear model p = a I + b.
void main() {
  vec4 m = texture(u_means, v_uv);
  float variance = max(m.w - m.x * m.x, 0.0);
  float a = (m.z - m.x * m.y) / (variance + EPS);
  o_color = vec4(a, m.y - a * m.x, 0.0, 1.0);
}
