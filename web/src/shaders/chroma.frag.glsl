#version 300 es
precision highp float;

//#include lab

uniform sampler2D u_frame;
uniform int u_count;
uniform vec2 u_mean[3];
uniform vec3 u_inv[3];
uniform float u_kScale;
in vec2 v_uv;
out vec4 o_color;

void main() {
  vec3 lab = rgbToLab(texture(u_frame, v_uv).rgb);
  float nearest = 1e9;
  for (int i = 0; i < u_count; i++) {
    vec2 d = lab.yz - u_mean[i];
    float d2 = d.x * (u_inv[i].x * d.x + 2.0 * u_inv[i].y * d.y) + u_inv[i].z * d.y * d.y;
    nearest = min(nearest, d2);
  }
  float p = exp(-nearest / (2.0 * u_kScale * u_kScale));
  // Dark neutral pixels carry no colour evidence either way.
  if (length(lab.yz) < 6.0 && lab.x < 20.0) p = 0.0;
  o_color = vec4(p, 0.0, 0.0, 1.0);
}
