#version 300 es
precision highp float;

uniform sampler2D u_coefficients; // mean of (a, b)
uniform sampler2D u_frame;
uniform sampler2D u_motion; // its g channel carries through to the plate update
in vec2 v_uv;
out vec4 o_color;

const vec3 LUMA = vec3(0.299, 0.587, 0.114);

void main() {
  vec2 ab = texture(u_coefficients, v_uv).rg;
  float guide = dot(texture(u_frame, v_uv).rgb, LUMA) - 0.5;
  o_color = vec4(clamp(ab.x * guide + ab.y, 0.0, 1.0), texture(u_motion, v_uv).g, 0.0, 1.0);
}
