#version 300 es
precision highp float;

uniform sampler2D u_source;
uniform sampler2D u_frame;
uniform vec2 u_step; // one texel along the axis being filtered
uniform bool u_pack; // build (I, p, Ip, II) from the frame and the mask on the way in
in vec2 v_uv;
out vec4 o_color;

const int RADIUS = 6;
const vec3 LUMA = vec3(0.299, 0.587, 0.114);

vec4 value(vec2 uv) {
  if (!u_pack) return texture(u_source, uv);
  // The filter does not care about a constant offset in I, and centring it keeps more of the
  // half-float precision for the variance, which is a small difference of two larger numbers.
  float guide = dot(texture(u_frame, uv).rgb, LUMA) - 0.5;
  float p = texture(u_source, uv).r;
  return vec4(guide, p, guide * p, guide * guide);
}

void main() {
  vec4 sum = vec4(0.0);
  for (int i = -RADIUS; i <= RADIUS; i++) sum += value(v_uv + float(i) * u_step);
  o_color = sum / float(2 * RADIUS + 1);
}
