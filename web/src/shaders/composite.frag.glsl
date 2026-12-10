#version 300 es
precision highp float;

//#include lab

uniform sampler2D u_frame;
uniform sampler2D u_plate;
uniform sampler2D u_alpha;
uniform float u_presence;
uniform vec3 u_gain;
uniform vec3 u_offset;
uniform vec2 u_dir; // cloth hue in a*b*; zero switches despill off
in vec2 v_uv;
out vec4 o_color;

const float DESPILL = 0.7;

void main() {
  float alpha = texture(u_alpha, v_uv).r * u_presence;
  vec3 plate = clamp(u_gain * texture(u_plate, v_uv).rgb + u_offset, 0.0, 1.0);
  vec3 color = mix(texture(u_frame, v_uv).rgb, plate, alpha);
  // The cloth's colour bounces onto skin and hair along its edge.
  float band = smoothstep(0.05, 0.3, alpha) * (1.0 - smoothstep(0.7, 0.95, alpha));
  if (band > 0.0 && dot(u_dir, u_dir) > 0.0) {
    vec3 lab = rgbToLab(color);
    lab.yz -= DESPILL * band * max(0.0, dot(lab.yz, u_dir)) * u_dir;
    color = labToRgb(lab);
  }
  o_color = vec4(color, 1.0);
}
