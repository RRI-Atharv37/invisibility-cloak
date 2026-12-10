#version 300 es
precision highp float;

uniform sampler2D u_frame;
uniform sampler2D u_prob;
uniform sampler2D u_mask;
uniform sampler2D u_person;
uniform sampler2D u_plate;
uniform sampler2D u_output;
in vec2 v_uv;
out vec4 o_color;

// 3x2 tiles, top row first: camera, likelihood, mask / person, background, output.
void main() {
  vec2 grid = vec2(v_uv.x, 1.0 - v_uv.y) * vec2(3.0, 2.0);
  vec2 cell = floor(grid);
  vec2 uv = fract(grid);
  uv.x = 1.0 - uv.x;
  int index = int(cell.y) * 3 + int(cell.x);
  vec3 color;
  if (index == 0) color = texture(u_frame, uv).rgb;
  else if (index == 1) color = texture(u_prob, uv).rrr;
  else if (index == 2) color = texture(u_mask, uv).rrr;
  else if (index == 3) color = texture(u_person, uv).rrr;
  else if (index == 4) color = texture(u_plate, uv).rgb;
  else color = texture(u_output, uv).rgb;
  o_color = vec4(color, 1.0);
}
