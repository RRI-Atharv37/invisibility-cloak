#version 300 es
precision highp float;

uniform sampler2D u_frame;
uniform sampler2D u_plate;
uniform sampler2D u_alpha;
uniform sampler2D u_person;
uniform sampler2D u_prob; // cloth likelihood before the person guard
uniform bool u_hasPerson;
in vec2 v_uv;
out vec4 o_color;

// Three 64x36 images side by side: frame, plate, and where the frame shows plain background.
void main() {
  float column = floor(v_uv.x * 3.0);
  vec2 centre = vec2(fract(v_uv.x * 3.0), v_uv.y);
  vec2 cell = 1.0 / vec2(64.0, 36.0);
  vec3 sum = vec3(0.0);
  float visible = 1.0;
  for (int y = 0; y < 4; y++) {
    for (int x = 0; x < 4; x++) {
      vec2 uv = centre + ((vec2(x, y) + 0.5) / 4.0 - 0.5) * cell;
      if (column < 0.5) sum += texture(u_frame, uv).rgb;
      else if (column < 1.5) sum += texture(u_plate, uv).rgb;
      // A cloth the guard rejected has no alpha, but is still no sample of the background.
      else if (texture(u_alpha, uv).r >= 0.02 || texture(u_prob, uv).r >= 0.2) visible = 0.0;
      else if (u_hasPerson && texture(u_person, uv).r >= 0.2) visible = 0.0;
    }
  }
  o_color = column < 1.5 ? vec4(sum / 16.0, 1.0) : vec4(visible, 0.0, 0.0, 1.0);
}
