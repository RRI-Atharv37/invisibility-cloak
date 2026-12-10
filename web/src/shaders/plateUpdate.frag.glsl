#version 300 es
precision highp float;

uniform sampler2D u_plate;
uniform sampler2D u_frame;
uniform sampler2D u_alpha; // r: alpha, g: motion
uniform sampler2D u_person;
uniform sampler2D u_prob; // cloth likelihood before the person guard
uniform vec3 u_gain;
uniform vec3 u_offset;
in vec2 v_uv;
out vec4 o_color;

const float RATE = 0.05;
const float STILL = 10.0 / 255.0;

// Absorbs background changes where the frame shows neither cloth nor person nor movement.
// The likelihood is checked too: a cloth the guard has rejected must not become background.
void main() {
  vec3 plate = texture(u_plate, v_uv).rgb;
  vec2 state = texture(u_alpha, v_uv).rg;
  bool eligible = state.r < 0.02 && state.g < STILL && texture(u_person, v_uv).r < 0.2 &&
    texture(u_prob, v_uv).r < 0.2;
  // Back into the plate's own lighting before blending.
  vec3 seen = clamp((texture(u_frame, v_uv).rgb - u_offset) / u_gain, 0.0, 1.0);
  o_color = vec4(eligible ? mix(plate, seen, RATE) : plate, 1.0);
}
