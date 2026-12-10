#version 300 es
precision highp float;

uniform sampler2D u_mask;
uniform sampler2D u_person;
uniform sampler2D u_frame;
uniform sampler2D u_prevFrame;
uniform sampler2D u_prevAlpha;
uniform bool u_guard;
uniform bool u_smooth;
uniform bool u_reset;
in vec2 v_uv;
out vec4 o_color; // r: alpha, g: motion in 0..1

const vec3 LUMA = vec3(0.299, 0.587, 0.114);
const float GUARD_STEP_PX = 4.0; // three steps each way reach 12 px at 640x360

// Soft "near a person": the largest person confidence within about 12 px.
float guard() {
  vec2 stepUv = GUARD_STEP_PX / vec2(640.0, 360.0);
  float near = 0.0;
  for (int y = -3; y <= 3; y++) {
    for (int x = -3; x <= 3; x++) {
      near = max(near, texture(u_person, v_uv + vec2(x, y) * stepUv).r);
    }
  }
  return smoothstep(0.2, 0.5, near);
}

// Change since the previous frame, box-averaged over 5x5 to look past single noisy pixels.
float motion() {
  vec2 texel = 1.0 / vec2(textureSize(u_frame, 0));
  float sum = 0.0;
  for (int y = -2; y <= 2; y++) {
    for (int x = -2; x <= 2; x++) {
      vec2 uv = v_uv + vec2(x, y) * texel;
      sum += abs(dot(texture(u_frame, uv).rgb - texture(u_prevFrame, uv).rgb, LUMA));
    }
  }
  return sum / 25.0;
}

void main() {
  float mask = texture(u_mask, v_uv).r;
  if (u_guard) mask *= guard();
  float moved = u_reset ? 1.0 : motion();
  float weight = 1.0;
  if (u_smooth && !u_reset) weight = 0.35 + 0.65 * clamp(moved * 255.0 / 24.0, 0.0, 1.0);
  float alpha = mix(texture(u_prevAlpha, v_uv).r, mask, weight);
  o_color = vec4(alpha, moved, 0.0, 1.0);
}
