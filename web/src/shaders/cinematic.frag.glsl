#version 300 es
precision highp float;

uniform sampler2D u_composite;
uniform sampler2D u_plate;
uniform sampler2D u_alpha;
uniform float u_presence;
uniform vec3 u_gain;
uniform vec3 u_offset;
uniform float u_time; // seconds
in vec2 v_uv;
out vec4 o_color;

const float ASPECT = 16.0 / 9.0;
const float CYCLES_PER_HEIGHT = 3.0;
const float OFFSET = 6.0 / 720.0; // of the frame height

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float valueNoise(vec2 p) {
  vec2 cell = floor(p);
  vec2 f = fract(p);
  vec2 s = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(cell), hash(cell + vec2(1.0, 0.0)), s.x),
    mix(hash(cell + vec2(0.0, 1.0)), hash(cell + vec2(1.0, 1.0)), s.x),
    s.y);
}

// Two octaves, in -1..1.
float turbulence(vec2 p) {
  return (valueNoise(p) * 2.0 + valueNoise(p * 2.03 + 5.7)) / 1.5 - 1.0;
}

float alphaAt(vec2 uv) {
  return texture(u_alpha, uv).r * u_presence;
}

vec3 plateAt(vec2 uv) {
  return clamp(u_gain * texture(u_plate, uv).rgb + u_offset, 0.0, 1.0);
}

void main() {
  vec2 texel = 1.0 / vec2(textureSize(u_alpha, 0));
  float alpha = alphaAt(v_uv);
  vec2 gradient = 0.5 * vec2(
    alphaAt(v_uv + vec2(texel.x, 0.0)) - alphaAt(v_uv - vec2(texel.x, 0.0)),
    alphaAt(v_uv + vec2(0.0, texel.y)) - alphaAt(v_uv - vec2(0.0, texel.y)));
  float edge = clamp(length(gradient) * 8.0, 0.0, 1.0);
  float weight = clamp(edge + 0.35 * alpha, 0.0, 1.0);

  vec2 p = v_uv * vec2(ASPECT, 1.0) * CYCLES_PER_HEIGHT + u_time * vec2(0.6, -0.42);
  vec2 shift = vec2(turbulence(p), turbulence(p + 17.3)) * OFFSET * weight / vec2(ASPECT, 1.0);
  // Red bends furthest, which gives the faint colour fringe of real refraction.
  vec3 refracted = vec3(
    plateAt(v_uv + shift * 1.15).r,
    plateAt(v_uv + shift).g,
    plateAt(v_uv + shift * 0.85).b);

  vec3 base = texture(u_composite, v_uv).rgb;
  vec3 color = mix(base, refracted, clamp(alpha + edge, 0.0, 1.0)) + 0.04 * edge;
  o_color = vec4(color, 1.0);
}
