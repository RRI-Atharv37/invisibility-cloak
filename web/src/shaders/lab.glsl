// sRGB <-> CIE Lab (D65), the same maths as rgbToLab in color/chroma.ts.
const vec3 WHITE_POINT = vec3(0.95047, 1.0, 1.08883);

vec3 toLinear(vec3 c) {
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
}

vec3 fromLinear(vec3 c) {
  c = max(c, 0.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

vec3 labCurve(vec3 t) {
  return mix(7.787 * t + 16.0 / 116.0, pow(max(t, 0.0), vec3(1.0 / 3.0)), step(0.008856, t));
}

vec3 labCurveInverse(vec3 f) {
  vec3 cube = f * f * f;
  return mix((f - 16.0 / 116.0) / 7.787, cube, step(0.008856, cube));
}

vec3 rgbToLab(vec3 rgb) {
  // GLSL matrices are written column by column.
  mat3 toXyz = mat3(
    0.4124564, 0.2126729, 0.0193339,
    0.3575761, 0.7151522, 0.1191920,
    0.1804375, 0.0721750, 0.9503041);
  vec3 f = labCurve(toXyz * toLinear(rgb) / WHITE_POINT);
  return vec3(116.0 * f.y - 16.0, 500.0 * (f.x - f.y), 200.0 * (f.y - f.z));
}

vec3 labToRgb(vec3 lab) {
  float fy = (lab.x + 16.0) / 116.0;
  vec3 f = vec3(fy + lab.y / 500.0, fy, fy - lab.z / 200.0);
  mat3 toRgb = mat3(
    3.2404542, -0.9692660, 0.0556434,
    -1.5371385, 1.8760108, -0.2040259,
    -0.4985314, 0.0415560, 1.0572252);
  return clamp(fromLinear(toRgb * (labCurveInverse(f) * WHITE_POINT)), 0.0, 1.0);
}
