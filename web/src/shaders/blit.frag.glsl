#version 300 es
precision highp float;

uniform sampler2D u_source;
in vec2 v_uv;
out vec4 o_color;

// The only place the picture is mirrored (selfie view). The vertical flip puts row 0 of our
// textures, which is the top of the image, at the top of the canvas.
void main() {
  o_color = vec4(texture(u_source, vec2(1.0 - v_uv.x, 1.0 - v_uv.y)).rgb, 1.0);
}
