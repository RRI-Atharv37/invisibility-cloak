#version 300 es
precision highp float;

uniform sampler2D u_source;
uniform vec2 u_offset;
uniform vec2 u_scale;
in vec2 v_uv;
out vec4 o_color;

// At exactly half size one bilinear tap is the average of a 2x2 block.
void main() {
  o_color = texture(u_source, u_offset + v_uv * u_scale);
}
