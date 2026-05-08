#version 310 es
precision highp float;

flat in vec4 v_rgba;
layout(location = 0) out vec4 o_accum;

void main() {
    o_accum = v_rgba;
}
