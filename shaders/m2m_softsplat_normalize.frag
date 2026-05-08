#version 310 es
// Fullscreen: rgb = sum(rgbPacked) / sum(weight); hole fill like Python mask path.
precision highp float;

layout(binding = 0) uniform sampler2D u_accum;
layout(binding = 1) uniform sampler2D u_im0;
layout(binding = 2) uniform sampler2D u_im1;

layout(location = 0) uniform float u_t0;
layout(location = 1) uniform float u_t1;
layout(location = 2) uniform vec2 u_outSize; // width, height — UV from gl_FragCoord

layout(location = 0) out vec4 o_color;

const float kEps = 1.0e-5;

void main() {
    vec2 uv = gl_FragCoord.xy / u_outSize;
    vec4 a = texture(u_accum, uv);
    vec3 rgb;
    if (a.a < kEps) {
        rgb = u_t1 * texture(u_im0, uv).rgb + u_t0 * texture(u_im1, uv).rgb;
    } else {
        rgb = a.rgb / a.a;
    }
    o_color = vec4(rgb, 1.0);
}
