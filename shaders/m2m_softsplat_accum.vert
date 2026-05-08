#version 310 es
// Softsplat accumulation pass (forward warp, bilinear footprint) — matches CUDA
// softsplat forward scatter: each SOURCE pixel splats RGB*weight and weight into 4
// neighbourirng DEST pixels using bilinear weights.
//
// Draw: glDrawArraysInstanced(GL_POINTS, 0, 1, width * height * 4);
// Blending: glBlendFunc(GL_ONE, GL_ONE) on RGBA16F/32F FBO; disable depth test.
// Repeat draw for each (branch, direction): im0/flow0/td=t1/metric0, then im1/...
//
// Uniforms: u_texSize (pixels), samplers for flow (RG), image (RGB), metric (R), u_td scalar.

precision highp float;

layout(location = 0) uniform vec2 u_texSize; // width, height
layout(location = 1) uniform float u_td;     // t1 or t0 multiplying exp(metric)

layout(binding = 0) uniform sampler2D u_flow;
layout(binding = 1) uniform sampler2D u_im;
layout(binding = 2) uniform sampler2D u_metric;

flat out vec4 v_rgba; // premultiplied rgb and alpha (weight) AFTER corner bilinear w

const float kMetricClamp = 20.0;

void main() {
    float W = u_texSize.x;
    float H = u_texSize.y;
    uint id = uint(gl_InstanceID);
    uint corner = id % 4u;
    uint pix = id / 4u;
    uint ix = pix % uint(W);
    uint iy = pix / uint(W);

    vec2 tbc = vec2(float(ix) + 0.5, float(iy) + 0.5) / u_texSize;
    vec2 f = texture(u_flow, tbc).xy;
    float fltX = float(ix) + f.x;
    float fltY = float(iy) + f.y;

    vec2 fl = floor(vec2(fltX, fltY));
    vec2 fr = vec2(fltX, fltY) - fl;
    float wNW = (1.0 - fr.x) * (1.0 - fr.y);
    float wNE = fr.x * (1.0 - fr.y);
    float wSW = (1.0 - fr.x) * fr.y;
    float wSE = fr.x * fr.y;

    ivec2 cp;
    float w;
    if (corner == 0u) {
        cp = ivec2(fl);
        w = wNW;
    } else if (corner == 1u) {
        cp = ivec2(fl) + ivec2(1, 0);
        w = wNE;
    } else if (corner == 2u) {
        cp = ivec2(fl) + ivec2(0, 1);
        w = wSW;
    } else {
        cp = ivec2(fl) + ivec2(1, 1);
        w = wSE;
    }

    if (w <= 0.0 || cp.x < 0 || cp.y < 0 || cp.x >= int(W) || cp.y >= int(H)) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        gl_PointSize = 1.0;
        v_rgba = vec4(0.0);
        return;
    }

    float m = texture(u_metric, tbc).r;
    m = clamp(m, -kMetricClamp, kMetricClamp);
    float wd = u_td * exp(m);
    vec3 rgb = texture(u_im, tbc).rgb;

    float cornerW = w;
    vec2 ndc;
    ndc.x = ((float(cp.x) + 0.5) / W) * 2.0 - 1.0;
    ndc.y = ((float(cp.y) + 0.5) / H) * 2.0 - 1.0;

    gl_Position = vec4(ndc, 0.0, 1.0);
    gl_PointSize = 1.0;
    v_rgba = vec4(rgb * wd * cornerW, wd * cornerW);
}
