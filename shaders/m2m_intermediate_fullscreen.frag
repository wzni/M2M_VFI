#version 310 es
// 与 m2m_intermediate_gles310.comp 同算法：backward gather + flowAtIntermediate + invertForwardFlow。
// 区别：用光栅化「每像素一次 FS」替代 glDispatchCompute；dstPix 来自 gl_FragCoord（GL 左下角为起始像素，与 image2D / 纹理默认存储约定一致）。
// 绑定、sampler、u_t0、M2M_HIGH_QUALITY 与 .comp 保持一致。
//
// Host: glViewport(0,0,W,H)；frag 中 u_outSize = (float(W), float(H))。

precision highp float;

layout(binding = 0) uniform sampler2D u_flow0;
layout(binding = 1) uniform sampler2D u_flow1;
layout(binding = 2) uniform sampler2D u_metric0;
layout(binding = 3) uniform sampler2D u_metric1;
layout(binding = 4) uniform sampler2D u_im0;
layout(binding = 5) uniform sampler2D u_im1;

layout(location = 0) out vec4 o_color;

layout(location = 0) uniform float u_t0;
layout(location = 1) uniform vec2 u_outSize; // 宽、高（像素），须与 viewport 一致

const float kEps = 1.0e-7;
const float kMetricClamp = 20.0;

vec2 flowAtIntermediate(sampler2D rawTenFwdOrBwd, vec2 uv, float tMul) {
    return textureLod(rawTenFwdOrBwd, uv, 0.0).xy * tMul;
}

#ifdef M2M_HIGH_QUALITY
vec2 invertForwardFlow(sampler2D flowTex, vec2 dstPix, vec2 invDims, float fltTimeFactor) {
    vec2 s = dstPix;
    vec2 uv = (s + 0.5) * invDims;
    vec2 f = flowAtIntermediate(flowTex, uv, fltTimeFactor);
    s = dstPix - f;
    uv = (s + 0.5) * invDims;
    f = flowAtIntermediate(flowTex, uv, fltTimeFactor);
    s = dstPix - f;
    uv = (s + 0.5) * invDims;
    f = flowAtIntermediate(flowTex, uv, fltTimeFactor);
    s = dstPix - f;
    uv = (s + 0.5) * invDims;
    f = flowAtIntermediate(flowTex, uv, fltTimeFactor);
    s = dstPix - f;
    return s;
}
#else
vec2 invertForwardFlow(sampler2D flowTex, vec2 dstPix, vec2 invDims, float fltTimeFactor) {
    vec2 s = dstPix;
    vec2 uv = (s + 0.5) * invDims;
    vec2 f = flowAtIntermediate(flowTex, uv, fltTimeFactor);
    s = dstPix - f;
    uv = (s + 0.5) * invDims;
    f = flowAtIntermediate(flowTex, uv, fltTimeFactor);
    s = dstPix - f;
    return s;
}
#endif

void main() {
    vec2 invDims = 1.0 / u_outSize;
    // 与 compute 里 gid 从 0 开始、左下为 (0,0) 的约定对齐（若你 .comp 按「左上为原点」喂数据，需改 y 或改上传布局）
    vec2 dstPix = gl_FragCoord.xy - vec2(0.5);

    float t0 = u_t0;
    float t1 = 1.0 - u_t0;

    vec2 src0 = invertForwardFlow(u_flow0, dstPix, invDims, t0);
    vec2 uv0 = (src0 + 0.5) * invDims;

    vec2 src1 = invertForwardFlow(u_flow1, dstPix, invDims, t1);
    vec2 uv1 = (src1 + 0.5) * invDims;

    vec3 rgb0 = textureLod(u_im0, uv0, 0.0).rgb;
    vec3 rgb1 = textureLod(u_im1, uv1, 0.0).rgb;

    float m0 = textureLod(u_metric0, uv0, 0.0).r;
    float m1 = textureLod(u_metric1, uv1, 0.0).r;
    m0 = clamp(m0, -kMetricClamp, kMetricClamp);
    m1 = clamp(m1, -kMetricClamp, kMetricClamp);

    float w0 = t1 * exp(m0);
    float w1 = t0 * exp(m1);

    float den = w0 + w1;
    vec3 color;
    if (den < kEps) {
        vec2 uvMid = (dstPix + 0.5) * invDims;
        color = t1 * textureLod(u_im0, uvMid, 0.0).rgb + t0 * textureLod(u_im1, uvMid, 0.0).rgb;
    } else {
        color = (rgb0 * w0 + rgb1 * w1) / den;
    }

    o_color = vec4(color, 1.0);
}
