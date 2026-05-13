// ---------------------------------------------------------------------------
// GLES 3.1：R32F image2D 在 (0,0) 累加 0.1（与 dispatch×local 总线程数等价的次数）。
//
// 说明：float image **没有** imageAtomicAdd；此处用单 invocation 循环等价于原 uint 原子验证
//       的「总累加量」，避免多线程非原子写同一 texel。
//
// 依赖：GLES 3.1、链接 GLES。
//
// 验证结果通过 VERIFY_LOG 输出：桌面 → stderr；Android → logcat（Tag: ImageAccumVerify）。
// ---------------------------------------------------------------------------

#include <GLES3/gl31.h>

#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#endif

#ifndef GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
#define GL_SHADER_IMAGE_ACCESS_BARRIER_BIT 0x00000020
#endif

#define VERIFY_LOG_TAG "ImageAccumVerify"

static void VerifyLogV(const char* fmt, va_list ap) {
#if defined(__ANDROID__)
    char buf[512];
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    __android_log_print(ANDROID_LOG_INFO, VERIFY_LOG_TAG, "%s", buf);
#else
    std::vfprintf(stderr, fmt, ap);
    std::fputc('\n', stderr);
#endif
}

static void VerifyLog(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    VerifyLogV(fmt, ap);
    va_end(ap);
}

static void LogGlError(const char* what) {
    const GLenum e = glGetError();
    if (e != GL_NO_ERROR) {
        VerifyLog("%s: GL error 0x%x", what, static_cast<unsigned int>(e));
    }
}

namespace {

constexpr GLuint kAccumTexBinding = 0;
constexpr GLsizei kImgW = 16;
constexpr GLsizei kImgH = 16;

constexpr GLuint kDispatchX = 48;
constexpr GLuint kDispatchY = 22;

constexpr GLuint kLocalX = 8;
constexpr GLuint kLocalY = 8;

constexpr float kInc = 0.1f;

const char* kComputeSrc = R"(#version 310 es

precision highp float;
precision highp int;

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(r32f, binding = 0) uniform highp coherent image2D u_accum;

layout(location = 0) uniform uint u_total_adds;

void main() {
    if (gl_GlobalInvocationID.x != 0u || gl_GlobalInvocationID.y != 0u ||
        gl_GlobalInvocationID.z != 0u) {
        return;
    }

    float s = imageLoad(u_accum, ivec2(0, 0)).r;
    const float kInc = 0.1;
    for (uint i = 0u; i < u_total_adds; ++i) {
        s += kInc;
    }
    imageStore(u_accum, ivec2(0, 0), vec4(s, 0.0, 0.0, 0.0));
}
)";

GLuint CompileShader(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetShaderiv(sh, GL_INFO_LOG_LENGTH, &len);
        const size_t nbuf = len > 0 ? static_cast<size_t>(len) : 4096u;
        std::vector<char> log(nbuf);
        glGetShaderInfoLog(sh, static_cast<GLsizei>(nbuf), nullptr, log.data());
        VerifyLog("CompileShader FAILED (%s): %s", type == GL_COMPUTE_SHADER ? "compute" : "shader",
                  log.data());
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

GLuint LinkProgram(GLuint cs) {
    GLuint prog = glCreateProgram();
    glAttachShader(prog, cs);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLint len = 0;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
        const size_t nbuf = len > 0 ? static_cast<size_t>(len) : 4096u;
        std::vector<char> log(nbuf);
        glGetProgramInfoLog(prog, static_cast<GLsizei>(nbuf), nullptr, log.data());
        VerifyLog("LinkProgram FAILED: %s", log.data());
    }
    glDetachShader(prog, cs);
    glDeleteShader(cs);
    if (!ok) {
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

} // namespace

bool RunImageAccumR32fVerify(GLuint program, GLuint accum_tex_r32f, float* out_sum) {
    if (!program || !accum_tex_r32f || !out_sum) {
        VerifyLog("RunImageAccumR32fVerify: invalid argument (program=%u tex=%u)", program,
                  accum_tex_r32f);
        return false;
    }

    const GLuint total_adds = kDispatchX * kDispatchY * kLocalX * kLocalY;

    while (glGetError() != GL_NO_ERROR) {
    }

    VerifyLog("dispatch %u x %u x 1, local %u x %u => total_adds=%u", kDispatchX, kDispatchY,
              kLocalX, kLocalY, total_adds);

    glUseProgram(program);

    const GLint loc = glGetUniformLocation(program, "u_total_adds");
    if (loc < 0) {
        VerifyLog("glGetUniformLocation(u_total_adds) failed (loc=%d)", static_cast<int>(loc));
        return false;
    }
    glUniform1ui(loc, total_adds);
    LogGlError("after glUniform1ui");

    glBindImageTexture(kAccumTexBinding, accum_tex_r32f, /*level=*/0, GL_FALSE, /*layer=*/0,
                       GL_READ_WRITE, GL_R32F);
    LogGlError("after glBindImageTexture");

    glDispatchCompute(kDispatchX, kDispatchY, 1);
    LogGlError("after glDispatchCompute");

    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, accum_tex_r32f,
                           0);

    GLenum draw_buffers[] = {GL_COLOR_ATTACHMENT0};
    glDrawBuffers(1, draw_buffers);

    const GLenum fbs = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (fbs != GL_FRAMEBUFFER_COMPLETE) {
        VerifyLog("Framebuffer incomplete: status=0x%x", static_cast<unsigned int>(fbs));
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        return false;
    }

    float pixel = 0.0f;
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glReadPixels(0, 0, 1, 1, GL_RED, GL_FLOAT, &pixel);
    LogGlError("after glReadPixels");

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);

    *out_sum = pixel;
    VerifyLog("readback (0,0) R32F = %.8f", static_cast<double>(pixel));
    return true;
}

bool ImageAccumR32fVerifyFullPipeline(float* out_value /*nullable*/) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, kImgW, kImgH);

    // texStorage 的 R32F 初值通常为 0；若驱动不保证，可先 upload 全零 float 缓冲。

    GLuint cs = CompileShader(GL_COMPUTE_SHADER, kComputeSrc);
    if (!cs) {
        VerifyLog("ImageAccumR32fVerifyFullPipeline: compute shader compile failed");
        glDeleteTextures(1, &tex);
        return false;
    }
    GLuint prog = LinkProgram(cs);
    if (!prog) {
        VerifyLog("ImageAccumR32fVerifyFullPipeline: program link failed");
        glDeleteTextures(1, &tex);
        return false;
    }

    float sum = 0.0f;
    const bool ok = RunImageAccumR32fVerify(prog, tex, &sum);

    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);

    const GLuint threads = kDispatchX * kDispatchY * kLocalX * kLocalY;
    const double expected = static_cast<double>(threads) * static_cast<double>(kInc);
    const double diff = std::fabs(static_cast<double>(sum) - expected);
    const bool pass = ok && (diff <= 1.0e-2);

    if (out_value) {
        *out_value = sum;
    }

    VerifyLog("expected=%.8f (%u threads * %.1f), |diff|=%.8e => %s", expected, threads,
              static_cast<double>(kInc), diff, pass ? "PASS" : "FAIL");

    if (!ok) {
        return false;
    }

    return pass;
}
