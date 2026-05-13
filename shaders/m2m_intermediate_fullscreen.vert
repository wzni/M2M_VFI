#version 310 es
// 全屏三角，无 VBO。与 m2m_intermediate_fullscreen.frag 配对。
// Draw: glDrawArrays(GL_TRIANGLES, 0, 3);
// Viewport = 输出尺寸 (W,H)，与 uniform u_outSize 一致。

precision highp float;

const vec2 kPos[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));

void main() {
    gl_Position = vec4(kPos[gl_VertexID], 0.0, 1.0);
}
