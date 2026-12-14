#version 450
// Scissor to the projected bounds of the local volume. No vertex buffer.
layout(location = 0) out vec2 screenUV;
void main() {
    screenUV = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    gl_Position = vec4(screenUV * 2.0 - 1.0, 0.0, 1.0);
}
