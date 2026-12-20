"""Portal radiance must reach zero before the projected one-radius scissor."""
import struct

import moderngl as gl
import numpy as np

from preview_vfx_portal import VERT, shader


def test_portal_bounds():
    ctx = gl.create_standalone_context(require=450)
    src = "#version 450\n" + shader("include/transient_vfx.glsl") + shader("include/vfx_portal.glsl")
    prog = ctx.program(vertex_shader=VERT, fragment_shader=src + """
in vec2 uv;
out vec4 color;
uniform int axis;
void main() {
    vec2 q = (uv*2.-1.)*1.15;
    vec3 eye = axis == 0 ? vec3(q,3.) : vec3(q.x,3.,q.y);
    vec3 ray = axis == 0 ? vec3(0.,0.,-1.) : vec3(0.,-1.,0.);
    color = portalMaterial(eye,ray,10.);
}""")
    vao = ctx.vertex_array(prog, [])
    fb = ctx.simple_framebuffer((256, 256), components=4, dtype="f4")
    fb.use()
    buf = ctx.buffer(reserve=128)
    buf.bind_to_uniform_block(0)
    q = np.abs((np.arange(256)+.5)/128-1.)*1.15
    border = np.maximum(q[:, None], q[None, :]) >= .99
    for steps in (12, 36):
        for axis in (0, 1):
            prog["axis"].value = axis
            for age in (.8, 2., 3.5):
                buf.write(struct.pack("=28f4I", *([0.]*19), age, 0, 0, 0, 1, 8, 0, 0, 4,
                                      15, 17, steps, 0))
                vao.render(vertices=3)
                rgba = np.frombuffer(fb.read(components=4, dtype="f4"), np.float32).reshape(256,256,4)
                assert np.isfinite(rgba).all() and not rgba[:, :, 3].any()
                assert rgba[:, :, :3].max() > 1
                assert not rgba[border].any(), (steps, axis, age, rgba[border].max())
    print("PASS zero portal border, additive alpha, HDR, front/top, both qualities")


if __name__ == "__main__":
    test_portal_bounds()
