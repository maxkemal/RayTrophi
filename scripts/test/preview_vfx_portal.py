"""Offscreen GPU material preview. Uses engine GLSL with OpenGL uniform blocks."""
import argparse
from pathlib import Path
import struct

import moderngl as gl
import numpy as np

SHADERS = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders"


def shader(name):
    return (SHADERS / name).read_text(encoding="utf-8").replace(
        "layout(push_constant)", "layout(std140,binding=0)")


VERT = """#version 450
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}"""
SCENE = """
in vec2 uv;
out vec4 color;
uniform float aspect;
void main(){
    vec3 eye=vec3(.28*sin(fx.eyeAge.w*.8),.31,2.86);
    vec3 z=normalize(-eye);
    vec3 x=normalize(cross(z,vec3(0,1,0)));
    vec3 y=cross(x,z);
    vec2 q=(2.*uv-1.)*vec2(aspect,1.);
    vec3 ray=normalize(z+.36*(q.x*x+q.y*y));
    float t=ray.y<0.?(-.712-eye.y)/ray.y:10000.;
    vec3 p=eye+ray*t;
    float ground=exp(-.45*length(p.xz));
    float wave=plasmaNoise(p.xz*vec2(14,160));
    vec3 bg=vec3(.002,.005,.014)+vec3(.036,.066,.145)*ground*(.5+wave);
    bg+=vec3(.024,.045,.22)*ground*exp(-6.*abs(p.x))*wave;
    color=vec4(bg+portalMaterial(eye,ray,t).rgb,.625);
}"""
DISPLAY = """#version 450
in vec2 uv;
uniform sampler2D hdr;
out vec4 color;
void main(){
    vec3 v=texture(hdr,uv).rgb;
    color=vec4(pow(v/(1.+v),vec3(1./2.2)),1.);
}"""


def render(width, height, low=False):
    ctx = gl.create_standalone_context(require=450)
    print(ctx.info["GL_RENDERER"], flush=True)
    scene = ctx.program(vertex_shader=VERT, fragment_shader="#version 450\n" +
                        shader("include/transient_vfx.glsl") +
                        shader("include/vfx_portal.glsl") + SCENE)
    scene["aspect"] = width / height
    surface = ctx.vertex_array(scene, [])
    display = ctx.vertex_array(ctx.program(vertex_shader=VERT, fragment_shader=DISPLAY), [])
    bloom = ctx.compute_shader(shader("vfx_bloom.comp"))
    hdr = ctx.texture((width, height), 4, dtype="f2")
    target = ctx.framebuffer([hdr])
    screen = ctx.simple_framebuffer((width, height))
    params = ctx.buffer(reserve=128)
    params.bind_to_uniform_block(0)
    chain = [(width, height, -1)]
    offset = 0
    for _ in range(2 if low else 4):
        w, h, _ = chain[-1]
        w, h = (w + 1) // 2, (h + 1) // 2
        chain.append((w, h, offset))
        offset += w * h
    scratch = ctx.buffer(reserve=offset * 8)
    scratch.bind_to_storage_buffer(1)
    hdr.bind_to_image(0)

    def frame(age, gain=.35, check=False):
        target.use()
        params.write(struct.pack("=28f4I", *([0.] * 19), age, 0, 0, 0, 1, 1, 0, 0, 4,
                                 15, 17, 12 if low else 36, 0))
        surface.render(vertices=3)
        ctx.memory_barrier()
        if gain:
            for path, factor in ((chain, 0.), (chain[::-1], gain)):
                for a, b in zip(path, path[1:]):
                    params.write(struct.pack("=6if", *a[:2], *b[:2], a[2], b[2], factor))
                    bloom.run((b[0] + 7) // 8, (b[1] + 7) // 8)
                    ctx.memory_barrier()
        if check:
            pixels = np.frombuffer(hdr.read(), dtype=np.float16).reshape(-1, 4)
            assert np.isfinite(pixels).all() and (pixels[:, 3] == .625).all()
            assert pixels[:, :3].max() > 1
        screen.use()
        hdr.use(0)
        display.render(vertices=3)
        return np.frombuffer(screen.read(components=3, alignment=1), dtype=np.uint8).reshape(
            height, width, 3)[::-1].copy()
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path)
    parser.add_argument("--low", action="store_true")
    args = parser.parse_args()
    size = (1280, 720) if args.video else (641, 359)
    frame = render(*size, args.low)
    off = frame(2., 0., True)
    on = frame(2., .35, True)
    assert on.mean() > off.mean() and np.array_equal(off, frame(2., 0.))
    print("HDR, alpha, off/on/off PASS", off.mean(), on.mean())
    if args.video:
        import imageio_ffmpeg
        encoder = imageio_ffmpeg.write_frames(str(args.video), size, fps=30, quality=9)
        encoder.send(None)
        try:
            for i in range(120):
                encoder.send(frame(i / 30))
        finally:
            encoder.close()


if __name__ == "__main__":
    main()
