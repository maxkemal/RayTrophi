"""Render a silent, slow-motion A/B review from the actual packed body_viewer data.

Requires numpy, moderngl, Pillow and imageio-ffmpeg. No Studio or browser required.
"""
import argparse
import base64
import json
from pathlib import Path

import imageio_ffmpeg
import moderngl as gl
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def decode(value, dtype="f4", width=3):
    return np.frombuffer(base64.b64decode(value), dtype).reshape(-1, width)


def read_viewer(path):
    raw = path.read_text(encoding="utf8").split("const D=", 1)[1]
    data, _ = json.JSONDecoder().raw_decode(raw)
    return data


class Horse:
    def __init__(self, data):
        self.points = decode(data["p"])
        self.joints = decode(data["j"], "u1", 4)
        self.weights = decode(data["w"], "f4", 4)
        self.tris = decode(data["t"], "u2")
        self.material = decode(data["c"], width=1)
        self.targets = [(np.array(t["ids"]), decode(t["dp"])) for t in data["targets"]]
        self.patch = np.asarray(data.get("patch", []), dtype=int)
        self.clips = data["clips"]
        for clip in self.clips.values():
            clip["skin"] = decode(clip["m"]).reshape(clip["count"], data["bones"], 3, 4)
            if self.patch.size:
                fit = clip["fit"]
                shape = (clip["count"], len(self.patch), 3)
                fit["offset"] = (decode(fit["delta"], "<i2").reshape(shape) / 50000
                                 + decode(fit["muscle"], "i1").reshape(shape) / 5000)

    def pose(self, name, frame):
        clip = self.clips[name]
        transform = np.einsum("ij,ijkl->ikl", self.weights, clip["skin"][frame][self.joints])
        source = self.points.copy()
        for weight, (ids, delta) in zip(clip["activity"][frame], self.targets):
            source[ids] += weight * delta

        def skin(p):
            return np.einsum("ijk,ik->ij", transform[:, :, :3], p) + transform[:, :, 3]

        base, active = skin(self.points), skin(source)
        if self.patch.size:
            base[self.patch] += clip["fit"]["offset"][frame]
            base, active = active, base
        distance = np.linalg.norm(active - base, axis=1) * 1000
        return base, active, distance


class Renderer:
    def __init__(self, horse):
        self.horse = horse
        ctx = self.ctx = gl.create_standalone_context()
        self.fbo = ctx.simple_framebuffer((1480, 800), components=3)
        self.fbo.use()
        ctx.enable(gl.DEPTH_TEST)
        self.program = ctx.program(vertex_shader="""#version 330
            in vec3 pos, normal;
            in float mm, material;
            uniform vec3 camera;
            out vec3 n;
            out float delta, part;
            void main(){
                vec2 p = (vec2(-pos.z, pos.y) - camera.xy) / camera.z;
                gl_Position = vec4(p.x * 800./1480., p.y, -pos.x, 1.);
                n = normal;
                delta = mm;
                part = material;
            }""", fragment_shader="""#version 330
            in vec3 n;
            in float delta, part;
            uniform bool heat;
            out vec4 color;
            void main(){
                vec3 N = normalize(n);
                if(N.x < 0.) N = -N;
                float k = max(0.,dot(N,normalize(vec3(.6,1.,-.48))));
                float rim = pow(1.-clamp(N.x,0.,1.), 3.);
                vec3 albedo = part > .5 ? vec3(.13,.12,.11) : vec3(.82,.76,.66);
                vec3 v = albedo * (.46+.48*k+.1*N.y) + vec3(.1,.16,.22)*rim;
                if(heat){
                    vec3 hot = mix(vec3(.98,.65,.13),vec3(.99,.19,.07),smoothstep(1.,9.,delta));
                    v = mix(v,hot*(.8+.2*k),smoothstep(.05,1.5,delta));
                }
                color = vec4(v,1.);
            }""")
        self.buffer = ctx.buffer(reserve=len(horse.points) * 32)
        self.vao = ctx.vertex_array(self.program, [(self.buffer, "3f 3f f f", "pos", "normal",
                                                   "mm", "material")],
                                     ctx.buffer(horse.tris.tobytes()), index_element_size=2)

    def upload(self, points, distance):
        t = self.horse.tris
        a, b, c = points[t[:, 0]], points[t[:, 1]], points[t[:, 2]]
        normals = np.zeros_like(points)
        face = np.cross(b-a, c-a)
        for col in t.T:
            np.add.at(normals, col, face)
        normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
        self.buffer.write(np.column_stack((points, normals, distance, self.horse.material))
                          .astype("f4").tobytes())

    def render(self, camera, heat=False):
        self.fbo.clear(.093, .125, .16)
        self.program["camera"].value = tuple(camera)
        self.program["heat"].value = heat
        self.vao.render()
        img = Image.frombytes("RGB", self.fbo.size, self.fbo.read(alignment=1))
        return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((740, 400), Image.Resampling.BOX)


NAMES = {"walk": "Yürüyüş", "trot": "Tırıs", "gallop": "Dörtnal",
         "sprint": "Tam hız", "kick": "Tekme"}


def make_frame(renderer, name, frame, fonts):
    horse = renderer.horse
    base, active, distance = horse.pose(name, frame)
    image = Image.new("RGB", (1536, 1000), "#0e151d")
    draw = ImageDraw.Draw(image)
    main, small, bold = fonts
    white, muted, accent = "#edf1f4", "#abbecb", "#80d9c8"
    draw.text((24, 12), "At   /   " + NAMES[name], font=main, fill=white)
    draw.text((1512, 25), f"12 poz/sn     •     Kare {frame+1:02d} / {horse.clips[name]['count']}"
              f"     •     En büyük fark  {distance.max():.2f} mm", font=small,
              fill=accent, anchor="ra")
    camera = (0., 1.06, 1.29)
    if horse.patch.size:
        region = np.unique(np.concatenate([horse.targets[i][0] for i in (4, 6, 8)]))
        centre = base[region].mean(axis=0)
        close = (-centre[2], centre[1], .5)
        volumes = horse.clips[name]["fit"]["volume"][frame]
        for i, (points, title) in enumerate([(base, "A    Önce"), (active, "B    Sonra")]):
            x = 20 + i * 756
            renderer.upload(points, distance)
            image.paste(renderer.render(camera), (x, 92))
            image.paste(renderer.render(close), (x, 540))
            draw.text((x+5, 59), title, font=bold, fill=white)
            draw.text((x+5, 502), "Kalça ve arka bacak", font=bold, fill=white)
            draw.text((x+735, 505), f"Gövde hacmi  %{volumes[i]:.2f}",
                      font=small, fill=accent, anchor="ra")
        draw.text((24, 954), "İki görünümde de kaslar açık. Hacim dinlenme pozuna göre ölçülür.",
                  font=small, fill=muted)
        return image
    renderer.upload(base, distance)
    image.paste(renderer.render(camera), (20, 92))
    renderer.upload(active, distance)
    image.paste(renderer.render(camera), (776, 92))
    for x, title in [(20, "A    Kas etkisi kapalı"), (776, "B    Kas etkisi açık")]:
        draw.text((x+5, 59), title, font=bold, fill=white)
    for x, ids, title in [(20, [0, 2], "Omuz ve göğüs"), (776, [4, 6, 8], "Kalça ve arka bacak")]:
        region = np.unique(np.concatenate([horse.targets[i][0] for i in ids]))
        centre = active[region].mean(axis=0)
        image.paste(renderer.render((-centre[2], centre[1], .53), True), (x, 540))
        draw.text((x+5, 502), title, font=bold, fill=white)
        draw.text((x+735, 505), f"Sol taraf     {distance[region].max():.2f} mm",
                  font=small, fill=accent, anchor="ra")
    draw.text((24, 954), "Renkler aynı pozdaki yüzey farkını gösterir. Geometri gerçek ölçekte.",
              font=small, fill=muted)
    for x, label, color in [(1200, "1,5 mm", "#f9a522"), (1370, "9+ mm", "#fc3012")]:
        draw.ellipse((x, 961, x+16, 977), fill=color)
        draw.text((x+26, 954), label, font=small, fill=white)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("viewer", type=Path)
    parser.add_argument("--still", action="store_true")
    args = parser.parse_args()
    data = read_viewer(args.viewer)
    horse = Horse(data)
    renderer = Renderer(horse)
    fonts = [ImageFont.truetype(face, size) for face, size in
             [("segoeuib.ttf", 30), ("segoeui.ttf", 20), ("segoeuib.ttf", 21)]]
    path = args.viewer.parent
    make_frame(renderer, "gallop", 22, fonts).save(path / "at-karsilastirma.png")
    if args.still:
        return
    writer = imageio_ffmpeg.write_frames(str(path / "at-kas-hareketi.mp4"), (1536, 1000),
                                        fps=24, codec="libx264", quality=8, macro_block_size=1,
                                        output_params=["-movflags", "+faststart"])
    writer.send(None)
    try:
        for name in NAMES:
            for i in range(horse.clips[name]["count"]):
                frame = make_frame(renderer, name, i, fonts).tobytes()
                writer.send(frame)
                writer.send(frame)
            print(name, flush=True)
    finally:
        writer.close()
    # Keep the review playable even when JavaScript or WebGL is unavailable.
    template = Path(__file__).resolve().parents[1] / "character/body_viewer.html"
    page = template.read_text(encoding="utf8")
    payload = base64.b64encode((path / "at-kas-hareketi.mp4").read_bytes()).decode()
    player = ('<video controls muted autoplay loop playsinline '
              f'src="data:video/mp4;base64,{payload}"></video>')
    page = page.replace('id="review" hidden><!--REVIEW-->', 'id="review">' + player)
    page = page.replace("/*DATA*/null", json.dumps(read_viewer(args.viewer), allow_nan=False))
    (path / "at-inceleme.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
