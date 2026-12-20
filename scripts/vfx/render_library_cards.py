"""Bake Studio card art with the engine's actual desktop GLSL, without loading a scene.

Requires moderngl, numpy and Pillow. The output is product art, not a screenshot.
The fixed camera and exposure are shared across the three frames of each shot.
"""
import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/test"))
from test_vfx_library import source_json, validate

SHADERS = ROOT / "RayTrophiStudio/source/shaders"
OUTPUT = ROOT / "RayTrophiStudio/assets/ui/vfx"
W, H = 192, 108
KINDS = dict(fire=0, smoke=1, explosion=2, steam=3, dust=4, flash=5, portal=15)
# Seconds, poster, half-height, camera aim x/y, floor elevation. Keep the
# composition fixed while the effect grows. Account for delayed layers.
SHOTS = {
    "aurora_portal": ((1.3, 3.7, 6.2), 1, .9, 0, .03, -.76),
    "frost_gate": ((.82, 2.2, 3.65), 1, .99, 0, .03, -.85),
    "steam_vent": ((.42, 1.11, 1.82), 1, .55, .03, .07, -.45),
    "heavy_blast": ((.26, .62, 1.54), 0, 1.09, 0, .09, -.82),
    "stone_kick": ((.17, .37, .81), 2, .4, .02, .01, -.34),
    "rubble_bloom": ((.2, .46, .96), 0, .43, 0, .04, -.35),
    "metal_shock": ((.28, .75, 1.29), 1, .46, .03, -.08, -.52),
    "falling_beam": ((.42, 1.16, 1.82), 1, .63, .06, -.09, -.72),
    "roadside_thump": ((.42, .86, 1.56), 1, .71, 0, .05, -.59),
    "candle_wick": ((.21, .49, .81), 1, .43, 0, -.045, -.41),
    "kiln_pulse": ((.31, .61, 1.02), 1, .57, .05, .01, -.5),
    "ember_ladder": ((.38, .86, 1.14), 2, .62, 0, -.04, -.54),
    "redoubt_flare": ((.34, .77, 1.22), 1, .69, 0, -.02, -.61),
    "sunset_curl": ((.49, .92, 1.45), 1, .75, 0, -.04, -.66),
    "charcoal_breath": ((.4, 1.15, 1.6), 2, .85, .05, .01, -.78),
    "bridge_strike": ((.3, .61, 1.25), 1, .86, 0, .1, -.66),
    "glass_snap": ((.41, .78, 1.26), 1, .56, 0, -.03, -.51),
    "wheel_hit": ((.38, .78, 1.42), 0, .93, 0, .07, -.75),
    "vault_drop": ((.41, .84, 1.62), 2, 1.04, 0, .09, -.8),
    "pipe_burst": ((.61, 1.18, 1.92), 1, .78, .1, .19, -.54),
    "candle_wick_v2": ((.36, 1.24, 2.78), 1, .28, 0, -.04, -.27),
    "kiln_pulse_v2": ((.38, .92, 1.61), 0, .96, .04, .07, -.81),
    "wheel_hit_v2": ((.15, .42, .77), 1, .43, -.41, -.12, -.44),
    "vault_drop_v2": ((.16, .54, 1.15), 1, .94, 0, -.13, -.71),
    "pipe_burst_v2": ((.13, .55, 1.04), 1, .6, .42, .21, -.48),
    "glass_snap_v2": ((.012, .042, .123), 1, .53, 0, .11, -.43),
}


# Keep the original rows stable, including the six legacy action matches.
ADDITIONAL_SHOTS = {
    "solar_rift": ((.48, 1.09, 2.64), 1, 1.43, 0, .02, -1.27),
    "ember_hearth": ((1.02, 2.53, 3.89), 1, .68, .04, .09, -.55),
    "torch_flame": ((.76, 1.85, 3.18), 1, .33, .02, -.01, -.3),
    "fire_bloom": ((.32, .76, 1.23), 1, 1.04, .04, .16, -.81),
    "drifting_smoke": ((1.45, 2.71, 3.87), 1, .98, .16, .07, -.85),
    "dust_wake": ((.61, 1.24, 1.94), 1, .78, .1, -.09, -.62),
    "ground_impact": ((.15, .36, .89), 0, .66, 0, .03, -.55),
    "flash_burst": ((.038, .24, .55), 1, .77, 0, .05, -.61),
    "moonlit_aperture": ((.26, .61, .9), 1, .4, 0, .01, -.36),
    "cinder_threshold": ((.29, .78, 1.16), 2, .5, 0, .01, -.44),
    "tidal_breach": ((.39, .95, 1.38), 0, .58, 0, .02, -.5),
    "prism_crossing": ((.45, 1.08, 1.64), 1, .68, 0, .02, -.6),
    "quiet_singularity": ((.5, 1.27, 1.88), 2, .76, 0, .02, -.68),
    "halo_thread": ((.58, 1.43, 2.08), 0, .86, 0, .03, -.76),
    "signal_brazier": ((.41, .56, .94), 1, .34, .02, -.02, -.31),
    "coal_spiral": ((.48, .74, 1.06), 1, .42, .03, -.02, -.38),
    "lantern_crown": ((.63, .89, 1.39), 1, .51, .04, -.03, -.45),
    "forge_breath": ((.69, 1.04, 1.59), 1, .59, .04, -.03, -.52),
    "kindle_burst": ((.77, 1.15, 1.88), 1, .67, .06, -.03, -.59),
    "ashen_beacon": ((.91, 1.32, 2.08), 1, .8, .06, .06, -.65),
    "steam_veil": ((.56, .77, .93), 1, .31, .03, .02, -.27),
    "valley_mist": ((.75, 1.04, 1.28), 1, .41, .04, .03, -.36),
    "crosswind_plume": ((.93, 1.19, 1.47), 1, .45, .07, .03, -.39),
    "chimney_drift": ((1.11, 1.42, 1.69), 1, .53, .05, .04, -.46),
    "cold_front": ((1.21, 1.62, 2.06), 1, .64, .07, .04, -.55),
    "ochre_lift": ((1.28, 1.73, 2.14), 1, .62, .08, -.09, -.51),
    "fine_dust_sweep": ((1.49, 1.97, 2.38), 1, .67, .1, -.1, -.56),
    "twin_dust_ribbons": ((1.54, 2.22, 2.91), 1, .81, .11, -.12, -.67),
    "thunder_haze": ((1.91, 2.36, 2.92), 1, .88, .09, .06, -.77),
    "meltwater_puff": ((2.08, 2.54, 3.19), 1, .93, .11, .07, -.8),
    "dry_gust": ((2.07, 2.84, 3.65), 1, .98, .16, -.14, -.84),
    "frost_breath": ((2.41, 2.99, 3.65), 1, 1.08, .14, .07, -.91),
    "dust_halo": ((2.41, 3.28, 3.8), 1, 1.09, .14, -.16, -.91),
    "powder_drift": ((2.49, 3.52, 4.42), 1, 1.21, .16, -.17, -1.02),
    "steam_curl": ((2.91, 3.58, 4.39), 1, 1.29, .15, .09, -1.12),
    "pine_resin": ((3.05, 3.73, 4.68), 1, 1.37, .18, .09, -1.18),
    "river_breath": ((3.16, 3.98, 5.13), 1, 1.52, .19, .1, -1.32),
    "canyon_bloom": ((3.19, 4.06, 4.56), 1, 1.4, .2, -.21, -1.18),
    "dust_crown": ((.54, 1.09, 1.52), 1, .52, .04, -.05, -.43),
    "gravel_pop": ((.65, 1.34, 2.04), 1, .95, .08, -.11, -.8),
}


def sample(layer, channel, t, default):
    curve = layer.get("curves", {}).get(channel)
    if not curve:
        return default
    keys = curve["keys"]
    for (start, a), (end, b) in zip(keys, keys[1:]):
        if t < end:
            f = (t - start) / (end - start)
            if curve["mode"] == "step":
                return a
            if curve["mode"] == "smooth":
                f = f * f * (3 - 2 * f)
            return np.asarray(a) * (1 - f) + np.asarray(b) * f
    return keys[-1][1]


def shader(name):
    # Only translate the Vulkan binding and built-in conventions to GL 4.5.
    text = (SHADERS / name).read_text(encoding="utf8")
    text = re.sub(r'#include "([^"]+)"', lambda m: shader(m[1]), text)
    text = re.sub(r'#extension GL_GOOGLE_include_directive.*', '', text)
    text = re.sub(r'set=0,\s*', '', text)
    return (text.replace("layout(push_constant)", "layout(std140,binding=0)")
            .replace("gl_VertexIndex", "gl_VertexID")
            .replace("gl_InstanceIndex", "(gl_InstanceID + firstInstance)"))


class Studio:
    def __init__(self):
        self.ctx = ctx = gl.create_standalone_context(require=450)
        print(ctx.info["GL_RENDERER"])
        self.size = (W * 3, H * 3)
        self.hdr = ctx.texture(self.size, 4, dtype="f2")
        self.target = ctx.framebuffer([self.hdr])
        self.depth = ctx.texture(self.size, 1, dtype="f4")
        self.volume = ctx.texture3d((64, 64, 64), 4)
        self.volume.repeat_x = self.volume.repeat_y = self.volume.repeat_z = False
        self.params = ctx.buffer(reserve=128)
        self.params.bind_to_uniform_block(0)
        self.field = ctx.compute_shader(shader("transient_vfx_field.comp"))
        self.bloom = ctx.compute_shader(shader("vfx_bloom.comp"))
        self.chain = [(*self.size, -1)]
        offset = 0
        for _ in range(4):
            w, h, _ = self.chain[-1]
            w, h = (w + 1) // 2, (h + 1) // 2
            self.chain.append((w, h, offset))
            offset += w * h
        self.scratch = ctx.buffer(reserve=offset * 8)
        self.scratch.bind_to_storage_buffer(1)
        self.surface = ctx.vertex_array(ctx.program(
            vertex_shader=shader("transient_vfx.vert"),
            fragment_shader=shader("transient_vfx_frag.frag")), [])
        vert = shader("transient_vfx_detail.vert").replace(
            "void main()", "uniform int firstInstance;\nvoid main()").replace(
            "float envelope =", "gl_Position.z=2.*gl_Position.z-gl_Position.w;\nfloat envelope =")
        self.detail = ctx.vertex_array(ctx.program(
            vertex_shader=vert, fragment_shader=shader("transient_vfx_detail_frag.frag")), [])
        ctx.enable(gl.BLEND)
        ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA

    def stage(self, height, x, y, floor):
        # Orthographic inverse view projection, zero-to-one depth as in the renderer.
        w, h = self.size
        right = np.array([1., 0., 0.])
        up = np.array([0., .96, -.28])
        ray = np.cross(up, right)
        eye = np.array([x, y, 0.]) - ray * (5 * height)
        self.eye = eye
        self.matrix = np.array([right * height * w / h, up * height, ray * height * 10, eye])
        self.matrix = np.column_stack((self.matrix, [0, 0, 0, 1])).flatten()
        u = (np.arange(w) + .5) * 2 / w - 1
        v = ((np.arange(h) + .5) * 2 / h - 1)[:, None]
        z = (floor - eye[1] - up[1] * height * v) / (ray[1] * height * 10)
        self.depth.write(np.broadcast_to(z.clip(0, 1), (h, w)).astype("f4").tobytes())
        # A matte neutral floor receives the same local light pass as a scene.
        base = .006 + .032 * np.exp(-3 * u**2 - 19 * (z - .48)**2)
        rgba = np.ones((h, w, 4), dtype="f2")
        rgba[:, :, :3] = base[:, :, None] * np.array([.63, .82, 1.15])
        self.backdrop = rgba.tobytes()

    def layer(self, layer, seconds):
        a = layer["action"]
        kind = KINDS[a["kind"]]
        age = seconds - a.get("delay_s", 0)
        duration = a["duration_s"]
        t = age / duration
        if not layer.get("enabled", True) or not 0 <= t < 1:
            return 0.
        smooth = t * t * (3 - 2 * t)
        scale = sample(layer, "scale", t, 1 + smooth * (layer.get("end_scale", 1) - 1))
        wind = a.get("wind", [0, 0, 0])
        seed = a.get("seed", 1)
        if kind == 5:
            wind = np.asarray(a.get("wind", [0, 1, 0]), dtype=float)
            wind /= np.linalg.norm(wind)
        if kind == 15:
            gain = a.get("emission", 1)
            gain += smooth * (layer.get("end_emission", gain) - gain)
            wind = [sample(layer, "emission", t, gain), 0, 0]
            color = sample(layer, "color", t, layer.get("color"))
            if color is not None:
                seed = (seed & 255) | 0x80000000
                for i, c in enumerate(color):
                    seed |= int(127 * c + .5) << (8 + 7 * i)
        args = (*self.matrix, *self.eye, age, *a.get("offset", [0, 0, 0]),
                a["radius"] * scale, *wind, duration, kind, seed)
        flags = 36 | (int(255 * a.get("flame_spread", a.get("soot", 0)) + .5) << 16)
        self.params.write(struct.pack("=28f4I", *args, flags, 0))
        if kind < 5:
            self.volume.bind_to_image(0, read=False)
            self.field.run(16, 16, 16)
            self.ctx.memory_barrier()
        self.volume.use(1)
        self.depth.use(2)
        self.surface.render(vertices=3)
        light = a.get("light_gain", {0: .65, 2: 1., 15: .55}.get(kind, 0))
        particles = a.get("particles", {0: 24, 2: 64, 4: 28}.get(kind, 0))
        for first, count, bits in [(0, int(light > 0), 0), (1, particles, 0),
                                   (1, a.get("embers", 0), 2048)]:
            if count:
                self.params.write(struct.pack("=28f4I", *args, bits, int(light * 1024)))
                self.detail.program["firstInstance"] = first
                self.detail.render(vertices=6 if first else 3, instances=count)
        self.ctx.memory_barrier()
        return sample(layer, "bloom", t, a.get("bloom", .35 if kind == 15 else 0.))

    def frame(self, action, seconds):
        self.target.use()
        self.hdr.write(self.backdrop)
        gain = max(self.layer(layer, seconds) for layer in action["layers"])
        if gain:
            self.hdr.bind_to_image(0)
            for path, factor in ((self.chain, 0.), (self.chain[::-1], gain)):
                for a, b in zip(path, path[1:]):
                    self.params.write(struct.pack("=6if", *a[:2], *b[:2], a[2], b[2], factor))
                    self.bloom.run((b[0] + 7) // 8, (b[1] + 7) // 8)
                    self.ctx.memory_barrier()
        pixels = np.frombuffer(self.hdr.read(), dtype="f2").reshape(H, 3, W, 3, 4)
        rgb = pixels[:, :, :, :, :3].mean(axis=(1, 3), dtype="f4")[::-1]
        if not np.isfinite(rgb).all():
            raise ValueError("non-finite render")
        rgb = np.maximum(rgb * 1.5, 0.)
        return Image.fromarray(np.uint8(255 * (rgb / (1 + rgb)) ** (1 / 2.2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.baseline and args.output.resolve() == OUTPUT.resolve():
        parser.error("--baseline needs a separate --output directory")
    library = {i["id"]: i["preset"]["actions"][0] for i in validate(source_json())}
    shots = {k: v for k, v in SHOTS.items() if not args.baseline or not k.endswith("_v2")}
    # Show the six alternatives, then the fourteen other families and their controls.
    def rank(name):
        if name.endswith("_v2"):
            return 0
        return 2 if name + "_v2" in shots else 1

    shots = dict(sorted(shots.items(), key=lambda pair: rank(pair[0])))
    if not args.baseline:
        shots.update(ADDITIONAL_SHOTS)
        if shots.keys() != library.keys():
            raise ValueError(f"Check library shots: {shots.keys() ^ library.keys()}")
    renderer = Studio()
    atlas = Image.new("RGB", (W * 3, H * len(shots)))
    cards = []
    for row, (name, (times, poster, *stage)) in enumerate(shots.items()):
        renderer.stage(*stage)
        action = library[name]
        for col, seconds in enumerate(times):
            atlas.paste(renderer.frame(action, seconds), (W * col, H * row))
        cards.append(dict(id=name, times=times, poster=poster, action=action))
    args.output.mkdir(parents=True, exist_ok=True)
    atlas.save(args.output / "cards.png")
    sources = [shader(name) for name in ("transient_vfx.vert", "transient_vfx_frag.frag",
               "transient_vfx_detail.vert", "transient_vfx_detail_frag.frag",
               "transient_vfx_field.comp", "vfx_bloom.comp")]
    key = hashlib.sha256(("".join(sources) + Path(__file__).read_text(encoding="utf8")).encode()).hexdigest()
    png = (args.output / "cards.png").read_bytes()
    manifest = dict(version=1, renderer=key, png_bytes=len(png),
                    sha256=hashlib.sha256(png).hexdigest(), cards=cards)
    (args.output / "cards.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n",
                                          encoding="utf8")
    print(len(cards), "cards baked in", args.output)


if __name__ == "__main__":
    main()
