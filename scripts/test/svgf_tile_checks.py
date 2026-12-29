"""Offline GPU regression for the realtime SVGF tile pipeline.

The production shader uses Vulkan push constants.  This test deliberately
rewrites that declaration in memory to a std140 UBO so the same source can be
run by moderngl's standalone OpenGL 4.6 context; no shader or generated asset
is modified.  It checks raw display output and temporal feedback bit-for-bit
against an optional reference shader and measures the 1080p dispatches with a
GPU timer query.
"""

from __future__ import annotations

import argparse
import re
import struct
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
SHADER = ROOT / "RayTrophiStudio/source/shaders/realtime_svgf.comp"


def source_for_gl(text: str, raw32: bool) -> str:
    text = text.replace(
        "layout(push_constant) uniform Push {",
        "layout(std140, binding = 0) uniform Push {",
        1,
    )
    # OpenGL often exposes fewer image units than the Vulkan descriptor set.
    # Adapt readonly images to samplers in memory; the Vulkan source is not
    # changed and writable images use compact bindings.
    text = re.sub(r"layout\(binding = (\d+), [^)]+\) uniform readonly image2D (\w+);",
                  r"layout(binding = \1) uniform sampler2D \2;", text)
    text = re.sub(r"layout\(binding = (\d+), [^)]+\) uniform readonly uimage2D (\w+);",
                  r"layout(binding = \1) uniform usampler2D \2;", text)
    # Four writable images fit in the eight-unit OpenGL minimum.
    text = (text.replace("layout(binding = 6, rgba32f)", "layout(binding = 1, rgba32f)")
                .replace("layout(binding = 8, rgba32f)", "layout(binding = 2, rgba32f)")
                .replace("layout(binding = 10, rgba32f)", "layout(binding = 3, rgba32f)"))
    # Overloads preserve the production imageLoad call sites, including
    # bounded() expressions whose parentheses make textual argument rewrites
    # error-prone.
    for sampler in re.findall(r"uniform u?sampler2D (\w+);", text):
        text = text.replace(f"imageLoad({sampler},", f"fetchPixel({sampler},")
    overloads = ("vec4 fetchPixel(sampler2D t, ivec2 p) { return texelFetch(t, p, 0); }\n"
                 "uvec4 fetchPixel(usampler2D t, ivec2 p) { return texelFetch(t, p, 0); }\n")
    # GLSL requires #version to be the first token.
    version, body = text.split("\n", 1)
    return version + "\n" + ("#define RAW32\n" if raw32 else "") + overloads + body


def synthetic(width: int, height: int, moving: bool, raw32: bool):
    rng = np.random.default_rng(0x51F7 + int(moving) * 17 + int(raw32) * 31)
    yy, xx = np.mgrid[:height, :width]
    material = ((xx // 7) + (yy // 5)) % 4
    # A hard diagonal silhouette makes edge rejection observable at odd edges.
    material[(xx * 3 + yy * 5) % 29 < 3] = 7
    albedo = np.stack(
        [0.16 + 0.11 * material, 0.22 + 0.07 * (material % 3),
         0.30 + 0.03 * (material % 5), np.ones_like(material)], axis=-1
    ).astype("f4")
    position = np.stack(
        [(xx - width * .5) * .02, (yy - height * .5) * .02,
         np.sin(xx * .08) * .01, material.astype("f4")], axis=-1
    ).astype("f4")
    normal = np.zeros((height, width, 4), dtype="f4")
    normal[..., :3] = (0.5, 0.5, 1.0)
    normal[..., :2] += rng.uniform(-.015, .015, normal[..., :2].shape)
    normal[..., 3] = 1.0
    motion = np.zeros((height, width, 4), dtype="f2")
    if moving:
        motion[..., 0] = 0.015
        motion[..., 2] = ((xx + yy) % 23 == 0).astype("f2")
    raw = np.empty((height, width, 4), dtype="f4")
    raw[..., :3] = np.maximum(albedo[..., :3] * (0.3 + rng.random((height, width, 1))), 0)
    raw[..., 3] = 1.0
    if not moving:
        raw[..., 3] = 16.0 + ((xx * 13 + yy) % 8)
    previous = raw.copy()
    previous[..., :3] /= albedo[..., :3]
    previous[..., :3] *= 0.97 if moving else 1.0
    moments = np.zeros_like(raw)
    moments[..., 0] = np.mean(previous[..., :3], axis=-1)
    moments[..., 1] = moments[..., 0] ** 2 + 0.02 + 0.01 * rng.random((height, width))
    moments[..., 2] = np.where(xx % 13 < 4, 2.0, 12.0)
    previous[..., 3] = moments[..., 2]
    moments[..., 3] = 0.1 if moving else 0.0
    records = np.zeros((height, width, 4), dtype="u4")
    records[..., :3] = np.frombuffer(position[..., :3].astype("f4").tobytes(), dtype="u4").reshape(height, width, 3)
    records[..., 3] = material.astype("u4")
    variance = moments[..., 1:2].astype("f4")
    return raw, albedo, normal, position, motion, previous, moments, records, variance


class Run:
    def __init__(self, gl, source: str, width: int, height: int, moving: bool, raw32: bool):
        self.gl = gl
        self.w, self.h = width, height
        # Consecutive history and RT records, plus feedback or static mode.
        self.flags = 1 | 2 | (32 if moving else 8)
        self.program = gl.compute_shader(source)
        data = synthetic(width, height, moving, raw32)
        raw, albedo, normal, position, motion, previous, moments, records, variance = data
        raw_dtype = "f4" if raw32 else "f2"
        self.tex = {}
        raw_bytes = raw.astype("f2").tobytes() if not raw32 else raw.tobytes()
        self.tex["raw"] = gl.texture((width, height), 4, raw_bytes, dtype=raw_dtype)
        self.tex["backup"] = gl.texture((width, height), 4, raw_bytes, dtype=raw_dtype)
        self.tex["albedo"] = gl.texture((width, height), 4, albedo.tobytes(), dtype="f4")
        self.tex["normal"] = gl.texture((width, height), 4, normal.tobytes(), dtype="f4")
        self.tex["position"] = gl.texture((width, height), 4, position.tobytes(), dtype="f4")
        self.tex["motion"] = gl.texture((width, height), 4, motion.tobytes(), dtype="f2")
        self.tex["previous"] = gl.texture((width, height), 4, previous.tobytes(), dtype="f4")
        self.tex["next"] = gl.texture((width, height), 4, previous.tobytes(), dtype="f4")
        self.tex["moments"] = gl.texture((width, height), 4, moments.tobytes(), dtype="f4")
        self.tex["nextmom"] = gl.texture((width, height), 4, moments.tobytes(), dtype="f4")
        self.tex["work0"] = gl.texture((width, height), 4, raw.tobytes(), dtype="f4")
        self.tex["work1"] = gl.texture((width, height), 4, raw.tobytes(), dtype="f4")
        self.tex["hist0"] = gl.texture((width, height), 4, records.tobytes(), dtype="u4")
        self.tex["hist1"] = gl.texture((width, height), 4, records.tobytes(), dtype="u4")
        self.tex["variance"] = gl.texture((width, height), 1, variance.tobytes(), dtype="f4")
        self.stats = gl.buffer(reserve=8)
        self.still = gl.buffer(reserve=16)
        self.ubo = gl.buffer(reserve=64)
        for unit, key in ((1, "albedo"), (2, "normal"), (3, "position"), (4, "motion"),
                          (5, "previous"), (7, "moments"), (11, "backup"), (13, "hist0"),
                          (14, "hist1"), (15, "variance")):
            self.tex[key].use(unit)
        for unit, key in enumerate(("raw", "next", "nextmom")):
            self.tex[key].bind_to_image(unit)
        self.stats.bind_to_storage_buffer(12)
        self.still.bind_to_storage_buffer(16)
        self.ubo.bind_to_uniform_block(0)

    def pipeline(self, count, timed=False):
        self.stats.clear()
        self.still.clear()
        source, dest = self.tex["work1"], self.tex["work0"]
        stages = [(0, 1), (1, 1)] + [(2, 1 << i) for i in range(count)] + [(3, 1)]
        queries = []
        for stage, step in stages:
            source.use(9)
            dest.bind_to_image(3, read=False, write=True)
            self.ubo.write(struct.pack(
                "6I2f4f2IfI", self.w, self.h, stage, step, self.flags, 24,
                3.0, 0.0, 0.0, 0.0, 0.0, 0.01, 16, 0, 0.01, 0,
            ))
            if timed:
                query = self.gl.query(time=True)
                queries.append(query)
                with query:
                    self.program.run((self.w + 7) // 8, (self.h + 7) // 8)
            else:
                self.program.run((self.w + 7) // 8, (self.h + 7) // 8)
            self.gl.memory_barrier()
            source, dest = dest, source
        if timed:
            return np.array([q.elapsed for q in queries]) * 1e-6
        return tuple(self.tex[k].read() for k in ("raw", "next", "nextmom"))

    def release(self):
        for resource in (*self.tex.values(), self.stats, self.still, self.ubo, self.program):
            resource.release()


def main():
    import moderngl

    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, help="reference GLSL file instead of pre-change Git revision")
    parser.add_argument("--timing", action="store_true", help="also time 1080p GL compute dispatches")
    args = parser.parse_args()
    ref = args.reference.read_text(encoding="utf-8") if args.reference else subprocess.check_output(
        ["git", "show", f"b438a4ad7a49d5eae9dc83ef07724ed2fa0d9319:{SHADER.relative_to(ROOT).as_posix()}"],
        cwd=ROOT, text=True, encoding="utf-8",
    )
    gl = moderngl.create_standalone_context(require=460)
    print(gl.info["GL_RENDERER"])
    texts = (ref, SHADER.read_text(encoding="utf-8"))
    for raw32 in (False, True):
        for moving in (False, True):
            outputs = []
            for text in texts:
                run = Run(gl, source_for_gl(text, raw32), 133, 157, moving, raw32)
                outputs.append([run.pipeline(n) for n in range(1, 6)])
                run.release()
            history = np.frombuffer(outputs[0][0][2], dtype="f4")[2::4]
            if moving and not (np.any(history >= 4) and np.any(history < 4)):
                raise SystemExit("Invalid fixture: expected both variance paths")
            if outputs[0] != outputs[1]:
                for count, pair in enumerate(zip(*outputs), 1):
                    for name, old, new in zip(("raw", "feedback", "moments"), *pair):
                        if old != new:
                            raise SystemExit(f"FAIL {raw32=} {moving=} {count=} {name}")
            if outputs[0][0][0] == outputs[0][-1][0]:
                raise SystemExit("Invalid fixture: changing the iteration count had no effect")
            print(f"PASS {raw32=} {moving=} 1..5 passes, identical raw/feedback/moments")
    if args.timing:
        run = Run(gl, source_for_gl(ref, False), 1920, 1080, True, False)
        programs = [run.program, gl.compute_shader(source_for_gl(texts[1], False))]
        samples = [[], []]
        for frame in range(20):
            for index in ((0, 1) if frame % 2 else (1, 0)):
                run.program = programs[index]
                times = run.pipeline(4, timed=True)
                if frame >= 4:
                    samples[index].append(times)
        for label, rows in zip(("reference", "current"), samples):
            ms = np.median(rows, axis=0)
            print(label, "GL ms (temporal, variance, 4 spatial, compose)", ms.round(3),
                  "median total", round(np.median(np.sum(rows, axis=1)), 3))
        run.program = programs[0]
        programs[1].release()
        run.release()


if __name__ == "__main__":
    main()
