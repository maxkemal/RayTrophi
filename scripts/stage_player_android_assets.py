#!/usr/bin/env python3
"""Stage the Android Player APK assets from the ONE Player package (dist/RayTrophiPlayer).

Packaging rule (docs/dev/AJAN_KOORDINASYON.md rule 7): there is a single Player package,
built by scripts/package_player.ps1. Android does not get a parallel packaging flow; it takes a
filtered copy of that package:

  shaders/**           compiled SPIR-V, verbatim
  assets/**            AssetRegistry data and the package's registered translations
  scenes/<scene>/**    the chosen scene with its .rtp.bin / sidecars / audio / environment
  assets/player_icon.png  the app icon (largest .ico frame), shown in the game menu header
  player_scenes.json   generated: ONE scene (default; the Player opens it at launch) or several
                       (--scenes/--all; the Player then starts on the game library)

Never staged: executables/DLLs, perception runtime, redist, logs/dumps, imgui.ini, and local
configuration that can hold secrets (ipc_tokens.json, player_operator.json, agents_config.json).

Output: android/app/build/rt_assets/ (git-ignored) + rt_asset_manifest.txt whose first line is
"stamp <sha256 of paths+contents>". Platform::extractBundledAssets (PlatformOs.cpp) copies the
listed files into the app's internal storage when the stamp changes.

Demo scenes stay local (never committed) and are read from the local dist folder.
Only staged embedded JPEG/PNG material textures are resized, to 512 pixels by default.

Usage:
  python scripts/stage_player_android_assets.py                     # scene = first in player_scenes.json
  python scripts/stage_player_android_assets.py --scene pastel-paint-workshop
  python scripts/stage_player_android_assets.py --scenes pastel-paint-workshop,kids-play-room
  python scripts/stage_player_android_assets.py --all --max-texture 512
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, "dist", "RayTrophiPlayer")
OUT = os.path.join(ROOT, "android", "app", "build", "rt_assets")
MANIFEST = "rt_asset_manifest.txt"

# Inside a staged scene folder: documentation/test notes are not runtime data.
SCENE_SKIP_SUFFIXES = (".md", ".TEST.md")
DEFAULT_MAX_TEXTURE = 512
# Environment maps on Android: a 4096x2048 HDRI is 64 MB of RGBA16F GPU memory and
# is sampled unmipped (sky, transmission cone taps), which thrashes a mobile texture
# cache. 2048 is 16 MB; the PC package keeps the original (quality floor rule: the
# device class is raised, the authored asset is not degraded on hardware that can
# carry it).
DEFAULT_MAX_HDRI = 2048
ENVIRONMENT_SUFFIXES = (".exr", ".hdr")
# Desktop-only material page variants; Android uses the 32-page shader ABI.
PC_WIDE_SHADER_SUFFIX = "_pages64.spv"


def shrink_environment_maps(rels, max_width):
    """Downscale staged environment maps (in place, under OUT) to max_width.

    INTER_AREA = box average, so the integrated radiance (what lights the scene)
    is preserved; only angular detail is lost. Same file name and format, so the
    project's path keeps resolving. Values stay float; EXR is written as half,
    like the source assets.
    """
    targets = [rel for rel in rels if rel.lower().endswith(ENVIRONMENT_SUFFIXES)]
    if not targets:
        return
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import cv2  # imported lazily: only scenes with an HDRI need it
    for rel in targets:
        path = os.path.join(OUT, rel)
        image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError("cannot read environment map %s (OpenCV EXR/HDR support)" % rel)
        height, width = image.shape[:2]
        if width <= max_width:
            print("hdri: %s %dx%d kept" % (rel, width, height))
            continue
        new_w = max_width
        new_h = max(1, round(height * max_width / width))
        small = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        params = []
        if rel.lower().endswith(".exr"):
            params = [cv2.IMWRITE_EXR_TYPE, cv2.IMWRITE_EXR_TYPE_HALF]
        if not cv2.imwrite(path, small, params):
            raise ValueError("cannot write environment map %s" % rel)
        print("hdri: %s %dx%d -> %dx%d (%d KB)" % (rel, width, height, new_w, new_h,
                                                   os.path.getsize(path) // 1024))
EMBEDDED_IMAGE_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


def fail(message: str) -> None:
    print("FAIL: " + message, file=sys.stderr)
    sys.exit(1)


def collect(src_dir: str, rel_prefix: str, skip_suffixes=()) -> list:
    files = []
    for base, dirs, names in os.walk(src_dir):
        dirs.sort()
        for name in sorted(names):
            if name.endswith(skip_suffixes):
                continue
            full = os.path.join(base, name)
            rel = os.path.relpath(full, src_dir).replace("\\", "/")
            files.append((full, rel_prefix + rel))
    return files


def locale_files(directory: Path) -> list[tuple[str, str]]:
    """Return only the catalog files selected by this game's registry."""
    manifest = directory / "locales.json"
    registry = json.loads(manifest.read_bytes())
    if not isinstance(registry, dict) or not isinstance(registry.get("locales"), list):
        raise ValueError(f"Invalid locale registry: {manifest}")
    files = [(str(manifest), "assets/i18n/locales.json")]
    seen = set()
    for entry in registry["locales"]:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid locale entry in {manifest}")
        code = entry.get("code")
        name = entry.get("name")
        if (not isinstance(code, str) or not re.fullmatch(r"[a-z]+(?:-[a-z]+)*", code)
                or code == "locales" or code in seen or not isinstance(name, str)
                or not name.strip()):
            raise ValueError(f"Invalid or duplicate locale in {manifest}: {code}")
        seen.add(code)
        path = directory / f"{code}.json"
        catalog = json.loads(path.read_bytes())
        if (not isinstance(catalog, dict) or not catalog
                or not all(isinstance(text, str) for text in catalog.values())):
            raise ValueError(f"Invalid locale catalog: {path}")
        files.append((str(path), f"assets/i18n/{path.name}"))
    if "en" not in seen:
        raise ValueError(f"Missing English fallback in {manifest}")
    return files


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive texture size")
    return number


def normalize_normal_map(image) -> None:
    normalized = []
    for pixel in image.getdata():
        x, y, z = (component / 127.5 - 1.0 for component in pixel[:3])
        length = math.sqrt(x * x + y * y + z * z)
        if length < 0.01:
            x, y, z, length = 0.0, 0.0, 1.0, 1.0
        rgb = tuple(round(127.5 * (component / length + 1.0)) for component in (x, y, z))
        normalized.append(rgb + pixel[3:])
    image.putdata(normalized)


def resize_embedded_texture(payload: bytes, entry: dict, limit: int) -> bytes:
    from PIL import Image

    codec = EMBEDDED_IMAGE_FORMATS.get(entry.get("format", "").lower())
    if codec is None:
        return payload
    with Image.open(io.BytesIO(payload), formats=[codec]) as source:
        width, height = source.size
        if max(width, height) <= limit:
            return payload
        scale = limit / max(width, height)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        normal = entry.get("usage") == "normal"
        has_alpha = "A" in source.getbands() or "transparency" in source.info
        if normal or source.mode in ("P", "1"):
            source = source.convert("RGBA" if has_alpha else "RGB")
        if normal and has_alpha:
            # Resize encoded vector components independently of opacity.
            image = Image.merge("RGBA", tuple(
                channel.resize(size, Image.Resampling.LANCZOS) for channel in source.split()
            ))
        else:
            image = source.resize(size, Image.Resampling.LANCZOS)
        if normal:
            normalize_normal_map(image)
        output = io.BytesIO()
        options = {"quality": 97, "subsampling": 0} if codec == "JPEG" else {}
        if "icc_profile" in source.info:
            options["icc_profile"] = source.info["icc_profile"]
        image.save(output, format=codec, **options)
    entry["width"], entry["height"] = size
    return output.getvalue()


def stage_scene_textures(project: Path, limit: int) -> None:
    shared = project.with_suffix(".rtp.shared")
    binary = project.with_suffix(".rtp.bin")
    if not shared.is_file():
        print(f"{project.stem}: no shared texture manifest")
        return
    manifest = json.loads(shared.read_bytes())
    textures = manifest.get("textures", [])
    embedded = sorted(
        (entry for entry in textures if entry["mode"] == "embed"),
        key=lambda entry: entry["offset"],
    )
    before = sum(entry["size"] for entry in embedded)
    after = before
    resized = 0
    if embedded:
        # ProjectManager writes textures as the final contiguous section.
        # Leave all earlier geometry and embedded non-texture offsets intact.
        start = embedded[0]["offset"]
        binary_size = binary.stat().st_size
        output_offset = start
        with tempfile.TemporaryFile(dir=binary.parent) as tail, binary.open("r+b") as handle:
            handle.seek(start)
            for entry in embedded:
                offset, size = entry["offset"], entry["size"]
                if offset != handle.tell() or size <= 0 or offset + size > binary_size:
                    raise ValueError(
                        f"{project.name}: invalid embedded texture range (ID {entry['id']})"
                    )
                original = handle.read(size)
                payload = resize_embedded_texture(original, entry, limit)
                resized += payload is not original
                tail.write(payload)
                entry["offset"], entry["size"] = output_offset, len(payload)
                output_offset += len(payload)
            if handle.tell() != binary_size:
                raise ValueError(f"{project.name}: embedded textures must end at the binary tail")
            if resized:
                handle.seek(start)
                tail.seek(0)
                shutil.copyfileobj(tail, handle)
                handle.truncate()
        if resized:
            shared.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
                              encoding="utf-8")
            after = output_offset - start
    print(f"{project.stem}: textures {len(textures)} -> {len(textures)}, "
          f"embedded {len(embedded)} -> {len(embedded)}, "
          f"bytes {before} -> {after}, resized {resized}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", help="scene folder name under dist/RayTrophiPlayer/scenes")
    parser.add_argument("--scenes", help="comma-separated scene folder names (library shows a card each)")
    parser.add_argument("--all", action="store_true", help="stage every scene listed in dist player_scenes.json")
    parser.add_argument("--dist", help="Player package directory to stage (profile scratch package)")
    parser.add_argument("--out", help="staging output directory (default: android/app/build/rt_assets)")
    parser.add_argument("--max-texture", type=positive_int, default=DEFAULT_MAX_TEXTURE,
                        help="maximum embedded JPEG/PNG edge in pixels (Android default: 512)")
    parser.add_argument("--max-hdri", type=int, default=DEFAULT_MAX_HDRI,
                        help="maximum environment map (.exr/.hdr) width in pixels; 0 keeps the "
                             "original (Android default: %d)" % DEFAULT_MAX_HDRI)
    args = parser.parse_args()

    global DIST, OUT
    if args.dist:
        DIST = os.path.abspath(args.dist)
    out = Path(args.out or OUT).resolve()
    build = Path(ROOT, "android", "app", "build").resolve()
    if Path(ROOT).resolve() not in build.parents or out == build or build not in out.parents:
        fail("--out must be a directory inside android/app/build")
    OUT = str(out)

    if not os.path.isdir(DIST):
        fail("dist/RayTrophiPlayer not found - run scripts/package_player.ps1 -Local first")
    with open(os.path.join(DIST, "player_scenes.json"), encoding="utf-8-sig") as handle:
        scene_manifest = json.load(handle)
        packaged = scene_manifest.get("scenes", [])
    if not packaged:
        fail("dist player_scenes.json lists no scenes")

    by_folder = {}
    all_entries = []
    for entry in packaged:
        path = entry["path"].replace("\\", "/")
        parts = path.split("/")
        if len(parts) < 2 or parts[0] != "scenes" or any(p in ("", ".", "..") for p in parts):
            fail("invalid packaged scene path: " + path)
        folder = parts[1] if len(parts) > 2 else ""
        normalized = {**entry, "path": path}
        by_folder.setdefault(folder, []).append(normalized)
        all_entries.append((normalized, folder))
    wanted = list(by_folder) if args.all else (
        [name.strip() for name in args.scenes.split(",") if name.strip()] if args.scenes else
        [args.scene] if args.scene else [next(iter(by_folder))])
    for name in wanted:
        if name not in by_folder:
            fail("scene '%s' not in dist player_scenes.json" % name)
    chosen = all_entries if args.all else [
        (entry, folder) for folder in dict.fromkeys(wanted) for entry in by_folder[folder]]

    files = []
    # Shader SET from the package (it is the Player's list), CONTENTS from x64/Release/shaders:
    # the APK's libmain.so is built from current source, and an older .spv with a newer binary
    # is a known silent ABI mismatch (binding counts / push sizes).
    fresh_dir = os.path.join(ROOT, "x64", "Release", "shaders")
    # Android consumes the Vulkan 1.1 (SPIR-V 1.3) build of the same GLSL on every device:
    # a 1.1 driver rejects SPIR-V 1.5. scripts/compile_player_android_vk11.py writes it;
    # ray tracing stages it cannot lower keep the Release copy (1.1 devices never load them).
    vk11_dir = os.path.join(ROOT, "x64", "Release", "shaders_vk11")
    vk11_staged = 0
    refreshed = 0
    for full, rel in collect(os.path.join(DIST, "shaders"), "shaders/"):
        if rel.lower().endswith(PC_WIDE_SHADER_SUFFIX):
            continue
        if rel in ("shaders/transient_vfx.rtvfx", "shaders/transient_vfx_library.rtvfx"):
            continue  # Android creates the compact atlas on the device.
        fresh = os.path.join(fresh_dir, rel[len("shaders/"):])
        vk11 = os.path.join(vk11_dir, rel[len("shaders/"):])
        if os.path.isfile(vk11) and (not os.path.isfile(fresh) or
                                     os.path.getmtime(vk11) >= os.path.getmtime(fresh)):
            files.append((vk11, rel))
            vk11_staged += 1
            continue
        if os.path.isfile(vk11):
            fail("%s is older than x64/Release/shaders: run scripts/compile_player_android_vk11.py"
                 % os.path.basename(vk11))
        if os.path.isfile(fresh):
            with open(full, "rb") as a, open(fresh, "rb") as b:
                if a.read() != b.read():
                    refreshed += 1
            full = fresh
        files.append((full, rel))
    print("shaders: %d from shaders_vk11 (Vulkan 1.1 / SPIR-V 1.3)" % vk11_staged)
    if not vk11_staged:
        print("note: no Vulkan 1.1 shader set; Vulkan 1.1 devices will reject SPIR-V 1.5. "
              "Run scripts/compile_player_android_vk11.py")
    if refreshed:
        print("note: %d packaged shaders differ from x64/Release/shaders; staged the Release copies "
              "(re-run scripts/package_player.ps1 -Local to refresh the Windows package too)" % refreshed)
    files += [
        (full, rel) for full, rel in collect(os.path.join(DIST, "assets"), "assets/")
        if not rel.startswith("assets/i18n/") and rel not in (
            "assets/vfx/transient_vfx.rtvfx", "assets/vfx/transient_vfx_library.rtvfx")
    ]
    catalogs = Path(DIST) / "assets/i18n"
    if not catalogs.exists():
        # Legacy packages predate localization. Never replace an authored registry.
        catalogs = Path(ROOT) / "RayTrophiStudio/assets/i18n"
    files += locale_files(catalogs)
    icon = os.path.join(ROOT, "RayTrophiStudio", "source", "resources", "RayTrophi_icon.ico")
    if os.path.isfile(icon):
        # SDL_image cannot decode the PNG-compressed frames of a modern .ico: ship the largest
        # frame as PNG instead (written under OUT, which is cleared and re-staged every run).
        from PIL import Image
        with Image.open(icon) as image:
            sizes = sorted(image.info.get("sizes", [image.size]), key=lambda size: size[0] * size[1])
            image.size = sizes[-1]
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
            png = os.path.join(os.path.dirname(OUT), "rt_icon_player_icon.png")
            image.convert("RGBA").save(png, "PNG")
        files.append((os.path.abspath(png), "assets/player_icon.png"))
    scene_folders = list(dict.fromkeys(folder for _, folder in chosen))
    if "" in scene_folders:
        files += collect(os.path.join(DIST, "scenes"), "scenes/", SCENE_SKIP_SUFFIXES)
    else:
        for folder in scene_folders:
            files += collect(os.path.join(DIST, "scenes", folder), f"scenes/{folder}/",
                             SCENE_SKIP_SUFFIXES)
    staged_paths = {rel for _, rel in files}
    for entry, _ in chosen:
        if entry["path"] not in staged_paths:
            fail("scene file %s missing from the package" % entry["path"])
    if not any(rel.endswith(".spv") for _, rel in files):
        fail("no .spv shaders in the package")

    output_manifest = {"scenes": [{"name": e.get("name") or Path(e["path"]).stem,
                                   "path": e["path"]} for e, _ in chosen]}
    startup = scene_manifest.get("startup_scene")
    if isinstance(startup, str):
        startup = startup.replace("\\", "/")
        if any(entry["path"] == startup for entry, _ in chosen):
            output_manifest["startup_scene"] = startup
    identity = scene_manifest.get("game_identity")
    if identity is not None:
        chosen_paths = {entry["path"] for entry, _ in chosen}
        try:
            identity_scenes = [entry for entry in identity["scenes"]
                               if entry["path"] in chosen_paths]
            if {entry["path"] for entry in identity_scenes} != chosen_paths:
                fail("game identity does not cover the staged scene selection")
            output_manifest["game_identity"] = {
                "game_id": identity["game_id"],
                "scenes": identity_scenes,
            }
        except (KeyError, TypeError):
            fail("invalid packaged game identity")
    scene_list = json.dumps(output_manifest, ensure_ascii=False, indent=2).encode("utf-8")

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    digest = hashlib.sha256()
    total = 0
    for full, rel in files:
        target = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(full, target)
    try:
        for _, rel in files:
            if rel.startswith("scenes/") and rel.lower().endswith(".rtp"):
                project = Path(OUT) / rel
                document = json.loads(project.read_bytes())
                design = document.get("game_design") or {}
                if "android_release_profile" in design:
                    del design["android_release_profile"]
                    project.write_text(json.dumps(document, ensure_ascii=False,
                                                  separators=(",", ":")), encoding="utf-8")
                stage_scene_textures(project, args.max_texture)
        if args.max_hdri:
            shrink_environment_maps([rel for _, rel in files if rel.startswith("scenes/")],
                                    args.max_hdri)
    except (ImportError, OSError, ValueError) as error:
        fail(str(error))
    for _, rel in files:
        target = os.path.join(OUT, rel)
        digest.update(rel.encode("utf-8") + b"\0")
        with open(target, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        total += os.path.getsize(target)
    with open(os.path.join(OUT, "player_scenes.json"), "wb") as handle:
        handle.write(scene_list)
    digest.update(b"player_scenes.json\0" + scene_list)
    rels = [rel for _, rel in files] + ["player_scenes.json"]

    with open(os.path.join(OUT, MANIFEST), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("stamp %s\n" % digest.hexdigest())
        for rel in rels:
            handle.write(rel + "\n")
    print("staged %d files, %.1f MiB, scene(s) %s -> %s" % (
        len(rels), total / (1024.0 * 1024.0),
        ", ".join(entry["path"] for entry, _ in chosen), os.path.relpath(OUT, ROOT)))


if __name__ == "__main__":
    main()
