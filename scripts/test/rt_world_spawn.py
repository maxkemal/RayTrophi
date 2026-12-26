#!/usr/bin/env python3
"""Living World T3 IPC verification: world.spawn / world.despawn / world.spawned.

Follows frozen contract in docs/dev/LIVING_WORLD_WORK_PACKAGES.md §3.2 & §4.0.1 (T3).
Creates its own ground, sun, and source object (never assumes "Cube" exists), cleans up
everything it created, measures pixel diffs (never PNG bytes) in Preview (RayFusion on/off)
and Vulkan RT, prints a single summary table with N/N PASS, and exits 1 on any failure.
"""
from __future__ import annotations

import base64
import io
import time

import sys
import tempfile
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageChops, ImageStat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc, RtIpcError  # type: ignore


def pixel_diff_stats(img_a: Image.Image, img_b: Image.Image) -> Tuple[float, float, int]:
    """Return (mean_abs_diff, max_channel_diff, changed_pixels_over_4) for two RGB images."""
    a = img_a.convert("RGB")
    b = img_b.convert("RGB")
    if a.size != b.size:
        raise ValueError(f"image size mismatch: {a.size} vs {b.size}")
    diff = ImageChops.difference(a, b)
    pixels = list(diff.getdata())
    total = len(pixels)
    if total == 0:
        return 0.0, 0.0, 0
    sum_diff = 0.0
    max_diff = 0.0
    changed_over_4 = 0
    for r, g, bl in pixels:
        m = max(r, g, bl)
        sum_diff += (r + g + bl) / 3.0
        if m > max_diff:
            max_diff = float(m)
        if m > 4:
            changed_over_4 += 1
    return sum_diff / total, max_diff, changed_over_4


def images_match(img_a: Image.Image, img_b: Image.Image,
                 mean_threshold: float, max_changed_pixels: int = 8) -> Tuple[bool, str]:
    """Compare two rendered frames using pixel difference threshold."""
    mean_d, max_d, changed = pixel_diff_stats(img_a, img_b)
    ok = (mean_d <= mean_threshold) and (changed <= max_changed_pixels)
    return ok, f"mean={mean_d:.3f} max={max_d:.1f} px>4={changed} thr={mean_threshold:.3f}"


def images_differ(img_a: Image.Image, img_b: Image.Image,
                  min_mean_diff: float = 0.5, min_changed_pixels: int = 50) -> Tuple[bool, str]:
    """Verify spawning visibly changed the rendered frame."""
    mean_d, max_d, changed = pixel_diff_stats(img_a, img_b)
    ok = (mean_d >= min_mean_diff) or (changed >= min_changed_pixels)
    return ok, f"mean={mean_d:.3f} max={max_d:.1f} px>4={changed}"


def capture_image(ipc: RtIpc, wait: float) -> Image.Image:
    """The settled viewport, averaged to 160x90 so that sampling noise does not decide."""
    # An idle viewport shows its last frame; the camera call makes it draw new ones.
    ipc.call("camera.set_position", position=CAMERA)
    time.sleep(wait)
    data = base64.b64decode(ipc.call("viewport.get_screenshot")["image_base64"])
    return Image.open(io.BytesIO(data)).convert("RGB").resize((160, 90), Image.BOX)


CAMERA = [6.0, 5.0, 9.0]


def log_text() -> str:
    root = Path(__file__).resolve().parents[2]
    logs = [p for p in (root / "SceneLog.txt", root / "x64" / "Release" / "SceneLog.txt") if p.exists()]
    return max(logs, key=lambda p: p.stat().st_mtime).read_text(encoding="utf8", errors="replace")


FULL_BUILDS = ("buildRasterGeometry done", "begin rebuildAcc", "need a full build")


def verify_mode(ipc: RtIpc, mode_name: str, shading: str, tier: str, wait: float, source_name: str, check, seen: list) -> None:
    ipc.call("viewport.set_shading", mode=shading)
    if tier:
        print(mode_name, str(ipc.call("viewport.set_presentation_tier", tier=tier))[:300])
    rays = tier.startswith("hybrid")
    def traced() -> tuple:
        state = ipc.call("rayfusion.scene_as") if rays else {}
        return state.get("instance_count"), state.get("builds")
    if rays:  # without a ray traced effect this view is the plain raster picture
        ipc.call("rayfusion.set_screen_gi", enabled=True)
    f0 = capture_image(ipc, wait + 4)
    f1 = capture_image(ipc, wait)
    check(f"{mode_name}_picture_lit", sum(ImageStat.Stat(f1).mean) / 3 > 8, f"brightness={sum(ImageStat.Stat(f1).mean) / 3:.0f}")
    # What the view differs by when nothing changes; RayFusion never stands quite still.
    noise = [pixel_diff_stats(f1, f0)] + [pixel_diff_stats(f1, capture_image(ipc, 1.0)) for _ in range(3)]
    noise_mean, noise_max, noise_px = (max(n[k] for n in noise) for k in range(3))
    # Equal pictures in two modes mean that the switch did nothing and the later rows prove nothing.
    apart = [round(pixel_diff_stats(f1, other)[0], 2) for other in seen]
    check(f"{mode_name}_is_another_view", all(d > 0.05 for d in apart), f"mean to earlier views={apart} noise={noise_mean:.3f}")
    seen.append(f1)
    begin = len(log_text())
    before = traced()
    sp = ipc.call("world.spawn", items=[
        {"source": source_name, "at": [0.0, 1.0, 0.0], "scale": [1.5, 1.5, 1.5]}
    ])
    f_spawn = capture_image(ipc, wait)
    during = traced()
    ok, detail = images_differ(f1, f_spawn)
    check(f"{mode_name}_spawn_visible", ok, detail)
    ipc.call("world.despawn", handles=[it["handle"] for it in sp["items"]])
    f_after = capture_image(ipc, wait)
    ok, detail = images_match(f1, f_after, max(0.35, noise_mean * 1.5 + 0.1), max(12, noise_px * 2 + 4))
    # A shadow left behind is small in the mean and strong in one place.
    ok = ok and pixel_diff_stats(f1, f_after)[1] <= noise_max * 2 + 4
    detail += f" idle={noise_mean:.3f}/{noise_max:.0f}/{noise_px}"
    check(f"{mode_name}_despawn_restores", ok, detail)
    if rays:
        after = traced()
        check(f"{mode_name}_ray_structure", during == (before[0] + 1, before[1]) and after == before,
              f"objects, builds: {before} {during} {after}")
        ipc.call("rayfusion.set_screen_gi", enabled=False)
    text = log_text()[begin:]
    counts = {line: text.count(line) for line in FULL_BUILDS if line in text}
    check(f"{mode_name}_no_full_build", not counts, str(counts or [l[-90:] for l in text.splitlines() if "spawns:" in l]))


def main() -> int:
    rows: list[tuple[str, bool, str]] = []
    created_nodes: list[str] = []
    ipc: RtIpc | None = None

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    ground_name = "T3_Ground"
    source_name = "T3_SpawnSource"
    sun_name = None
    camera = None
    taa = None

    try:
        ipc = RtIpc()
        base_state = ipc.call("world.spawned")
        check("empty_scene_spawned", base_state.get("count", -1) == 0,
              f"count={base_state.get('count')}")

        if ipc.call("scene.list_objects"):
            raise RuntimeError("the scene is not empty")
        for name, at, size in ((ground_name, [0.0, -0.5, 0.0], [20.0, 1.0, 20.0]),
                               (source_name, [40.0, 1.0, 40.0], [1.0, 1.0, 1.0])):
            created_nodes.append(ipc.call("scene.add_primitive", type="cube", name=name, size=1.0))
            ipc.call("scene.set_transform", name=created_nodes[-1], translation=at, scale=size)
        ground_name, source_name = created_nodes
        sun_name = ipc.call("lights.add", type="directional", position=[8.0, 12.0, 6.0])
        camera = ipc.call("camera.get")
        ipc.call("camera.set_position", position=CAMERA)
        ipc.call("camera.set_target", target=[0.0, 0.5, 0.0])
        ipc.call("viewport.capture", enabled=True)
        taa = ipc.call("viewport.taa")  # its jitter moves every edge between two pictures
        ipc.call("viewport.set_taa", enabled=False, samples=taa["target_samples"])
        check("setup_scene_assets", True, f"{ground_name}, {source_name}, {sun_name}")

        seen: list = []
        for mode_name, shading, tier, wait in [
            ("solid", "solid", "", 1.0),
            ("preview_rf_off", "material", "fast_raster", 1.5),
            ("preview_rf_on", "material", "hybrid_rayfusion_rt", 3.0),
            ("vulkan_rt", "rendered", "", 5.0),
        ]:
            try:
                verify_mode(ipc, mode_name, shading, tier, wait, source_name, check, seen)
            except Exception as exc:
                check(f"{mode_name}_capture", False, str(exc))
        # The batch runs in Vulkan RT, the view that waits for the graphics card in every batch.

        # Spawn 500 objects in a single request and despawn all.
        items_500 = [
            {"source": source_name,
             "at": [float(i % 25) * 1.5 - 18.0, 1.0, float(i // 25) * 1.5 - 15.0]}
            for i in range(500)
        ]
        sp500 = ipc.call("world.spawn", items=items_500)
        handles_500 = [it["handle"] for it in sp500.get("items", [])]
        dp500 = ipc.call("world.despawn", handles=handles_500)
        check("single_batch_500",
              len(handles_500) == 500 and int(dp500.get("removed", 0)) == 500,
              f"spawned={len(handles_500)} removed={dp500.get('removed')}")

        # Malformed requests: each must fail, name the field, and leave world.spawned unchanged.
        before_bad = ipc.call("world.spawned").get("count", -1)
        bad_cases = [
            ("bad_unknown_field", {"items": [{"source": source_name, "at": [0, 1, 0], "bogus": 1}]}, "bogus"),
            ("bad_missing_at", {"items": [{"source": source_name}]}, "at"),
            ("bad_string_scale", {"items": [{"source": source_name, "at": [0, 1, 0], "scale": "big"}]}, "scale"),
            ("bad_15hex_key_source", {
                "items": [{"source": source_name, "at": [0, 1, 0],
                           "key": {"source": "0123456789abcde", "cell": [0, 0], "candidate": 0}}]
            }, "source"),
            ("bad_last_item_atomic", {
                "items": [
                    {"source": source_name, "at": [0, 1, 0]},
                    {"source": source_name, "at": [1, 1, 0]},
                    {"source": source_name},
                ]
            }, "at"),
        ]
        for label, payload, expected_field in bad_cases:
            err_msg = ""
            refused = False
            try:
                ipc.call("world.spawn", **payload)
            except RtIpcError as exc:
                refused = True
                err_msg = str(exc)
            after_bad = ipc.call("world.spawned").get("count", -1)
            ok = refused and (expected_field in err_msg) and (after_bad == before_bad)
            check(label, ok, f"refused={refused} msg='{err_msg}' count={after_bad}")

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            try:
                ipc.call("world.despawn", all=True)
            except Exception:
                pass
            try:
                ipc.call("viewport.capture", enabled=False)
                for index, light in reversed(list(enumerate(ipc.call("lights.list")))):
                    if sun_name and sun_name in (light, light.get("name") if isinstance(light, dict) else None):
                        ipc.call("lights.delete", index=index)
                if taa:
                    ipc.call("viewport.set_taa", enabled=taa["enabled"], samples=taa["target_samples"])
                if camera:
                    ipc.call("camera.set_position", position=camera["position"])
                    ipc.call("camera.set_target", target=camera["target"])
                ipc.call("viewport.set_shading", mode="solid")
            except Exception as exc:
                print("cleanup:", exc)
            for node in reversed(created_nodes):
                try:
                    ipc.call("scene.delete", name=node)
                except Exception:
                    pass
            ipc.close()

    print("\n=== T3 rt_world_spawn.py ===")
    passed = 0
    for name, ok, detail in rows:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  {status:4s}  {name:30s}  {detail}")
    print(f"SUMMARY: {passed}/{len(rows)} PASS")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
