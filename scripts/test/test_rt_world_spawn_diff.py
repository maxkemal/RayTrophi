#!/usr/bin/env python3
"""Offline unit test for T3 pixel comparison helpers in rt_world_spawn.py.

Proves that a small darkened shadow patch causes images_match() to FAIL.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_world_spawn  # type: ignore


def main() -> int:
    base = Image.new("RGB", (128, 128), (180, 180, 180))

    # 1. Identical images must match.
    ok_same, detail_same = rt_world_spawn.images_match(base, base.copy(), mean_threshold=0.35)
    assert ok_same, f"identical images should match: {detail_same}"
    print(f"  PASS identical_matches ({detail_same})")

    # 2. Small shadow patch (8x8 darkened region) MUST FAIL images_match.
    shadowed = base.copy()
    draw = ImageDraw.Draw(shadowed)
    draw.rectangle([40, 40, 47, 47], fill=(120, 120, 120))
    ok_shadow, detail_shadow = rt_world_spawn.images_match(
        base, shadowed, mean_threshold=0.35, max_changed_pixels=8
    )
    assert not ok_shadow, f"small shadow patch MUST fail: {detail_shadow}"
    print(f"  PASS shadow_patch_fails ({detail_shadow})")

    # 3. Large spawned box change must satisfy images_differ.
    spawned = base.copy()
    draw2 = ImageDraw.Draw(spawned)
    draw2.rectangle([20, 20, 60, 60], fill=(40, 90, 200))
    ok_diff, detail_diff = rt_world_spawn.images_differ(base, spawned)
    assert ok_diff, f"spawned object should differ: {detail_diff}"
    print(f"  PASS spawned_object_differs ({detail_diff})")

    print("PASS test_rt_world_spawn_diff (3/3 checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
