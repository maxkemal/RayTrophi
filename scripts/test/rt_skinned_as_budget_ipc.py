"""Live IPC acceptance for the skinned acceleration-structure scheduler.

Run externally with RayTrophi Studio open on a scene that already contains a
ready skinned RayFusion setup:

    python scripts/test/rt_skinned_as_budget_ipc.py

This probe is intentionally scene-dependent.  It prints ``SKIP`` (success
exit) when the GPU lacks hardware RT/ray query support or the current scene has
no ready skinned BLAS.  It does not infer pose hashes, per-rig scheduling, or
motion-vector behaviour from the aggregate counters.

Requirements on the caller scene: MaterialPreview shading, an animated skinned
character (``rig.set_pose_view mode=animated``) and the camera looking at it.

Frustum / screen-size priority (Hybrid tier):
  * viewport.set_skinned_as_policy validates its input (bad values rejected).
  * min_screen_px=4096 makes every visible character "small":
    skin_refits_deferred_small must grow and skin_refits must drop.
  * Aiming the camera 180 degrees away (camera.set_target) makes the character
    off-frustum: skin_refits_deferred_offscreen must grow and skin_refits must
    drop below the in-view run (only the starvation bound refits it), while
    skin_refit_peak_staleness_frames stays bounded by max_defer_frames + slack.
Camera, policy, tier and timeline are restored in ``finally``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc, RtIpcError


PRESENTATION_FIELDS = (
    "skin_refits",
    "skin_refit_ms",
    "tlas_recorded_refreshes",
    "hardware_rt",
    "ray_query",
    "active_tier",
)
SCENE_AS_FIELDS = ("hardware_rt", "ready", "blas_skinned")
PRIORITY_FIELDS = (
    "skin_min_screen_px",
    "skin_max_defer_frames",
    "skin_refits_deferred_offscreen",
    "skin_refits_deferred_small",
    "skin_refits_deferred_budget",
    "skin_refit_max_staleness_frames",
    "skin_refit_peak_staleness_frames",
)
TEST_MAX_DEFER_FRAMES = 15
# Slack on top of max_defer_frames: the 8-refit budget and the 2 ms recording
# target can push an overdue slot a few frames further.
STALENESS_SLACK_FRAMES = 30


def require_fields(value: dict, fields: tuple[str, ...], label: str) -> None:
    missing = [field for field in fields if field not in value]
    assert not missing, f"{label}: missing fields {missing}: {value!r}"


def play_and_measure(ipc: RtIpc, duration: float, label: str) -> dict:
    before = ipc.call("viewport.get_presentation_status")
    ipc.call("timeline.play")
    time.sleep(duration)
    ipc.call("timeline.pause")
    after = ipc.call("viewport.get_presentation_status")
    require_fields(before, PRESENTATION_FIELDS + PRIORITY_FIELDS, f"{label} before")
    require_fields(after, PRESENTATION_FIELDS + PRIORITY_FIELDS, f"{label} after")
    keys = (
        "skin_refits",
        "tlas_recorded_refreshes",
        "skin_refits_deferred_offscreen",
        "skin_refits_deferred_small",
        "skin_refits_deferred_budget",
    )
    delta = {key: after[key] - before[key] for key in keys}
    delta["peak_staleness"] = after["skin_refit_peak_staleness_frames"]
    return delta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration",
        type=float,
        default=0.75,
        help="Seconds to let timeline playback run per measurement (default: 0.75)",
    )
    args = parser.parse_args()
    assert args.duration > 0.0, "--duration must be positive"

    ipc = RtIpc()
    original_tier = None
    original_frame = None
    original_camera = None
    original_policy = None
    try:
        original_frame = ipc.call("timeline.get_frame")
        initial = ipc.call("viewport.get_presentation_status")
        require_fields(initial, PRESENTATION_FIELDS, "viewport.get_presentation_status")
        original_tier = initial["requested_tier"]

        scene_as = ipc.call("rayfusion.scene_as")
        require_fields(scene_as, SCENE_AS_FIELDS, "rayfusion.scene_as")
        if not scene_as["hardware_rt"] or not initial["hardware_rt"] or not initial["ray_query"]:
            print(
                "SKIP: hardware RT/ray query unavailable "
                f"(hardware_rt={initial['hardware_rt']}, ray_query={initial['ray_query']})"
            )
            return 0
        if not scene_as["ready"] or int(scene_as["blas_skinned"]) <= 0:
            print(
                "SKIP: caller scene has no ready skinned RT setup "
                f"(ready={scene_as['ready']}, blas_skinned={scene_as['blas_skinned']})"
            )
            return 0

        fast = ipc.call("viewport.set_presentation_tier", tier="fast_raster")
        require_fields(fast, PRESENTATION_FIELDS, "fast_raster status")
        assert fast["active_tier"] == "fast_raster", fast
        fast_before = ipc.call("viewport.get_presentation_status")
        ipc.call("timeline.play")
        time.sleep(args.duration)
        ipc.call("timeline.pause")
        fast_after = ipc.call("viewport.get_presentation_status")
        require_fields(fast_before, PRESENTATION_FIELDS, "fast_raster before")
        require_fields(fast_after, PRESENTATION_FIELDS, "fast_raster after")
        fast_delta = {
            key: fast_after[key] - fast_before[key]
            for key in ("skin_refits", "tlas_recorded_refreshes")
        }
        assert fast_delta == {"skin_refits": 0, "tlas_recorded_refreshes": 0}, (
            fast_before,
            fast_after,
        )
        print(f"[PASS] fast_raster counter deltas: {fast_delta}")

        hybrid = ipc.call("viewport.set_presentation_tier", tier="hybrid_rayfusion_rt")
        require_fields(hybrid, PRESENTATION_FIELDS, "hybrid status")
        if hybrid["active_tier"] != "hybrid_rayfusion_rt":
            print(
                "SKIP: hybrid tier fell back despite initial capability check "
                f"(active={hybrid['active_tier']})"
            )
            return 0
        require_fields(hybrid, PRIORITY_FIELDS, "hybrid status (scheduler priority fields)")
        original_policy = {
            "min_screen_px": float(hybrid["skin_min_screen_px"]),
            "max_defer_frames": int(hybrid["skin_max_defer_frames"]),
        }

        # Input validation: rejected, not clamped.
        for bad in ({"min_screen_px": -1.0}, {"max_defer_frames": -1},
                    {"max_defer_frames": 1.5}, {"bogus": 1}, {}):
            try:
                ipc.call("viewport.set_skinned_as_policy", **bad)
            except RtIpcError:
                continue
            raise AssertionError(f"set_skinned_as_policy accepted {bad!r}")
        policy = ipc.call("viewport.set_skinned_as_policy", min_screen_px=8.0,
                          max_defer_frames=TEST_MAX_DEFER_FRAMES)
        assert policy["skin_min_screen_px"] == 8.0, policy
        assert policy["skin_max_defer_frames"] == TEST_MAX_DEFER_FRAMES, policy
        print("[PASS] set_skinned_as_policy validation + apply")

        # 1) Character in view: refits happen.
        in_view = play_and_measure(ipc, args.duration, "hybrid in view")
        assert in_view["skin_refits"] > 0 or in_view["tlas_recorded_refreshes"] > 0, in_view
        print(f"[PASS] hybrid_rayfusion_rt counter growth: {in_view}")
        if in_view["skin_refits"] <= 0:
            print("SKIP: no skin refits in view; frustum priority cannot be judged "
                  "(is the character animated and in front of the camera?)")
            return 0
        if in_view["skin_refits_deferred_offscreen"] > in_view["skin_refits"]:
            print("[WARN] character mostly off-frustum already in the starting view; "
                  "aim the camera at it for a meaningful comparison", file=sys.stderr)

        # 2) Size gate: every visible character is below 4096 px.
        ipc.call("viewport.set_skinned_as_policy", min_screen_px=4096.0)
        try:
            small = play_and_measure(ipc, args.duration, "hybrid size gate")
        finally:
            ipc.call("viewport.set_skinned_as_policy", min_screen_px=8.0)
        assert small["skin_refits_deferred_small"] > 0, small
        assert small["skin_refits"] < in_view["skin_refits"], (in_view, small)
        print(f"[PASS] min_screen_px gate defers small slots: {small}")

        # 3) Frustum gate: look the opposite way from the current target.
        original_camera = ipc.call("camera.get")
        position = [float(v) for v in original_camera["position"]]
        target = [float(v) for v in original_camera["target"]]
        away = [2.0 * p - t for p, t in zip(position, target)]
        ipc.call("camera.set_target", target=away)
        time.sleep(0.1)  # let a frame publish the new frustum
        offscreen = play_and_measure(ipc, args.duration, "hybrid aimed away")
        assert offscreen["skin_refits_deferred_offscreen"] > 0, offscreen
        assert offscreen["skin_refits"] < in_view["skin_refits"], (in_view, offscreen)
        # Deferred is not dropped: the starvation bound still refits it.
        assert offscreen["peak_staleness"] <= TEST_MAX_DEFER_FRAMES + STALENESS_SLACK_FRAMES, (
            offscreen
        )
        print(f"[PASS] off-frustum slots deferred, refits dropped: {offscreen}")
        return 0
    finally:
        # Playback, camera, policy and presentation are process-global state;
        # restore all of them even when the scene is skipped or an assertion fails.
        try:
            ipc.call("timeline.pause")
        except RtIpcError:
            pass
        if original_camera is not None:
            try:
                ipc.call("camera.set_position",
                         position=[float(v) for v in original_camera["position"]])
                ipc.call("camera.set_target",
                         target=[float(v) for v in original_camera["target"]])
                print("[PASS] restored camera")
            except RtIpcError as exc:
                print(f"[WARN] could not restore camera: {exc}", file=sys.stderr)
        if original_policy is not None:
            try:
                ipc.call("viewport.set_skinned_as_policy", **original_policy)
            except RtIpcError as exc:
                print(f"[WARN] could not restore skinned AS policy: {exc}", file=sys.stderr)
        if original_frame is not None:
            try:
                ipc.call("timeline.set_frame", frame=int(original_frame))
            except RtIpcError:
                pass
        if original_tier is not None:
            try:
                restored = ipc.call("viewport.set_presentation_tier", tier=original_tier)
                assert restored["requested_tier"] == original_tier, restored
                print(f"[PASS] restored presentation tier: {original_tier}")
            except (RtIpcError, AssertionError) as exc:
                print(f"[WARN] could not restore presentation tier: {exc}", file=sys.stderr)
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
