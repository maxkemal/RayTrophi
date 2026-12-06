"""Live IPC acceptance for Phase 3 direct RT, raster FSR, and motion AOV.

Run externally with RayTrophi Studio open.  This probe changes only session
render/timeline state and restores it before returning; it never builds or
launches the application.  Missing hardware, SDK, scene readiness, or an
actual active path produces an explicit ``SKIP`` rather than being reported as
success based on a requested mode or a fallback tier.  Use ``--player`` for an
already running Player; Player advances the viewport through reversible camera
orbits because its IPC policy has no timeline transport or fixed-frame render.
Use ``--player --require-skinned-motion --character NAME`` with a playing character
to require fresh Full RT publications and prior skinned-position dispatches.
"""

from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import PLAYER_PIPE_NAME, PIPE_NAME, RtIpc, RtIpcError


def require_fields(value: dict, fields: tuple[str, ...], label: str) -> None:
    missing = [field for field in fields if field not in value]
    assert not missing, f"{label}: missing {missing}: {value!r}"


def require_player_skinned_motion(ipc: RtIpc, character: str) -> None:
    def dispatches() -> dict[str, int]:
        devices = ipc.call("render.motion_stats")["devices"]
        return {
            device["role"]: int(device["skinned_motion_dispatches"])
            for device in devices
            if device["rt_available"] and device["rt_enabled"]
        }

    def presentation() -> dict:
        status = ipc.call("viewport.get_presentation_status")
        assert status["active_tier"] == "full_vulkan_rt" and status["direct_rt_presenting"], (
            "Skinned-motion acceptance requires active direct Full RT", status
        )
        return status

    animation_before = ipc.call("anim.status", character=character)
    assert animation_before["playing"] and not animation_before["paused"], (
        f"Start a looping clip on {character!r} before running skinned-motion acceptance",
        animation_before,
    )
    animation_after = animation_before
    before = dispatches()
    frames_before = int(presentation()["direct_rt_frames"])
    after = before
    frames_after = frames_before
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        time.sleep(0.1)
        after = dispatches()
        frames_after = int(presentation()["direct_rt_frames"])
        animation_after = ipc.call("anim.status", character=character)
        advanced = (
            animation_after["playing"] and not animation_after["paused"]
            and animation_after["clip"] == animation_before["clip"]
            and abs(float(animation_after["time"]) - float(animation_before["time"])) > 1e-4
        )
        for role, count in before.items():
            delta = after.get(role, count) - count
            if advanced and frames_after > frames_before and delta >= 2:
                print(
                    f"[PASS] Player skinned motion ({role}): {delta} fresh dispatches, "
                    f"{frames_after - frames_before} direct RT publications"
                )
                return

    raise AssertionError(
        "Player did not publish fresh Full RT frames with at least two skinned motion "
        "dispatches. Load a scene with a running skinned animation. "
        f"frames={frames_before}->{frames_after}, dispatches={before}->{after}, "
        f"animation={animation_before}->{animation_after}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Target RayTrophiPlayer pipe")
    parser.add_argument(
        "--require-skinned-motion", action="store_true",
        help="Require fresh skinned motion dispatches in an animated Player scene",
    )
    parser.add_argument("--character", help="Name of the playing skinned character")
    args = parser.parse_args()
    if args.require_skinned_motion and (not args.player or not args.character):
        parser.error("--require-skinned-motion requires --player and --character")
    ipc = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    original_tier = None
    original_frame = None
    original_motion = None
    original_upscale = None
    original_capture = None
    original_svgf = None
    camera_orbit_yaw = 0.0
    camera_orbit_pitch = 0.0
    try:
        if not args.player:
            original_frame = int(ipc.call("timeline.get_frame"))
        original_capture = ipc.call("viewport.status").get("capture_enabled")
        original_tier_status = ipc.call("viewport.get_presentation_status")
        require_fields(
            original_tier_status,
            ("requested_tier", "active_tier", "hardware_rt", "ray_query",
             "rayfusion_scene_as", "direct_rt_presenting", "direct_rt_frames",
             "direct_rt_readbacks"),
            "presentation status",
        )
        original_tier = original_tier_status["requested_tier"]
        original_motion = ipc.call("render.motion_stats")
        require_fields(original_motion, ("enabled", "halton_jitter", "devices"), "motion status")
        original_upscale = ipc.call("render.upscale_stats", synchronize=False)
        require_fields(
            original_upscale,
            ("mode", "quality", "sharpness", "rejection_reactive", "shading_history"),
            "upscale status",
        )

        # Direct Vulkan RT: a requested full tier is not acceptance.  The
        # active tier and resident RayFusion AS must both prove the path.
        if not original_tier_status["hardware_rt"]:
            print("SKIP direct RT: hardware RT is unavailable")
        else:
            full = ipc.call("viewport.set_presentation_tier", tier="full_vulkan_rt")
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if full["active_tier"] != "full_vulkan_rt" or full.get("direct_rt_presenting"):
                    break
                time.sleep(0.1)
                full = ipc.call("viewport.get_presentation_status")
            if full["active_tier"] != "full_vulkan_rt":
                print(
                    "SKIP direct RT: full_vulkan_rt fell back "
                    f"(active={full['active_tier']}, reason={full['fallback_reason']})"
                )
            elif not full.get("direct_rt_presenting", False):
                print("SKIP direct RT: full tier requested but direct GPU publish is inactive")
            else:
                frames_before = int(full["direct_rt_frames"])
                readbacks_before = int(full["direct_rt_readbacks"])
                if args.player:
                    ipc.call("camera.orbit", yaw=2.0, pitch=1.0)
                    camera_orbit_yaw += 2.0
                    camera_orbit_pitch += 1.0
                else:
                    ipc.call("timeline.set_frame", frame=original_frame + 1)
                deadline = time.monotonic() + 3.0
                direct_after = full
                while time.monotonic() < deadline:
                    direct_after = ipc.call("viewport.get_presentation_status")
                    if int(direct_after["direct_rt_frames"]) > frames_before:
                        break
                    time.sleep(0.1)
                assert int(direct_after["direct_rt_frames"]) > frames_before, direct_after
                assert int(direct_after["direct_rt_readbacks"]) == readbacks_before, direct_after
                ipc.call("viewport.capture", enabled=True)
                if not args.player:
                    ipc.call("viewport.render_frames", count=1)
                captured = ipc.call("viewport.get_presentation_status")
                deadline = time.monotonic() + 3.0
                while (int(captured["direct_rt_readbacks"]) <= readbacks_before and
                       time.monotonic() < deadline):
                    time.sleep(0.1)
                    captured = ipc.call("viewport.get_presentation_status")
                assert int(captured["direct_rt_readbacks"]) > readbacks_before, captured
                print(
                    "[PASS] direct RT published frames without implicit readback; "
                    f"capture readbacks={captured['direct_rt_readbacks'] - readbacks_before}"
                )
                ipc.call("viewport.capture", enabled=bool(original_capture))

                # Native AA is still the FSR path: it must publish through FSR
                # while keeping the direct RT image at full resolution.
                original_svgf = ipc.call(
                    "render.realtime_denoiser_stats", synchronize=False)["mode"]
                ipc.call("render.set_realtime_denoiser", mode="off")
                ipc.call("render.set_motion", enabled=True, halton_jitter=True)
                native_rt_before = ipc.call("render.upscale_stats", synchronize=False)
                ipc.call("render.set_upscale", mode="fsr", quality="native_aa",
                         shading_history=True)
                native_rt = None
                direct_status = None
                deadline = time.monotonic() + 3.0
                native_step = 0
                while time.monotonic() < deadline:
                    native_rt = ipc.call("render.upscale_stats", synchronize=False)
                    direct_status = ipc.call("viewport.get_presentation_status")
                    if (direct_status.get("direct_rt_fsr") and native_rt.get("active") and
                            native_rt.get("shading_history_active") and
                            abs(float(native_rt.get("effective_scale", 0.0)) - 1.0) <= 0.01 and
                            int(native_rt.get("dispatches", 0)) >
                            int(native_rt_before.get("dispatches", 0)) and
                            int(native_rt.get("render_w", 0)) ==
                            int(native_rt.get("display_w", 0)) and
                            int(native_rt.get("render_h", 0)) ==
                            int(native_rt.get("display_h", 0))):
                        break
                    if args.player:
                        yaw = 0.5 if native_step % 2 == 0 else -0.5
                        ipc.call("camera.orbit", yaw=yaw, pitch=0.0)
                        camera_orbit_yaw += yaw
                    else:
                        ipc.call("timeline.set_frame", frame=original_frame + 1 + native_step % 2)
                    native_step += 1
                    time.sleep(0.1)
                if native_rt and not native_rt["available"] and not native_rt["dll_loaded"]:
                    print(
                        "SKIP direct RT native AA: FSR SDK unavailable "
                        f"({native_rt.get('reason', 'unknown')})"
                    )
                else:
                    assert native_rt and native_rt.get("active"), native_rt
                    assert abs(float(native_rt["effective_scale"]) - 1.0) <= 0.01, native_rt
                    assert (int(native_rt["dispatches"]) >
                            int(native_rt_before.get("dispatches", 0))), native_rt
                    assert int(native_rt["render_w"]) == int(native_rt["display_w"]), native_rt
                    assert int(native_rt["render_h"]) == int(native_rt["display_h"]), native_rt
                    assert direct_status and direct_status.get("direct_rt_fsr"), direct_status
                    assert native_rt["active_quality"] == "native_aa", native_rt
                    assert native_rt["shading_history_active"], native_rt
                    assert native_rt["input_provider"] == "none", native_rt
                    print("[PASS] direct RT Native AA: full extent and raw shading-history mask")

                    ipc.call("render.set_upscale", shading_history=False)
                    deadline = time.monotonic() + 3.0
                    disabled = None
                    while time.monotonic() < deadline:
                        disabled = ipc.call("render.upscale_stats", synchronize=False)
                        if (disabled["active"] and not disabled["shading_history_active"] and
                                disabled["dispatches"] > native_rt["dispatches"]):
                            break
                        if args.player:
                            yaw = 0.5 if native_step % 2 == 0 else -0.5
                            ipc.call("camera.orbit", yaw=yaw, pitch=0.0)
                            camera_orbit_yaw += yaw
                        else:
                            ipc.call("timeline.set_frame",
                                     frame=original_frame + 1 + native_step % 2)
                        native_step += 1
                        time.sleep(0.1)
                    assert disabled and disabled["active"], disabled
                    assert not disabled["shading_history_active"], disabled
                    assert disabled["dispatches"] > native_rt["dispatches"], disabled
                    assert disabled["render_w"] == disabled["display_w"], disabled
                    assert disabled["render_h"] == disabled["display_h"], disabled
                    ipc.call("render.set_upscale", shading_history=True)

                # SVGF on the direct path: the flag is per-frame, so it only
                # proves the filter ran while frames are actually published.
                ipc.call("render.set_realtime_denoiser", mode="svgf")
                ipc.call("render.set_motion", enabled=True, halton_jitter=True)
                svgf = ipc.call("viewport.get_presentation_status")
                deadline = time.monotonic() + 4.0
                step = 0
                while not svgf.get("direct_rt_svgf") and time.monotonic() < deadline:
                    step += 1
                    if args.player:
                        yaw = 1.0 if step % 2 else -1.0
                        ipc.call("camera.orbit", yaw=yaw, pitch=0.0)
                        camera_orbit_yaw += yaw
                    else:
                        ipc.call("timeline.set_frame", frame=original_frame + 1 + step % 2)
                    time.sleep(0.15)
                    svgf = ipc.call("viewport.get_presentation_status")
                assert svgf.get("direct_rt_svgf"), svgf
                assert not ipc.call("render.upscale_stats",
                                    synchronize=False)["shading_history_active"]
                ipc.call("render.set_realtime_denoiser", mode=original_svgf)
                original_svgf = None
                print("[PASS] direct RT ran SVGF on a published frame")

        # RT motion AOV: check the actual RT device path and sampled contract;
        # do not infer motion quality or non-zero vectors from availability.
        ipc.call("render.set_motion", enabled=True, halton_jitter=True)
        motion = ipc.call("render.motion_stats")
        require_fields(motion, ("enabled", "devices"), "enabled motion status")
        rt_devices = [
            device for device in motion["devices"]
            if device.get("rt_available") and device.get("rt_enabled")
        ]
        if not rt_devices:
            print("SKIP RT motion: no device reports an enabled RT motion path")
        else:
            for device in rt_devices:
                require_fields(device, ("skinned_motion_dispatches",), "RT motion device")
            try:
                sampled = ipc.call("render.motion_stats", sample="rt")
            except RtIpcError as exc:
                print(f"SKIP RT motion: RT motion sample unavailable: {exc}")
            else:
                if not sampled.get("sampled", False):
                    print(
                        "SKIP RT motion: sample was not published "
                        f"(reason={sampled.get('sample_reason', 'unknown')})"
                    )
                else:
                    require_fields(
                        sampled,
                        ("mean_dx", "mean_dy", "mean_motion_px", "rejected_fraction"),
                        "RT motion sample",
                    )
                    dispatches = max(
                        int(device["skinned_motion_dispatches"]) for device in rt_devices
                    )
                    print(f"[PASS] RT motion AOV sample published (skinned dispatches={dispatches})")

        if args.require_skinned_motion:
            require_player_skinned_motion(ipc, args.character)

        # Raster FSR: force the hybrid presentation tier (whose raster path
        # owns FSR, including its explicit raster fallback), request FSR, then
        # wait for an actually active moving-frame upscale—not merely mode=fsr.
        raster = ipc.call("viewport.set_presentation_tier", tier="hybrid_rayfusion_rt")
        if raster["active_tier"] != "hybrid_rayfusion_rt":
            print(
                "SKIP raster FSR: hybrid tier did not activate "
                f"(active={raster['active_tier']}, reason={raster.get('fallback_reason', '')})"
            )
        else:
            require_fields(
                raster,
                ("raster_fsr_active", "raster_fsr_scale", "raster_fsr_dispatches"),
                "raster FSR status",
            )
            try:
                requested = ipc.call(
                    "render.set_upscale",
                    mode="fsr",
                    quality="balanced",
                    rejection_reactive=True,
                )
            except RtIpcError as exc:
                print(f"SKIP raster FSR: request refused: {exc}")
            else:
                assert requested["mode"] == "fsr", requested
                if args.player:
                    ipc.call("camera.orbit", yaw=2.0, pitch=1.0)
                    camera_orbit_yaw += 2.0
                    camera_orbit_pitch += 1.0
                else:
                    ipc.call("timeline.play")
                deadline = time.monotonic() + 2.0
                active = None
                while time.monotonic() < deadline:
                    active = ipc.call("viewport.get_presentation_status")
                    if active.get("raster_fsr_active"):
                        break
                    time.sleep(0.1)
                if not args.player:
                    ipc.call("timeline.pause")
                if not active or not active.get("raster_fsr_active"):
                    print(
                        "SKIP raster FSR: requested FSR remained inactive "
                        f"(scale={active.get('raster_fsr_scale') if active else None})"
                    )
                else:
                    assert float(active["raster_fsr_scale"]) > 0.0, active
                    assert int(active["raster_fsr_dispatches"]) > 0, active
                    print(
                        "[PASS] raster FSR active: "
                        f"scale={active['raster_fsr_scale']} "
                        f"dispatches={active['raster_fsr_dispatches']}"
                    )
                    # Native AA remains an FSR dispatch at display resolution.
                    native_before = int(active["raster_fsr_dispatches"])
                    ipc.call("render.set_upscale", mode="fsr", quality="native_aa")
                    if args.player:
                        ipc.call("camera.orbit", yaw=1.0, pitch=0.0)
                        camera_orbit_yaw += 1.0
                    else:
                        ipc.call("timeline.play")
                    deadline = time.monotonic() + 3.0
                    native = None
                    while time.monotonic() < deadline:
                        native = ipc.call("viewport.get_presentation_status")
                        scale = float(native.get("raster_fsr_scale", 0.0))
                        if (native.get("raster_fsr_active") and abs(scale - 1.0) <= 0.01 and
                                int(native["raster_fsr_dispatches"]) > native_before):
                            break
                        time.sleep(0.1)
                    if not args.player:
                        ipc.call("timeline.pause")
                    assert native and native.get("raster_fsr_active"), native
                    assert abs(float(native["raster_fsr_scale"]) - 1.0) <= 0.01, native
                    assert int(native["raster_fsr_dispatches"]) > native_before, native
                    print("[PASS] raster FSR native AA: full resolution (scale=1.000)")
                    # Reduced-scale raster FSR: every quality mode renders the
                    # scene at a per-axis ratio below 1 and upscales to the display.
                    expected_scales = (
                        ("balanced", 1.0 / 1.7),
                        ("quality", 1.0 / 1.5),
                        ("performance", 0.5),
                        ("ultra_performance", 1.0 / 3.0),
                    )
                    active = native
                    for quality, expected in expected_scales:
                        before = int(active["raster_fsr_dispatches"])
                        ipc.call("render.set_upscale", mode="fsr", quality=quality)
                        if args.player:
                            ipc.call("camera.orbit", yaw=1.0, pitch=0.0)
                            camera_orbit_yaw += 1.0
                        else:
                            ipc.call("timeline.play")
                        deadline = time.monotonic() + 3.0
                        status = None
                        while time.monotonic() < deadline:
                            status = ipc.call("viewport.get_presentation_status")
                            scale = float(status.get("raster_fsr_scale", 1.0))
                            if (status.get("raster_fsr_active") and
                                    abs(scale - expected) <= 0.01 and
                                    int(status["raster_fsr_dispatches"]) > before):
                                break
                            time.sleep(0.1)
                        if not args.player:
                            ipc.call("timeline.pause")
                        assert status and status.get("raster_fsr_active"), (quality, status)
                        scale = float(status["raster_fsr_scale"])
                        assert scale < 0.999, (
                            f"{quality}: raster FSR stayed at native scale "
                            f"(reason={status.get('raster_fsr_reason', '')})", status)
                        assert abs(scale - expected) <= 0.01, (quality, expected, status)
                        assert int(status["raster_fsr_dispatches"]) > before, (quality, status)
                        print(
                            f"[PASS] raster FSR {quality}: scale={scale:.3f} "
                            f"(expected {expected:.3f}) "
                            f"dispatches {before} -> {status['raster_fsr_dispatches']}"
                        )
                        active = status
        return 0
    finally:
        if original_svgf is not None:
            try:
                ipc.call("render.set_realtime_denoiser", mode=original_svgf)
            except RtIpcError as exc:
                print(f"[WARN] could not restore realtime denoiser: {exc}", file=sys.stderr)
        if not args.player:
            try:
                ipc.call("timeline.pause")
            except RtIpcError:
                pass
        if original_frame is not None:
            try:
                ipc.call("timeline.set_frame", frame=original_frame)
            except RtIpcError:
                pass
        if args.player and (camera_orbit_yaw or camera_orbit_pitch):
            try:
                ipc.call("camera.orbit", yaw=-camera_orbit_yaw, pitch=-camera_orbit_pitch)
            except RtIpcError as exc:
                print(f"[WARN] could not restore Player camera orbit: {exc}", file=sys.stderr)
        if original_capture is not None:
            try:
                ipc.call("viewport.capture", enabled=bool(original_capture))
            except RtIpcError as exc:
                print(f"[WARN] could not restore capture setting: {exc}", file=sys.stderr)
        if original_upscale is not None:
            try:
                ipc.call(
                    "render.set_upscale",
                    mode=original_upscale["mode"],
                    quality=original_upscale["quality"],
                    sharpness=original_upscale["sharpness"],
                    rejection_reactive=bool(original_upscale["rejection_reactive"]),
                    shading_history=bool(original_upscale["shading_history"]),
                )
            except RtIpcError as exc:
                print(f"[WARN] could not restore upscale settings: {exc}", file=sys.stderr)
        if original_motion is not None:
            try:
                ipc.call(
                    "render.set_motion",
                    enabled=bool(original_motion["enabled"]),
                    halton_jitter=bool(original_motion["halton_jitter"]),
                )
            except RtIpcError as exc:
                print(f"[WARN] could not restore motion settings: {exc}", file=sys.stderr)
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
