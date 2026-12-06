"""Webcam or video file -> MediaPipe multi-pose -> room joints -> external Player IPC.

Frames stay in memory. No preview, image encoding, recording or landmark logs.
Only aggregate timing/error counts may be written to --metrics or --session-report.
"""
import argparse
import json
import math
from pathlib import Path
import time
import sys
import threading

try:
    from .calibration import GroundCalibration, RoomPlacement
    from . import session_report
    from .schema import validate_pose
    from .tracking import PersonTracker
    from .transport import PIPE, connect, summary_ms, wait_frame
    from .video_card import VideoCardPublisher, cutout, mask_input, upright
except ImportError:
    from calibration import GroundCalibration, RoomPlacement
    import session_report
    from schema import validate_pose
    from tracking import PersonTracker
    from transport import PIPE, connect, summary_ms, wait_frame
    from video_card import VideoCardPublisher, cutout, mask_input, upright

LANDMARKS = {"head": 0, "l_shoulder": 11, "r_shoulder": 12,
             "l_elbow": 13, "r_elbow": 14, "l_wrist": 15, "r_wrist": 16,
             "l_hip": 23, "r_hip": 24, "l_knee": 25, "r_knee": 26,
             "l_ankle": 27, "r_ankle": 28}


def confidence(point):
    return max(0.0, min(1.0, float(min(point.visibility, point.presence))))


def convert_pose(image_points, world_points, calibration, min_confidence=0.5, placement=None,
                 why=None, tiers=None):
    """Ground feet anchor + metric hip-relative MP skeleton.

    Limb directions come from the homography (camera_axes), not a hand-entered yaw. When a
    pose is refused and `why` is a list, the reason is appended: "no_legs" or "outside".
    When a pose is accepted and `tiers` is a list, its floor anchor is appended: "ankle",
    "knee" or "hip" (knee/hip are body-proportion guesses; a child's differ from an adult's).

    Homography is valid on the floor only. Do not project hands through it.
    Falls back to knees or hips when ankles are occluded or out of frame.
    """
    if len(image_points) != 33 or len(world_points) != 33:
        return None

    def in_frame(index):
        pt = image_points[index]
        if confidence(pt) < min_confidence:
            return False
        u_pt = pt.x * calibration.width
        v_pt = pt.y * calibration.height
        return 0 <= u_pt < calibration.width and 0 <= v_pt < calibration.height

    feet = [i for i in (27, 28) if in_frame(i)]
    if feet:
        anchor_tier = "ankle"
        u = sum(image_points[i].x for i in feet) / len(feet) * calibration.width
        v = sum(image_points[i].y for i in feet) / len(feet) * calibration.height
        anchor = [sum(getattr(world_points[i], axis) for i in feet) / len(feet)
                  for axis in ("x", "y", "z")]
    else:
        knees = [i for i in (25, 26) if in_frame(i)]
        hips = [] if knees else [i for i in (23, 24) if in_frame(i)]
        if knees:
            anchors = knees
            anchor_tier = "knee"
        elif hips:
            anchors = hips
            anchor_tier = "hip"
        else:
            if why is not None:
                why.append("no_legs")
            return None

        u_anchor = sum(image_points[i].x for i in anchors) / len(anchors) * calibration.width
        v_anchor = sum(image_points[i].y for i in anchors) / len(anchors) * calibration.height

        shoulders = [i for i in (11, 12) if confidence(image_points[i]) >= min_confidence]
        hips_conf = [i for i in (23, 24) if confidence(image_points[i]) >= min_confidence]
        v_sh = (sum(image_points[i].y for i in shoulders) / len(shoulders) * calibration.height
                if shoulders else None)
        v_hp = (sum(image_points[i].y for i in hips_conf) / len(hips_conf) * calibration.height
                if hips_conf else None)

        delta_v = None
        if v_sh is not None and v_hp is not None and v_hp - v_sh > 1e-3:
            torso_px = v_hp - v_sh
            delta_v = (0.85 if anchor_tier == "knee" else 1.6) * torso_px
        elif anchor_tier == "knee" and v_sh is not None and v_anchor - v_sh > 1e-3:
            delta_v = 0.5 * (v_anchor - v_sh)
        elif anchor_tier == "knee" and v_hp is not None and v_anchor - v_hp > 1e-3:
            delta_v = 1.05 * (v_anchor - v_hp)
        if delta_v is None:
            if why is not None:
                why.append("no_legs")
            return None

        u = max(0.0, min(float(calibration.width - 1), u_anchor))
        v = max(0.0, min(float(calibration.height - 1), v_anchor + delta_v))

        ax = sum(world_points[i].x for i in anchors) / len(anchors)
        ay = sum(world_points[i].y for i in anchors) / len(anchors)
        az = sum(world_points[i].z for i in anchors) / len(anchors)
        fallback_offset = 0.45 if anchor_tier == "knee" else 0.85
        world_ankles = [
            i for i in (27, 28)
            if confidence(world_points[i]) >= min_confidence and math.isfinite(world_points[i].y)
        ]
        if world_ankles:
            ankle_y = sum(world_points[i].y for i in world_ankles) / len(world_ankles)
            floor_y = ankle_y if ankle_y > ay + 0.1 else ay + fallback_offset
        else:
            floor_y = ay + fallback_offset
        anchor = [ax, floor_y, az]

    try:
        x, z = calibration.project(u, v)
    except ValueError:
        if why is not None:
            why.append("outside")
        return None
    if not calibration.contains(x, z):
        if why is not None:
            why.append("outside")
        return None
    (rx, rz), (ax, az) = calibration.camera_axes(u, v)
    if placement is None:
        place_point = lambda px, pz: (px, pz)
        place_vector = lambda vx, vz: (vx, vz)
    else:
        place_point, place_vector = placement.point, placement.vector
    foot_x, foot_z = place_point(x, z)
    joints = {}
    for name, index in LANDMARKS.items():
        point = world_points[index]
        # MediaPipe world: x right, y down, z away from the camera. Pitch/roll (advanced
        # calibration) straighten it; the floor axes then come from the homography.
        right, up, away = calibration.rotate(point.x-anchor[0], -(point.y-anchor[1]),
                                             point.z-anchor[2])
        dx, dz = place_vector(right*rx + away*ax, right*rz + away*az)
        joints[name] = [foot_x + dx, up, foot_z + dz,
                        min(confidence(point), confidence(image_points[index]))]
    for name, left, right in (("neck", "l_shoulder", "r_shoulder"),
                              ("pelvis", "l_hip", "r_hip")):
        joints[name] = [(joints[left][i] + joints[right][i])/2 for i in range(3)] + [
            min(joints[left][3], joints[right][3])]
    if not all(math.isfinite(value) for joint in joints.values() for value in joint):
        return None
    if any(abs(value) > 10000 for joint in joints.values() for value in joint[:3]):
        return None
    anchor_conf = max(joints[f"{s}_{anchor_tier}"][3] for s in ("l", "r"))
    if tiers is not None:
        tiers.append(anchor_tier)
    return {"id": 0, "confidence": min(joints["pelvis"][3], anchor_conf),
            "joints": joints}


def copy_counts(counts):
    return {key: (dict(value) if isinstance(value, dict) else
                  list(value) if isinstance(value, list) else value)
            for key, value in counts.items()}


def should_send_pose_packet(persons, t, last_sent_empty, last_empty_t, empty_interval=0.25):
    if persons:
        return True
    if not last_sent_empty or last_empty_t is None:
        return True
    return (t - last_empty_t) >= empty_interval


class BridgeError(RuntimeError):
    """A failure whose text this module wrote itself, so it is safe to show the operator."""


def describe_error(exc):
    if isinstance(exc, BridgeError):
        return str(exc)
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is not None:
        origin = Path(tb.tb_frame.f_code.co_filename).resolve()
        if origin.parent == Path(__file__).resolve().parent:
            return f"{type(exc).__name__}: {exc} ({origin.name}:{tb.tb_lineno})"
    return type(exc).__name__


def run(args):
    """CLI contract: process exit code (1 on failure)."""
    return int(run_report(args)["status"] == "FAIL")


def run_report(args):
    """Library contract: the report dict (status, errors, counts, timing)."""
    stop = threading.Event()
    if getattr(args, "stop_stdin", False):
        def read_stop():
            sys.stdin.readline()
            stop.set()
    # Optional packages are loaded here so core tests need no camera/ML install.
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    calibration = GroundCalibration.load(args.calibration)
    placement_config = getattr(args, "room_placement", None)
    placement = (None if placement_config is None else
                 RoomPlacement(calibration.room_center, placement_config["center"],
                               placement_config["yaw_degrees"],
                               placement_config.get("mirror", False),
                               placement_config.get("step_scale", 1.0)))
    tracker = PersonTracker()
    capture = None
    landmarker = None
    ipc = None
    publisher = None
    pose_sent = False
    video_card = getattr(args, "video_card", False)
    # Bounded timing samples; never retain frames or skeletons across iterations.
    timing = {key: [] for key in ("capture", "inference", "mapping_tracking", "rpc", "total")}
    counts = {"frames": 0, "frames_with_pose": 0, "accepted_poses": 0,
              "rejected_poses": 0, "over_budget_frames": 0}
    # Field diagnostics: why poses were refused, which floor anchor accepted ones used,
    # and how many people each frame held (index = people, value = frames).
    counts.update(rejected_by_reason={"no_legs": 0, "outside": 0, "other": 0},
                  anchor_tiers={"ankle": 0, "knee": 0, "hip": 0},
                  people_histogram=[0] * 11)
    if video_card:
        counts.update(card_frames=0, card_publish_drops=0)
    opened = time.perf_counter()
    session_file = getattr(args, "session_report", None)
    session_meta = dict(getattr(args, "session_meta", None) or {})
    session_meta.update(started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                        calibration=session_report.calibration_summary(args.calibration),
                        people_limit=args.people, confidence=args.confidence)
    last_session_write = opened
    replay = args.video is not None
    report = {"status": "RUNNING", "image_storage": "none",
              "source": "video" if replay else "camera",
              "ipc_enabled": not args.offline,
              "latency_scope": ("capture.read through pose validation/RPC (when enabled); "
                                "excludes source buffering/render"),
              "errors": []}

    def session_snapshot(final):
        data = dict(report)
        data.update(copy_counts(counts))
        data["timing_last_10000_frames"] = {key: summary_ms(value)
                                            for key, value in timing.items()}
        duration = time.perf_counter() - opened
        data["tracker"] = tracker.stats()
        data["session"] = dict(session_meta, duration_s=round(duration, 1), final=final,
                               processed_fps=round(counts["frames"] / duration, 2)
                               if duration > 0 else 0.0)
        return data

    try:
        capture = (cv2.VideoCapture(str(args.video)) if replay else
                   cv2.VideoCapture(args.camera, getattr(args, "camera_backend", cv2.CAP_ANY)))
        if not capture.isOpened():
            raise BridgeError("video could not be opened" if replay else
                                  "camera could not be opened (busy, disconnected or permission denied)")
        fps = capture.get(cv2.CAP_PROP_FPS) if replay else getattr(args, "camera_fps", 30.0)
        if not math.isfinite(fps) or fps <= 0:
            raise BridgeError("video must declare a positive frame rate")
        report["target_fps"] = fps
        if not replay:
            # The device mode is the camera's own (unrotated) size; the calibration holds the
            # upright one.
            native = getattr(args, "camera_size", None) or (calibration.width, calibration.height)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, native[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, native[1])
            capture.set(cv2.CAP_PROP_FPS, fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # best effort; backend may ignore
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(args.model)),
            running_mode=vision.RunningMode.VIDEO, num_poses=args.people,
            min_pose_detection_confidence=args.confidence,
            min_pose_presence_confidence=args.confidence,
            min_tracking_confidence=args.confidence, output_segmentation_masks=video_card)
        landmarker = vision.PoseLandmarker.create_from_options(options)
        if not args.offline:
            ipc = connect(args.pipe)
            if video_card:
                if ipc.call("player.display").get("video_card") is not True:
                    raise BridgeError("enable video_card on Player before streaming")
                publisher = VideoCardPublisher(synthetic_depth=getattr(args, "synthetic_depth", None))
        if getattr(args, "stop_stdin", False):
            print(json.dumps({"event": "ready"}), flush=True)
            threading.Thread(target=read_stop, daemon=True).start()
        start = time.perf_counter()
        previous_ms = -1
        previous_t = None
        last_sent_empty = False
        last_empty_t = None
        while not stop.is_set() and not getattr(args, "stop_requested", lambda: False)():
            source_time = counts["frames"] / fps if replay else time.perf_counter() - start
            if args.seconds and source_time >= args.seconds:
                break
            if replay:
                if not args.offline:
                    stop.wait(max(0.0, start + source_time - time.perf_counter()))
                    if stop.is_set():
                        break
            else:
                wait_frame(start, counts["frames"], hz=fps)
            begin = time.perf_counter()
            ok, frame = capture.read()
            captured = time.perf_counter()
            if not ok:
                if replay and counts["frames"]:
                    break
                raise BridgeError("camera frame unavailable; reconnect/restart bridge")
            frame = upright(frame, getattr(args, "rotation", 0), cv2)
            if frame.shape[1] != calibration.width or frame.shape[0] != calibration.height:
                raise BridgeError(
                    f"camera delivered {frame.shape[1]}x{frame.shape[0]} but calibration is "
                    f"{calibration.width}x{calibration.height}; choose that mode or recalibrate")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_time = source_time if replay else captured - start
            timestamp = max(previous_ms + 1, int(frame_time * 1000))
            previous_ms = timestamp
            model_rgb = mask_input(rgb, cv2) if video_card else rgb
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=model_rgb), timestamp)
            inferred = time.perf_counter()
            persons = []
            card = None
            reasons = []
            tiers = []
            for image_points, world_points in zip(result.pose_landmarks,
                                                   result.pose_world_landmarks):
                person = convert_pose(image_points, world_points, calibration, args.confidence,
                                      placement, reasons, tiers)
                if person is None:
                    counts["rejected_poses"] += 1
                else:
                    persons.append(person)
                    if video_card and result.segmentation_masks:
                        card = cutout(rgb, result.segmentation_masks[0].numpy_view(),
                                      image_points, person, confidence, cv2, np)
                        if card is not None and placement is not None and placement.mirror:
                            # One mirror for everything: positions are reflected, so is the cutout.
                            card = (np.ascontiguousarray(card[0][:, ::-1]),) + tuple(card[1:])
            t = timestamp/1000
            tracker.update_poses(persons, t)
            packet = validate_pose({"t": t, "persons": persons}, previous_t)
            previous_t = t
            mapped = time.perf_counter()
            if ipc is not None and should_send_pose_packet(
                    persons, t, last_sent_empty, last_empty_t):
                pose_sent = True
                ipc.call("input.set_body_poses", **packet)
                if persons:
                    last_sent_empty = False
                else:
                    last_sent_empty = True
                    last_empty_t = t
            if video_card:
                counts["card_frames"] += card is not None
                if publisher is not None:
                    counts["card_publish_drops"] += not publisher.publish(card)
            end = time.perf_counter()
            values = (captured-begin, inferred-captured, mapped-inferred, end-mapped, end-begin)
            for key, value in zip(timing, values):
                timing[key].append(value*1000)
                if len(timing[key]) > 10000:
                    del timing[key][0]
            callback = getattr(args, "on_operator_frame", None)
            if callback is not None:
                callback(frame, len(persons), len(reasons), reasons.count("outside"))
            counts["frames"] += 1
            counts["frames_with_pose"] += bool(persons)
            counts["accepted_poses"] += len(persons)
            for reason in reasons:
                key = reason if reason in counts["rejected_by_reason"] else "other"
                counts["rejected_by_reason"][key] += 1
            for tier in tiers:
                counts["anchor_tiers"][tier] += 1
            counts["people_histogram"][min(10, len(persons))] += 1
            if session_file is not None and end - last_session_write >= 30.0:
                # Periodic: a Player crash or power cut still leaves the last 30 s.
                last_session_write = end
                session_report.write(session_file, session_snapshot(False))
            if (getattr(args, "stop_stdin", False) and persons and
                    (not video_card or card is not None) and not report.get("first_pose_ready")):
                report["first_pose_ready"] = True
                print(json.dumps({"event": "first_pose"}), flush=True)
            counts["over_budget_frames"] += end - begin > 1 / fps
            del frame, rgb, model_rgb, result, packet, persons, card
        report["status"] = "STOPPED"
    except KeyboardInterrupt:
        report["status"] = "STOPPED"
    except Exception as exc:
        report["status"] = "FAIL"
        # Error text can originate in camera/ML native code: do not persist it.
        # Only messages this package wrote are passed through (BridgeError, or an
        # exception raised from one of our own files, e.g. schema/calibration).
        report["errors"].append(describe_error(exc))
    finally:
        if publisher is not None:
            try:
                publisher.close()
            except OSError as exc:
                report["errors"].append("video cleanup: " + type(exc).__name__)
                report["status"] = "FAIL"
        if ipc is not None:
            try:
                if pose_sent:
                    ipc.call("input.clear_body_poses")
            except Exception as exc:
                report["errors"].append("cleanup: " + type(exc).__name__)
                report["status"] = "FAIL"
            ipc.close()
        if landmarker is not None:
            landmarker.close()
        if capture is not None:
            capture.release()
        if session_file is not None:
            report["session_report_written"] = session_report.write(
                session_file, session_snapshot(True))
        report.update(counts)
        report["timing_last_10000_frames"] = {key: summary_ms(value) for key, value in timing.items()}
        if args.metrics:
            args.metrics.parent.mkdir(parents=True, exist_ok=True)
            args.metrics.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--video", type=Path, help="Replay a local constant-frame-rate video")
    parser.add_argument("--offline", action="store_true",
                        help="Analyze a video without connecting to Player")
    parser.add_argument("--stop-stdin", action="store_true",
                        help="Game owner protocol: ready on stdout, stop on stdin line/EOF")
    parser.add_argument("--video-card", action="store_true",
                        help="Prepare a single-person RGBA cutout; publish it when online")
    parser.add_argument("--synthetic-depth", type=float,
                        help="Vulkan test: per-pixel offset in metres along view forward; requires --video-card")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--people", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--room-center", type=float, nargs=2, metavar=("X", "Z"),
                        help="place the calibrated floor centre at scene X/Z (default: raw room metres)")
    parser.add_argument("--room-yaw", type=float, default=0.0,
                        help="floor rotation about scene +Y in degrees (with --room-center)")
    parser.add_argument("--room-mirror", action="store_true",
                        help="mirror the floor left/right (with --room-center)")
    parser.add_argument("--step-scale", type=float, default=1.0,
                        help="foot-position stretch 1..2 around the room centre (with --room-center)")
    parser.add_argument("--seconds", type=float, default=0,
                        help="0: play to end of video or capture until Ctrl+C")
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--session-report", type=Path,
                        help="aggregate field report (no images/landmarks), rewritten every 30 s")
    parser.add_argument("--pipe", default=PIPE)
    args = parser.parse_args()
    if args.offline and args.video is None:
        parser.error("--offline requires --video")
    if args.video_card and args.people != 1:
        parser.error("--video-card requires --people 1")
    if args.synthetic_depth is not None and (not args.video_card or
            not math.isfinite(args.synthetic_depth) or abs(args.synthetic_depth) > 20):
        parser.error("--synthetic-depth requires --video-card and a finite offset in [-20,20]")
    if not math.isfinite(args.seconds) or args.seconds < 0 or not 0 < args.confidence <= 1:
        parser.error("seconds must be finite >=0; confidence must be in (0,1]")
    args.room_placement = (None if args.room_center is None else
                           {"center": args.room_center, "yaw_degrees": args.room_yaw,
                            "mirror": args.room_mirror, "step_scale": args.step_scale})
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
