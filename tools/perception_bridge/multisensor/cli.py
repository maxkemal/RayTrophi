"""Unified cross-platform CLI for the multi-sensor perception subsystem."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import signal
import sys
import threading
import time
from typing import Any

import numpy as np

if not __package__:
    _BRIDGE_DIR = str(Path(__file__).resolve().parents[1])
    if _BRIDGE_DIR not in sys.path:
        sys.path.insert(0, _BRIDGE_DIR)
    import multisensor  # noqa: F401

    __package__ = "multisensor"

from .backends import (
    MediaPipePoseEstimator,
    create_adapter,
    probe_available_backends,
)
from .calibration_rig import calibrate_rig_from_observations
from .fusion import FusionConfig, FusionPipeline, TimeSyncBuffer
from .net_transport import LocalPlayerRelay, PerceptionClient, PerceptionServer, enable_player_cards
from .node_manager import PerceptionNodeManager
from .privacy import require_private_host
from .protocol import CardBatch
from .rig_schema import VALID_KINDS, RoomBounds, RoomRig
from .sensor_adapter import SensorAdapter, StreamConfig
from .synthetic import SyntheticRigProducer, default_kiosk_rig
from .tracked_cards import HeroSample, synthetic_card, tracked_cards
from .web_ui import PerceptionWebUI

_DEFAULT_PIPE = r"\\.\pipe\RayTrophiPlayer"


def _parse_kinds(kinds_arg: str, camera_count: int) -> list[str]:
    parts = [part.strip().lower() for part in kinds_arg.split(",") if part.strip()]
    if not parts:
        raise ValueError("kinds must not be empty")
    if len(parts) == 1:
        resolved = parts * camera_count
    elif len(parts) == camera_count:
        resolved = parts
    else:
        raise ValueError(
            f"kinds count ({len(parts)}) must be 1 or match camera_count ({camera_count})"
        )
    for kind in resolved:
        if kind not in VALID_KINDS:
            raise ValueError(f"invalid camera kind {kind!r}; expected one of {VALID_KINDS}")
    return resolved


def _parse_drivers(driver_arg: str, camera_count: int) -> list[str]:
    parts = [part.strip().lower() for part in driver_arg.split(",") if part.strip()]
    if not parts:
        raise ValueError("driver must not be empty")
    if len(parts) == 1:
        return parts * camera_count
    if len(parts) == camera_count:
        return parts
    raise ValueError(
        f"driver count ({len(parts)}) must be 1 or match enabled camera count ({camera_count})"
    )


def _coerce_source(token: str, driver: str) -> Any:
    if driver == "realsense":
        if token.lower() in ("", "none", "auto", "0"):
            return None
        return token
    if driver == "orbbec":
        try:
            idx = int(token)
        except ValueError as exc:
            raise ValueError(
                f"orbbec source must be a non-negative device index, got {token!r}"
            ) from exc
        if idx < 0:
            raise ValueError(f"orbbec source must be >= 0, got {idx}")
        return idx
    if driver == "opencv":
        if token.lstrip("-").isdigit():
            return int(token)
        return token
    if token.lstrip("-").isdigit():
        return int(token)
    return token


def _parse_sources(sources_arg: str, drivers: list[str]) -> list[Any]:
    tokens = [part.strip() for part in sources_arg.split(",")]
    count = len(drivers)
    if len(tokens) == 1:
        tok = tokens[0]
        if count == 1:
            return [_coerce_source(tok, drivers[0])]
        if tok == "0":
            resolved: list[Any] = []
            for idx, drv in enumerate(drivers):
                if drv in ("opencv", "orbbec"):
                    resolved.append(idx)
                elif drv == "realsense":
                    resolved.append(None)
                else:
                    resolved.append(0)
            return resolved
        return [_coerce_source(tok, drv) for drv in drivers]
    if len(tokens) == count:
        return [_coerce_source(tok, drv) for tok, drv in zip(tokens, drivers)]
    raise ValueError(
        f"sources count ({len(tokens)}) must be 1 or match enabled camera count ({count})"
    )


def _encode_jpeg(rgb: np.ndarray) -> bytes | None:
    import cv2

    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return None
    return buf.tobytes()


def _cmd_probe(_args: argparse.Namespace) -> int:
    payload = {
        "platform": platform.platform() or f"{platform.system()}-{platform.machine()}",
        "python": platform.python_version(),
        "backends": probe_available_backends(),
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    if bool(args.init_default) == (args.input is not None):
        print(
            "error: specify exactly one of --init-default or --input",
            file=sys.stderr,
        )
        return 2

    output_path = Path(args.output)
    if args.init_default:
        try:
            kinds = _parse_kinds(args.kinds, args.cameras)
            rig = default_kiosk_rig(camera_count=args.cameras, kinds=kinds)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rig.save_json(output_path)
        summary = {
            "hero_camera_id": rig.hero_camera_id,
            "cameras": [
                {
                    "camera_id": cam.camera_id,
                    "kind": cam.kind,
                    "enabled": cam.enabled,
                    "center_room": [float(v) for v in cam.camera_center_room().tolist()],
                }
                for cam in rig.cameras
            ],
            "output": str(output_path),
        }
        print(json.dumps(summary, indent=2))
        return 0

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"error: calibration input file not found: {input_path}", file=sys.stderr)
        return 2

    try:
        data = json.loads(input_path.read_text(encoding="utf-8"))
        hero_camera_id = data["hero_camera_id"]
        room_bounds = RoomBounds.from_dict(data["room_bounds"])
        camera_specs = data["cameras"]
        raw_corr = data["correspondences"]
        correspondences_by_cam = {
            cam_id: (
                np.asarray(vals["points_room_3d"], dtype=np.float64),
                np.asarray(vals["pixels_2d"], dtype=np.float64),
            )
            for cam_id, vals in raw_corr.items()
        }
        rig, rmse_by_cam = calibrate_rig_from_observations(
            camera_specs=camera_specs,
            correspondences_by_cam=correspondences_by_cam,
            hero_camera_id=hero_camera_id,
            room_bounds=room_bounds,
        )
    except Exception as exc:
        print(f"error: calibration failed: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rig.save_json(output_path)
    summary = {
        "hero_camera_id": rig.hero_camera_id,
        "rmse_by_cam": {cam_id: float(val) for cam_id, val in rmse_by_cam.items()},
        "camera_centers": {
            cam.camera_id: [float(v) for v in cam.camera_center_room().tolist()]
            for cam in rig.cameras
        },
        "output": str(output_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_server(args: argparse.Namespace) -> int:
    if args.fps <= 0.0:
        print("error: --fps must be > 0", file=sys.stderr)
        return 2
    if args.max_frames < 0:
        print("error: --max-frames must be >= 0", file=sys.stderr)
        return 2
    if args.sync_window_ms < 0.0:
        print("error: --sync-window-ms must be >= 0", file=sys.stderr)
        return 2

    rig_path: Path | None = None
    try:
        if args.rig:
            rig_path = Path(args.rig)
            rig = RoomRig.load_json(rig_path)
        elif args.synthetic:
            kinds = _parse_kinds(args.kinds, args.cameras)
            rig = default_kiosk_rig(camera_count=args.cameras, kinds=kinds)
        else:
            print("error: --rig is required unless --synthetic is set", file=sys.stderr)
            return 2
    except Exception as exc:
        print(f"error: failed to load or build rig: {exc}", file=sys.stderr)
        return 2

    adapters: list[SensorAdapter] = []
    estimator: MediaPipePoseEstimator | None = None
    if not args.synthetic:
        if not args.model.strip():
            print("error: --model is required in live hardware mode", file=sys.stderr)
            return 2
        model_path = Path(args.model)
        if not model_path.is_file():
            print(f"error: pose model file not found: {model_path}", file=sys.stderr)
            return 2

        enabled_entries = rig.enabled_cameras()
        if not enabled_entries:
            print("error: rig has no enabled cameras", file=sys.stderr)
            return 2
        try:
            drivers = _parse_drivers(args.driver, len(enabled_entries))
            sources = _parse_sources(args.sources, drivers)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        fps_int = max(1, int(round(args.fps)))
        for entry, drv, src in zip(enabled_entries, drivers, sources):
            try:
                adapters.append(create_adapter(entry, drv, source=src, fps=fps_int))
            except Exception as exc:
                print(
                    f"error: failed to create adapter for {entry.camera_id} ({drv}): {exc}",
                    file=sys.stderr,
                )
                return 1
        estimator = MediaPipePoseEstimator(str(model_path), output_masks=True)

    rig_lock = threading.Lock()
    preview_lock = threading.Lock()
    latest_rgb: dict[str, np.ndarray] = {}
    state: dict[str, Any] = {
        "rig": rig,
        "mode": "synthetic" if args.synthetic else "live",
        "frames": 0,
        "poses_published": 0,
        "cards_published": 0,
    }

    def _on_rig_updated(new_rig: RoomRig) -> None:
        with rig_lock:
            state["rig"] = new_rig

    def _get_preview_jpeg(camera_id: str) -> bytes | None:
        with preview_lock:
            rgb = latest_rgb.get(camera_id)
        if rgb is None:
            return None
        return _encode_jpeg(rgb)

    def _get_extra_status() -> dict[str, Any]:
        with rig_lock:
            return {
                "mode": state["mode"],
                "frames": state["frames"],
                "poses_published": state["poses_published"],
                "cards_published": state["cards_published"],
            }

    web_host = args.web_host if args.web_host else args.host
    try:
        validated_host = require_private_host(
            args.host,
            allow_bind_all=True,
            label="server host",
        )
        validated_web_host = require_private_host(
            web_host,
            allow_bind_all=True,
            label="web_ui host",
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    server = PerceptionServer(
        rig,
        host=validated_host,
        control_port=args.control_port,
        card_port=args.card_port,
        supports_card_batches=True,
    )
    web_ui: PerceptionWebUI | None = None

    try:
        server.start()
        if not args.no_web:
            web_ui = PerceptionWebUI(
                rig,
                server=server,
                rig_path=rig_path,
                host=validated_web_host,
                port=args.web_port,
                get_extra_status=_get_extra_status,
                get_preview_jpeg=_get_preview_jpeg,
                on_rig_updated=_on_rig_updated,
            )
            web_ui.start()

        if args.print_ports:
            print(
                json.dumps(
                    {
                        "control_port": server.control_port,
                        "card_port": server.card_port,
                        "web_url": web_ui.url if web_ui is not None else None,
                    }
                ),
                flush=True,
            )

        frame_period = 1.0 / args.fps
        pipeline = FusionPipeline(rig, FusionConfig(sync_window_ms=args.sync_window_ms))
        card_seq = 0
        last_card_time = 0.0

        if args.synthetic:
            producer = SyntheticRigProducer(rig, child_count=args.children)
            frame_idx = 0
            while args.max_frames == 0 or frame_idx < args.max_frames:
                tick_start = time.perf_counter()
                with rig_lock:
                    current_rig = state["rig"]
                producer.rig = current_rig
                pipeline.rig = current_rig

                _, observations = producer.step(frame_idx)
                pose = pipeline.fuse(observations)
                if server.publish_pose(pose):
                    state["poses_published"] += 1

                stream_cfg = server.stream_config()
                if server.has_card_subscriber():
                    now = time.perf_counter()
                    if now - last_card_time >= (1.0 / max(1, stream_cfg.card_fps)):
                        hero = next(
                            (obs for obs in observations if obs.camera_id == current_rig.hero_camera_id),
                            None,
                        )
                        cards = tracked_cards(
                            pipeline, pose, hero,
                            lambda person, _local_id: synthetic_card(person, card_seq + 1),
                            first_only=not server.card_batches_requested(),
                        )
                        if server.publish_card_batch(CardBatch(card_seq + 1, cards)):
                            card_seq += 1
                            state["cards_published"] += len(cards)
                        last_card_time = now

                frame_idx += 1
                state["frames"] = frame_idx
                remaining = frame_period - (time.perf_counter() - tick_start)
                if remaining > 0.0:
                    time.sleep(remaining)
        else:
            assert estimator is not None
            for adapter in adapters:
                adapter.open()
            sync_buffer = TimeSyncBuffer(sync_window_ms=args.sync_window_ms)
            frame_idx = 0
            while args.max_frames == 0 or frame_idx < args.max_frames:
                tick_start = time.perf_counter()
                with rig_lock:
                    current_rig = state["rig"]
                pipeline.rig = current_rig
                hero_id = current_rig.hero_camera_id
                stream_cfg = server.stream_config()
                player_subscribed = server.has_card_subscriber()

                hero_sample: HeroSample | None = None
                frames = []
                for adapter in adapters:
                    frame = adapter.read()
                    if frame is not None:
                        frames.append(frame)
                for frame in frames:
                    if frame.rgb is not None:
                        with preview_lock:
                            latest_rgb[frame.camera_id] = frame.rgb
                    obs = estimator.estimate(frame)
                    sync_buffer.push(obs)
                    if player_subscribed and frame.camera_id == hero_id:
                        hero_sample = HeroSample(frame, obs, estimator.last_masks)

                if frames:
                    synced_obs = sync_buffer.collect()
                    if synced_obs:
                        pose = pipeline.fuse(synced_obs)
                        if server.publish_pose(pose):
                            state["poses_published"] += 1
                        if player_subscribed:
                            now = time.perf_counter()
                            if now - last_card_time >= (1.0 / max(1, stream_cfg.card_fps)):
                                multi = server.card_batches_requested()
                                cards = hero_sample.cards(
                                    pipeline, pose, card_seq + 1, min(stream_cfg.card_max_side, 640),
                                    first_only=not multi, include_depth=not multi,
                                ) if hero_sample else []
                                if server.publish_card_batch(CardBatch(card_seq + 1, cards)):
                                    card_seq += 1
                                    state["cards_published"] += len(cards)
                                last_card_time = now

                frame_idx += 1
                state["frames"] = frame_idx
                remaining = frame_period - (time.perf_counter() - tick_start)
                if remaining > 0.0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        for adapter in adapters:
            try:
                adapter.close()
            except Exception:
                pass
        if web_ui is not None:
            try:
                web_ui.stop()
            except Exception:
                pass
        try:
            server.stop()
        except Exception:
            pass

    return 0


def _cmd_relay(args: argparse.Namespace) -> int:
    if args.duration < 0.0:
        print("error: --duration must be >= 0", file=sys.stderr)
        return 2

    try:
        validated_server_host = require_private_host(
            args.server_host,
            allow_bind_all=False,
            label="server_host",
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    initial_streams = StreamConfig(want_skeleton=True, want_card=bool(args.want_card))
    client = PerceptionClient(
        server_host=validated_server_host,
        control_port=args.control_port,
        initial_streams=initial_streams,
        want_card_batches=bool(args.want_card),
    )
    ipc: Any = None
    enabled_display = False
    relay: LocalPlayerRelay | None = None

    try:
        client.connect()
        caps = client.capabilities()

        if args.dry_run:
            relay = LocalPlayerRelay(
                client,
                pose_sink=lambda _pose: None,
                card_sink=lambda _card: None,
                card_batch_sink=lambda _batch: None,
            )
        else:
            try:
                from ..transport import connect as connect_pipe
            except ImportError:
                from transport import connect as connect_pipe

            ipc = connect_pipe(args.pipe)
            stream_cfg = client.stream_config()
            topology = (
                "local"
                if args.server_host in ("127.0.0.1", "localhost", "::1")
                else "remote"
            )
            ipc_payload: dict[str, Any] = {
                "want_skeleton": stream_cfg.want_skeleton,
                "want_card": stream_cfg.want_card,
                "card_max_side": stream_cfg.card_max_side,
                "card_fps": stream_cfg.card_fps,
                "representation": args.representation,
                "topology": topology,
                "connected": True,
                "remote_host": args.server_host,
            }
            if caps is not None:
                ipc_payload.update(
                    {
                        "camera_count": caps.camera_count,
                        "kinds": list(caps.kinds),
                        "has_depth": caps.has_depth,
                        "supports_card": caps.supports_card,
                        "hero_camera_id": caps.hero_camera_id,
                    }
                )
            ipc.call("perception.set_streams", config=ipc_payload)
            if stream_cfg.want_card:
                enabled_display = enable_player_cards(ipc)
            if stream_cfg.want_skeleton:
                ipc.call("input.clear_body_poses")

            pose_sink = lambda pose: ipc.call(
                "input.set_body_poses",
                t=pose["t"],
                persons=pose["persons"],
            )
            card_sink = None if args.want_card else (lambda _card: None)
            relay = LocalPlayerRelay(client, pose_sink=pose_sink, card_sink=card_sink)

        relay.start()

        if args.duration > 0.0:
            deadline = time.monotonic() + args.duration
            while time.monotonic() < deadline:
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        else:
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if relay is not None:
            try:
                relay.stop()
            except Exception:
                pass
        try:
            client.close()
        except Exception:
            pass
        if ipc is not None:
            if enabled_display:
                try:
                    ipc.call("player.set_display", video_card=False)
                except Exception:
                    pass
            try:
                ipc.call("perception.set_streams", config={"connected": False})
            except Exception:
                pass
            try:
                ipc.close()
            except Exception:
                pass

    print(
        json.dumps(
            {
                "client": client.stats(),
                "relay": relay.stats() if relay is not None else None,
            },
            indent=2,
        )
    )
    return 0


def _detect_default_model_path() -> str:
    bridge = Path(__file__).resolve().parents[1]
    candidates = (
        bridge / "models" / "pose_landmarker.task",
        bridge.parent / "models" / "pose_landmarker.task",
        Path("..") / "models" / "pose_landmarker.task",
        Path("tools") / "perception_bridge" / "models" / "pose_landmarker.task",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return ""


def _default_manager_rig_path() -> Path:
    if sys.platform == "win32":
        config_home = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return config_home / "RayTrophi" / "Perception" / "room_rig.v1.json"
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return config_home / "raytrophi" / "perception" / "room_rig.v1.json"


def _cmd_manager(args: argparse.Namespace) -> int:
    try:
        validated_host = require_private_host(
            args.host,
            allow_bind_all=True,
            label="web_ui host",
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    profile_path = Path(args.camera_profile).expanduser().resolve() if args.camera_profile else None
    default_rig = (
        profile_path.with_name("room_rig.v1.json") if profile_path else _default_manager_rig_path()
    )
    rig_path = (Path(args.rig).expanduser() if args.rig else default_rig).resolve()
    model_path = args.model.strip() if args.model else _detect_default_model_path()
    try:
        mgr = PerceptionNodeManager(
            rig_path=rig_path, default_model_path=model_path, camera_profile_path=profile_path,
        )
    except Exception as exc:
        print(f"error: failed to load rig {rig_path}: {exc}", file=sys.stderr)
        return 2
    web_ui: PerceptionWebUI | None = None

    def stop_manager(_signal: int, _frame: object) -> None:
        raise KeyboardInterrupt

    previous_signal = None
    if profile_path is not None and threading.current_thread() is threading.main_thread():
        previous_signal = signal.signal(signal.SIGTERM, stop_manager)
    try:
        if args.auto_start_synthetic:
            mgr.start_server({"mode": "synthetic", "host": validated_host})

        web_ui = PerceptionWebUI(
            mgr.rig,
            rig_path=rig_path,
            host=validated_host,
            port=args.web_port,
            node_manager=mgr,
        )
        web_ui.start()
        if profile_path is not None:
            status = mgr.start_saved_camera()
            if status["camera_profile_error"]:
                print(status["camera_profile_error"], file=sys.stderr, flush=True)

        if args.print_ports:
            st = mgr.status()
            print(
                json.dumps(
                    {
                        "web_url": web_ui.url,
                        "control_port": st.get("control_port"),
                        "card_port": st.get("card_port"),
                    }
                ),
                flush=True,
            )
        else:
            print(web_ui.url, flush=True)

        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if previous_signal is not None:
            signal.signal(signal.SIGTERM, previous_signal)
        if web_ui is not None:
            try:
                web_ui.stop()
            except Exception:
                pass
        try:
            mgr.shutdown()
        except Exception:
            pass

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="multisensor",
        description="Cross-platform multi-sensor room rig CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("probe", help="Inspect platform and available SDK backends.")

    cal_parser = subparsers.add_parser("calibrate", help="Create or calibrate a room rig JSON.")
    cal_parser.add_argument(
        "--init-default",
        action="store_true",
        help="Generate a default kiosk rig instead of calibrating from observations.",
    )
    cal_parser.add_argument("--cameras", type=int, default=2, help="Camera count (1..4).")
    cal_parser.add_argument(
        "--kinds",
        default="rgbd",
        help="Comma-separated or single camera kind (rgb or rgbd).",
    )
    cal_parser.add_argument(
        "--input",
        default=None,
        help="Input correspondences JSON path for correspondence calibration.",
    )
    cal_parser.add_argument(
        "--output",
        required=True,
        help="Output room_rig.v1.json path.",
    )

    srv_parser = subparsers.add_parser("server", help="Run multi-sensor fusion server and Web UI.")
    srv_parser.add_argument("--rig", default=None, help="Path to room_rig.v1.json.")
    srv_parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use SyntheticRigProducer instead of physical camera drivers.",
    )
    srv_parser.add_argument("--cameras", type=int, default=2, help="Camera count for --synthetic.")
    srv_parser.add_argument(
        "--kinds",
        default="rgbd",
        help="Comma-separated or single camera kind for --synthetic.",
    )
    srv_parser.add_argument("--children", type=int, default=4, help="Child count for --synthetic.")
    srv_parser.add_argument(
        "--driver",
        default="opencv",
        help="Comma-separated or single driver (realsense, orbbec, opencv, synthetic).",
    )
    srv_parser.add_argument(
        "--sources",
        default="0",
        help="Comma-separated camera indices, device paths, or serials.",
    )
    srv_parser.add_argument(
        "--model",
        default="",
        help="Path to MediaPipe pose_landmarker*.task for live mode.",
    )
    srv_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Server bind host (localhost or private LAN IP; default 127.0.0.1).",
    )
    srv_parser.add_argument("--control-port", type=int, default=9700, help="TCP control port.")
    srv_parser.add_argument("--card-port", type=int, default=9701, help="TCP card stream port.")
    srv_parser.add_argument("--web-port", type=int, default=9710, help="HTTP Web UI port.")
    srv_parser.add_argument(
        "--web-host",
        default=None,
        help="HTTP Web UI bind host (defaults to --host).",
    )
    srv_parser.add_argument("--no-web", action="store_true", help="Disable Web UI server.")
    srv_parser.add_argument("--fps", type=float, default=30.0, help="Target loop frequency (Hz).")
    srv_parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to run (0 = run until KeyboardInterrupt).",
    )
    srv_parser.add_argument(
        "--sync-window-ms",
        type=float,
        default=40.0,
        help="Multi-camera time synchronization window in milliseconds.",
    )
    srv_parser.add_argument(
        "--print-ports",
        action="store_true",
        help="Print bound ports/URL as a JSON line and flush stdout on startup.",
    )

    relay_parser = subparsers.add_parser("relay", help="Relay remote stream to local Player.")
    relay_parser.add_argument("--server-host", default="127.0.0.1", help="Perception server host.")
    relay_parser.add_argument("--control-port", type=int, default=9700, help="Server control port.")
    relay_parser.add_argument("--pipe", default=_DEFAULT_PIPE, help="Windows Named Pipe path.")
    card_group = relay_parser.add_mutually_exclusive_group()
    card_group.add_argument(
        "--want-card",
        dest="want_card",
        action="store_true",
        help="Enable hero video card stream.",
    )
    card_group.add_argument(
        "--no-card",
        dest="want_card",
        action="store_false",
        help="Disable hero video card stream (default).",
    )
    relay_parser.set_defaults(want_card=False)
    relay_parser.add_argument(
        "--representation",
        choices=("card", "avatar", "proxy_only", "hybrid"),
        default="proxy_only",
        help="Player representation mode.",
    )
    relay_parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Run duration in seconds (0 = run until KeyboardInterrupt).",
    )
    relay_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use no-op sinks instead of Windows Named Pipe and VideoCardPublisher.",
    )

    mgr_parser = subparsers.add_parser(
        "manager",
        help="Run Web UI node manager for interactive server and relay control.",
    )
    mgr_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="HTTP Web UI bind host (localhost or private LAN IP; default 127.0.0.1).",
    )
    mgr_parser.add_argument("--web-port", type=int, default=9710, help="HTTP Web UI port.")
    mgr_parser.add_argument(
        "--rig", help="Rig to load and save. Defaults to the current user's application data."
    )
    mgr_parser.add_argument(
        "--model",
        default="",
        help="Optional path to MediaPipe pose_landmarker.task.",
    )
    startup = mgr_parser.add_mutually_exclusive_group()
    startup.add_argument(
        "--camera-profile",
        help="Run as a camera node and load its saved boot settings from this JSON path.",
    )
    startup.add_argument(
        "--auto-start-synthetic",
        action="store_true",
        help="Automatically start synthetic perception server on launch.",
    )
    mgr_parser.add_argument(
        "--print-ports",
        action="store_true",
        help="Print bound ports/URL as a JSON line and flush stdout on startup.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "probe":
        return _cmd_probe(args)
    if args.command == "calibrate":
        return _cmd_calibrate(args)
    if args.command == "server":
        return _cmd_server(args)
    if args.command == "relay":
        return _cmd_relay(args)
    if args.command == "manager":
        return _cmd_manager(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
