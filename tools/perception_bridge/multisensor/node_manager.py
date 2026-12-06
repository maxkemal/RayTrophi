"""Cross-platform lifecycle manager and camera scanner for multi-sensor perception nodes."""
from __future__ import annotations

import importlib.util  # noqa: F401
from ipaddress import IPv4Address
import json
from pathlib import Path, PurePosixPath
import socket
import threading
import time
from typing import Any

import numpy as np

from .backends import (
    MediaPipePoseEstimator,
    create_adapter,
    probe_available_backends,
)
from .camera_profile import CameraProfile
from .fusion import FusionConfig, FusionPipeline, TimeSyncBuffer
from .live_monitor import LiveMonitor
from .net_transport import LocalPlayerRelay, PerceptionClient, PerceptionServer, enable_player_cards
from .privacy import PRIVACY_POLICY, is_private_or_loopback_host, require_private_host
from .protocol import Capabilities, CardBatch
from .rig_schema import VALID_KINDS, RoomRig
from .sensor_adapter import SensorAdapter, StreamConfig
from .synthetic import SyntheticRigProducer, default_kiosk_rig
from .tracked_cards import HeroSample, synthetic_card, tracked_cards

_DEFAULT_PIPE = r"\\.\pipe\RayTrophiPlayer"
_VALID_REPRESENTATIONS = ("card", "avatar", "proxy_only", "hybrid")
_STREAM_FRESH_SECONDS = 5.0


def _local_lan_addresses() -> list[str]:
    try:
        candidates = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        return []
    addresses = set()
    for address_info in candidates:
        address = IPv4Address(address_info[4][0])
        if not address.is_loopback and not address.is_link_local:
            if is_private_or_loopback_host(str(address)):
                addresses.add(address)
    return [str(address) for address in sorted(addresses)]


def scan_cameras(max_opencv_index: int = 4) -> list[dict[str, Any]]:
    """Probe the available capture backends and include the synthetic device."""
    if type(max_opencv_index) is not int or max_opencv_index < 0:
        raise ValueError("max_opencv_index must be a non-negative int")

    avail = probe_available_backends()
    devices: list[dict[str, Any]] = []

    if avail.get("cv2"):
        try:
            import cv2

            for idx in range(max_opencv_index):
                cap: Any = None
                try:
                    cap = cv2.VideoCapture(idx)
                    if cap is not None and cap.isOpened():
                        devices.append(
                            {
                                "driver": "opencv",
                                "source": idx,
                                "kind": "rgb",
                                "label": f"OpenCV Camera #{idx}",
                            }
                        )
                except Exception:
                    pass
                finally:
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
        except Exception:
            pass

    if avail.get("pyrealsense2"):
        try:
            import pyrealsense2 as rs

            ctx = rs.context()
            for dev in ctx.query_devices():
                try:
                    serial = str(dev.get_info(rs.camera_info.serial_number))
                except Exception:
                    serial = "unknown"
                devices.append(
                    {
                        "driver": "realsense",
                        "source": serial,
                        "kind": "rgbd",
                        "label": f"RealSense ({serial})",
                    }
                )
        except Exception:
            pass

    if avail.get("pyorbbecsdk"):
        try:
            import pyorbbecsdk as ob

            ctx = ob.Context()
            entries = ctx.query_devices()
            count = entries.get_count() if hasattr(entries, "get_count") else len(entries)
            for index in range(count):
                devices.append({
                    "driver": "orbbec",
                    "source": index,
                    "kind": "rgbd",
                    "label": f"Orbbec Camera #{index}",
                })
        except Exception:
            pass

    devices.append(
        {
            "driver": "synthetic",
            "source": "synthetic",
            "kind": "rgbd",
            "label": "Synthetic Test Camera (No Hardware)",
        }
    )
    return devices


def _encode_jpeg(rgb: np.ndarray) -> bytes | None:
    try:
        import cv2
    except ImportError:
        return None

    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return None
    return buf.tobytes()


def _parse_int(
    value: Any,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if type(value) is bool:
        raise ValueError(f"{name} must be an integer, got bool")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        parsed = int(value.strip())
    else:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    if maximum is not None and parsed > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {parsed}")
    return parsed


def _parse_bool(value: Any, name: str) -> bool:
    if type(value) is bool:
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("true", "1", "yes", "on"):
            return True
        if cleaned in ("false", "0", "no", "off"):
            return False
    raise ValueError(f"{name} must be a bool, got {value!r}")


def _parse_float(value: Any, name: str, minimum: float = 0.0, inclusive_min: bool = False) -> float:
    if type(value) is bool:
        raise ValueError(f"{name} must be a number, got bool")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not np.isfinite(parsed):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if inclusive_min:
        if parsed < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    elif parsed <= minimum:
        raise ValueError(f"{name} must be > {minimum}, got {parsed}")
    return parsed


def _parse_kinds_value(raw_kinds: Any, camera_count: int) -> list[str]:
    if raw_kinds is None:
        if camera_count == 2:
            return ["rgbd", "rgb"]
        return ["rgbd"] * camera_count
    if isinstance(raw_kinds, str):
        parts = [part.strip().lower() for part in raw_kinds.split(",") if part.strip()]
    elif isinstance(raw_kinds, (list, tuple)):
        parts = [str(part).strip().lower() for part in raw_kinds if str(part).strip()]
    else:
        raise ValueError("kinds must be a list of strings or comma-separated string")

    if not parts:
        raise ValueError("kinds must not be empty")
    if len(parts) == 1:
        resolved = parts * camera_count
    elif len(parts) == camera_count:
        resolved = parts
    else:
        raise ValueError(
            f"kinds count ({len(parts)}) must be 1 or match cameras ({camera_count})"
        )
    for kind in resolved:
        if kind not in VALID_KINDS:
            raise ValueError(f"invalid camera kind {kind!r}; expected one of {VALID_KINDS}")
    return resolved


def _parse_drivers_value(raw_driver: Any, camera_count: int) -> list[str]:
    if raw_driver is None:
        parts = ["opencv"]
    elif isinstance(raw_driver, str):
        parts = [part.strip().lower() for part in raw_driver.split(",") if part.strip()]
    elif isinstance(raw_driver, (list, tuple)):
        parts = [str(part).strip().lower() for part in raw_driver if str(part).strip()]
    else:
        raise ValueError("driver must be a string or list of strings")

    if not parts:
        raise ValueError("driver must not be empty")
    if len(parts) == 1:
        return parts * camera_count
    if len(parts) == camera_count:
        return parts
    raise ValueError(
        f"driver count ({len(parts)}) must be 1 or match enabled camera count ({camera_count})"
    )


def _coerce_source(token: Any, driver: str) -> Any:
    if driver == "realsense":
        if token is None:
            return None
        s = str(token).strip()
        if s.lower() in ("", "none", "auto", "0"):
            return None
        return s
    if driver == "orbbec":
        if type(token) is int:
            idx = token
        elif isinstance(token, str) and token.strip().lstrip("+-").isdigit():
            idx = int(token.strip())
        else:
            raise ValueError(f"orbbec source must be a non-negative int, got {token!r}")
        if idx < 0:
            raise ValueError(f"orbbec source must be >= 0, got {idx}")
        return idx
    if driver == "opencv":
        if type(token) is int:
            return token
        s = str(token).strip()
        if s.lstrip("-").isdigit():
            return int(s)
        return s
    if type(token) is int:
        return token
    s = str(token).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    return s


def _parse_sources_value(raw_sources: Any, drivers: list[str]) -> list[Any]:
    if raw_sources is None:
        tokens: list[Any] = [0]
    elif isinstance(raw_sources, str):
        tokens = [part.strip() for part in raw_sources.split(",")]
    elif isinstance(raw_sources, (list, tuple)):
        tokens = list(raw_sources)
    else:
        raise ValueError("sources must be a list or comma-separated string")

    count = len(drivers)
    if len(tokens) == 1:
        tok = tokens[0]
        if count == 1:
            return [_coerce_source(tok, drivers[0])]
        if tok in (0, "0"):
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


def _parse_camera_profile(config: Any) -> CameraProfile:
    if not isinstance(config, dict):
        raise ValueError("camera profile must be a JSON object")
    allowed = {"version", "auto_start", "live_camera_count", "driver", "sources", "fps"}
    unknown = config.keys() - allowed
    if unknown:
        raise ValueError("unknown camera profile fields: " + ", ".join(sorted(unknown)))
    if _parse_int(config.get("version", 1), "version") != 1:
        raise ValueError("unsupported camera profile version")
    count = _parse_int(config.get("live_camera_count", 1), "live_camera_count", 1, 4)
    drivers = _parse_drivers_value(config.get("driver", "opencv"), count)
    for driver in drivers:
        if driver not in ("opencv", "realsense", "orbbec"):
            raise ValueError(f"camera profile requires a live driver (got {driver!r})")
    sources = _parse_sources_value(config.get("sources", "0"), drivers)
    for driver, source in zip(drivers, sources):
        if driver == "opencv":
            if isinstance(source, int) and source >= 0:
                continue
            if isinstance(source, str) and source.startswith("/dev/") and (
                ".." not in PurePosixPath(source).parts
            ):
                continue
            raise ValueError("OpenCV source must be a USB camera index or /dev camera path")
    if len(set(zip(drivers, sources))) != count:
        raise ValueError("each camera needs a unique source; use serial numbers for multiple RealSense cameras")
    return CameraProfile(
        auto_start=_parse_bool(config.get("auto_start", True), "auto_start"),
        drivers=tuple(drivers),
        sources=tuple(sources),
        fps=_parse_int(config.get("fps", 30), "fps", 1, 60),
    )


class PerceptionNodeManager:
    """Thread-safe lifecycle manager for perception server, live/synthetic capture, and relay."""

    def __init__(
        self,
        rig: RoomRig | None = None,
        rig_path: str | Path | None = None,
        default_model_path: str = "",
        camera_profile_path: str | Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._server_lifecycle = threading.RLock()
        self._preview_lock = threading.Lock()
        self._rig_path = Path(rig_path) if rig_path is not None else None
        self._rig_load_error = ""
        self._camera_profile_path = Path(camera_profile_path) if camera_profile_path is not None else None
        self._camera_profile: CameraProfile | None = None
        self._camera_profile_error = ""
        self._default_model_path = str(default_model_path or "")
        self._lan_addresses = _local_lan_addresses()

        if rig is not None:
            if not isinstance(rig, RoomRig):
                raise ValueError("rig must be a RoomRig instance")
            self._rig = rig
        elif self._rig_path is not None and self._rig_path.is_file():
            try:
                self._rig = RoomRig.load_json(self._rig_path)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                if self._camera_profile_path is None:
                    raise
                self._rig_load_error = f"Cannot load calibration {self._rig_path}: {exc}"
                self._rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])
        else:
            self._rig = default_kiosk_rig(2, kinds=["rgbd", "rgb"])

        self._server: PerceptionServer | None = None
        self._server_thread: threading.Thread | None = None
        self._server_stop: threading.Event | None = None
        self._adapters: list[SensorAdapter] = []
        self._mode = "idle"
        self._server_host = "127.0.0.1"
        self._latest_rgb: dict[str, np.ndarray] = {}
        self._live_monitor = LiveMonitor()
        self._calibration_revision = 0

        self._client: PerceptionClient | None = None
        self._relay: LocalPlayerRelay | None = None
        self._relay_ipc: Any = None
        self._relay_enabled_display = False
        self._relay_target: str | None = None
        self._relay_error = ""
        self._relay_failure: str | None = None
        self._relay_camera_verified = False
        self._relay_dry_run = False
        self._relay_started_at = 0.0
        self._last_error = ""
        if self._camera_profile_path is not None:
            try:
                payload = json.loads(self._camera_profile_path.read_text(encoding="utf-8"))
                self._camera_profile = _parse_camera_profile(payload)
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError) as exc:
                self._camera_profile_error = f"Cannot load camera profile: {exc}"

    @property
    def is_camera_node(self) -> bool:
        return self._camera_profile_path is not None

    def _validate_camera_profile_rig(self, profile: CameraProfile) -> None:
        if self._rig_load_error:
            raise ValueError(self._rig_load_error)
        if self._rig_path is None or not self._rig_path.is_file():
            return
        expected = ["rgb" if driver == "opencv" else "rgbd" for driver in profile.drivers]
        kinds = [entry.kind for entry in self.rig.enabled_cameras()]
        if kinds != expected:
            raise ValueError(
                f"saved calibration has cameras {kinds}, selected drivers need {expected}; "
                "update the camera order and types in Advanced > RoomRig JSON"
            )

    def save_camera_profile(self, config: Any) -> dict[str, Any]:
        """Validate and persist the settings for the next start."""
        if self._camera_profile_path is None:
            raise ValueError("camera profile requires a camera node")
        profile = _parse_camera_profile(config)
        with self._server_lifecycle:
            self._validate_camera_profile_rig(profile)
            profile.save(self._camera_profile_path)
            with self._lock:
                self._camera_profile = profile
                self._camera_profile_error = ""
        return profile.to_dict()

    def start_saved_camera(self) -> dict[str, Any]:
        """Start an opted-in profile; keep the web manager available on capture errors."""
        with self._server_lifecycle:
            profile = self._camera_profile
            if profile is not None and profile.auto_start:
                try:
                    self._validate_camera_profile_rig(profile)
                    self.start_server(profile.server_config())
                except Exception as exc:
                    with self._lock:
                        self._camera_profile_error = f"Camera autostart failed: {exc}"
        return self.status()

    @property
    def rig(self) -> RoomRig:
        with self._lock:
            return self._rig

    @property
    def server(self) -> PerceptionServer | None:
        with self._lock:
            return self._server

    def update_rig(self, rig: RoomRig) -> None:
        if not isinstance(rig, RoomRig):
            raise ValueError("rig must be a RoomRig instance")
        with self._lock:
            before = self._rig.to_dict()
            after = rig.to_dict()
            if before["cameras"] != after["cameras"] or before["room_bounds"] != after["room_bounds"]:
                self._calibration_revision += 1
            self._rig = rig
            self._rig_load_error = ""
            srv = self._server
            if srv is not None:
                with srv._lock:
                    srv._rig = rig
                    srv._capabilities = Capabilities.from_rig(
                        rig,
                        supports_card=srv._supports_card,
                    )

    def start_server(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        if config is not None and not isinstance(config, dict):
            raise ValueError("config must be a dict")
        cfg = dict(config or {})

        with self._server_lifecycle:
            try:
                default_mode = "live" if self.is_camera_node else "synthetic"
                mode = str(cfg.get("mode", default_mode)).strip().lower()
                if mode not in ("synthetic", "live"):
                    raise ValueError(f"mode must be 'synthetic' or 'live', got {mode!r}")

                setup = cfg.get("setup")
                if self.is_camera_node:
                    if setup not in (None, "camera"):
                        raise ValueError("this installation is a Camera PC")
                    setup = "camera"
                    if mode == "live":
                        fields = ("live_camera_count", "driver", "sources", "fps")
                        live_inputs = self._camera_profile.to_dict() if self._camera_profile else {}
                        live_inputs.update({name: cfg[name] for name in fields if name in cfg})
                        profile = _parse_camera_profile(live_inputs)
                        self._validate_camera_profile_rig(profile)
                        cfg.update(profile.server_config())
                        cfg.pop("cameras", None)
                        cfg.pop("kinds", None)
                        cfg.pop("model_path", None)
                if setup not in (None, "camera", "same_pc"):
                    raise ValueError("server setup must be 'camera' or 'same_pc'")
                host_raw = {"camera": "0.0.0.0", "same_pc": "127.0.0.1"}.get(
                    setup, cfg.get("host", "127.0.0.1")
                )
                if not isinstance(host_raw, str):
                    raise ValueError("host must be a string")
                host = require_private_host(host_raw, allow_bind_all=True, label="server host")

                control_port = _parse_int(cfg.get("control_port", 9700), "control_port", 0, 65535)
                card_port = _parse_int(cfg.get("card_port", 9701), "card_port", 0, 65535)
                cameras = _parse_int(cfg.get("cameras", 2), "cameras", 1, 4)
                kinds = _parse_kinds_value(cfg.get("kinds"), cameras)
                children = _parse_int(cfg.get("children", 4), "children", 1, 10)
                fps = _parse_float(cfg.get("fps", 30.0), "fps", minimum=0.0, inclusive_min=False)
                sync_window_ms = _parse_float(
                    cfg.get("sync_window_ms", 40.0),
                    "sync_window_ms",
                    minimum=0.0,
                    inclusive_min=True,
                )

                model_path: Path | None = None
                if mode == "live":
                    raw_model = cfg.get("model_path", self._default_model_path)
                    model_str = str(raw_model or "").strip()
                    if not model_str:
                        raise ValueError("model_path is required in live mode")
                    model_path = Path(model_str)
                    if not model_path.is_file():
                        raise ValueError(f"pose model file not found: {model_path}")

                if "cameras" in cfg or "kinds" in cfg:
                    rig = default_kiosk_rig(camera_count=cameras, kinds=kinds)
                elif mode == "live" and setup and cfg.get("live_camera_count") is not None:
                    count = _parse_int(cfg["live_camera_count"], "live_camera_count", 1, 4)
                    drivers = _parse_drivers_value(cfg.get("driver", "opencv"), count)
                    if self._rig_path is not None and self._rig_path.is_file():
                        rig = self.rig
                        if count != len(rig.enabled_cameras()):
                            raise ValueError(
                                "camera count must match the saved rig; edit its enabled cameras "
                                "under Advanced > RoomRig JSON"
                            )
                    else:
                        rig = default_kiosk_rig(
                            count, kinds=["rgb" if driver == "opencv" else "rgbd" for driver in drivers]
                        )
                else:
                    rig = self.rig

                self.stop_server()
                adapters: list[SensorAdapter] = []
                estimator: MediaPipePoseEstimator | None = None
                if mode == "live":
                    assert model_path is not None
                    enabled_entries = rig.enabled_cameras()
                    if not enabled_entries:
                        raise ValueError("rig has no enabled cameras")
                    drivers = _parse_drivers_value(cfg.get("driver", "opencv"), len(enabled_entries))
                    sources = _parse_sources_value(cfg.get("sources", [0]), drivers)
                    fps_int = max(1, int(round(fps)))
                    for entry, drv, src in zip(enabled_entries, drivers, sources):
                        adapters.append(create_adapter(entry, drv, source=src, fps=fps_int))
                    for adapter in adapters:
                        adapter.open()
                    estimator = MediaPipePoseEstimator(str(model_path), output_masks=True)

                server = PerceptionServer(
                    rig,
                    host=host,
                    control_port=control_port,
                    card_port=card_port,
                    supports_card_batches=True,
                )
                try:
                    server.start()
                except Exception:
                    for adapter in adapters:
                        try:
                            adapter.close()
                        except Exception:
                            pass
                    raise

                stop_event = threading.Event()
                monitor = LiveMonitor(mode)
                if mode == "synthetic":
                    thread = threading.Thread(
                        target=self._run_synthetic_loop,
                        args=(stop_event, server, monitor, children, fps, sync_window_ms),
                        name="PerceptionNodeManager-synthetic",
                        daemon=True,
                    )
                else:
                    assert estimator is not None
                    thread = threading.Thread(
                        target=self._run_live_loop,
                        args=(stop_event, server, monitor, adapters, estimator, fps, sync_window_ms),
                        name="PerceptionNodeManager-live",
                        daemon=True,
                    )
                with self._lock:
                    self._server = server
                    self._live_monitor = monitor
                    self._rig = rig
                    self._adapters = adapters
                    self._mode = mode
                    self._server_host = host
                    if host == "0.0.0.0":
                        self._lan_addresses = _local_lan_addresses()
                    self._last_error = ""
                    self._server_stop = stop_event
                    self._server_thread = thread
                thread.start()
                return self.status()
            except Exception as exc:
                with self._lock:
                    self._last_error = str(exc)
                for adapter in locals().get("adapters", []):
                    try:
                        adapter.close()
                    except Exception:
                        pass
                raise

    def stop_server(self) -> dict[str, Any]:
        with self._server_lifecycle:
            with self._lock:
                if self._server_stop is not None:
                    self._server_stop.set()
                self._server_stop = None
                thread = self._server_thread
                server = self._server
                adapters = self._adapters
                self._server_thread = None
                self._server = None
                self._live_monitor = LiveMonitor()
                self._adapters = []
                self._mode = "idle"
                self._last_error = ""

            if thread is not None and thread.is_alive():
                thread.join(timeout=3.0)

            for adapter in adapters:
                try:
                    adapter.close()
                except Exception:
                    pass

            if server is not None:
                try:
                    server.stop()
                except Exception:
                    pass

            with self._preview_lock:
                self._latest_rgb.clear()

            return self.status()

    def _run_synthetic_loop(
        self,
        stop_event: threading.Event,
        server: PerceptionServer,
        monitor: LiveMonitor,
        children: int,
        fps: float,
        sync_window_ms: float,
    ) -> None:
        frame_period = 1.0 / fps
        rig_snapshot = self.rig
        pipeline = FusionPipeline(rig_snapshot, FusionConfig(sync_window_ms=sync_window_ms))
        producer = SyntheticRigProducer(rig_snapshot, child_count=children)
        frame_idx = 0
        card_seq = 0
        last_card_time = 0.0

        try:
            while not stop_event.is_set():
                tick_start = time.perf_counter()
                current_rig = self.rig
                producer.rig = current_rig
                pipeline.rig = current_rig

                _, observations = producer.step(frame_idx)
                for observation in observations:
                    intrinsics = current_rig.camera(observation.camera_id).intrinsics
                    monitor.record_camera(observation, intrinsics.width, intrinsics.height)
                pose = pipeline.fuse(observations)
                monitor.record_pose(pose, current_rig)
                server.note_capture(len(pose.get("persons", [])))
                server.publish_pose(pose)

                stream_cfg = server.stream_config()
                now = time.monotonic()
                preview_due = monitor.card_due(now)
                player_due = (
                    server.has_card_subscriber()
                    and now - last_card_time >= 1.0 / max(1, stream_cfg.card_fps)
                )
                if preview_due or player_due:
                    hero_id = current_rig.hero_camera_id
                    hero = next((obs for obs in observations if obs.camera_id == hero_id), None)
                    cards = tracked_cards(
                        pipeline, pose, hero,
                        lambda person, _local_id: synthetic_card(person, card_seq + 1),
                        first_only=not (player_due and server.card_batches_requested()),
                    )
                    if preview_due:
                        monitor.record_card(hero_id, cards[0][1] if cards else None, now)
                    if player_due:
                        if server.publish_card_batch(CardBatch(card_seq + 1, cards)):
                            card_seq += 1
                        last_card_time = now

                frame_idx += 1
                remaining = frame_period - (time.perf_counter() - tick_start)
                if remaining > 0.0:
                    stop_event.wait(timeout=remaining)
        except Exception as exc:
            with self._lock:
                if self._server is server:
                    self._last_error = str(exc)

    def _run_live_loop(
        self,
        stop_event: threading.Event,
        server: PerceptionServer,
        monitor: LiveMonitor,
        adapters: list[SensorAdapter],
        estimator: MediaPipePoseEstimator,
        fps: float,
        sync_window_ms: float,
    ) -> None:
        frame_period = 1.0 / fps
        pipeline = FusionPipeline(self.rig, FusionConfig(sync_window_ms=sync_window_ms))
        sync_buffer = TimeSyncBuffer(sync_window_ms=sync_window_ms)
        card_seq = 0
        last_card_time = 0.0

        try:
            while not stop_event.is_set():
                tick_start = time.perf_counter()
                current_rig = self.rig
                pipeline.rig = current_rig
                hero_id = current_rig.hero_camera_id
                stream_cfg = server.stream_config()
                player_subscribed = server.has_card_subscriber()
                wants_preview = monitor.card_due(time.monotonic())

                hero_sample: HeroSample | None = None
                frames = []

                for adapter in adapters:
                    if stop_event.is_set():
                        break
                    frame = adapter.read()
                    if stop_event.is_set():
                        break
                    if frame is not None:
                        frames.append(frame)

                # Capture all cameras before running inference so inference latency
                # cannot push the Hero frame outside the fusion time window.
                for frame in frames:
                    if stop_event.is_set():
                        break
                    if frame.rgb is not None:
                        with self._preview_lock:
                            self._latest_rgb[frame.camera_id] = frame.rgb
                    obs = estimator.estimate(frame)
                    monitor.record_camera(
                        obs, frame.intrinsics.width, frame.intrinsics.height, frame.rgb,
                    )
                    sync_buffer.push(obs)
                    if (player_subscribed or wants_preview) and frame.camera_id == hero_id:
                        hero_sample = HeroSample(frame, obs, estimator.last_masks)

                if frames and not stop_event.is_set():
                    synced_obs = sync_buffer.collect()
                    if synced_obs:
                        pose = pipeline.fuse(synced_obs)
                        monitor.record_pose(pose, current_rig)
                        server.note_capture(len(pose.get("persons", [])))
                        server.publish_pose(pose)
                        now = time.monotonic()
                        player_due = player_subscribed and (
                            now - last_card_time >= 1.0 / max(1, stream_cfg.card_fps)
                        )
                        if wants_preview or player_due:
                            cards = []
                            if hero_sample is not None:
                                multi = player_due and server.card_batches_requested()
                                max_side = min(stream_cfg.card_max_side, 640) if player_due else 480
                                cards = hero_sample.cards(
                                    pipeline, pose, card_seq + 1, max_side,
                                    first_only=not multi,
                                    include_depth=player_due and not multi,
                                )
                            if wants_preview:
                                monitor.record_card(hero_id, cards[0][1] if cards else None, now)
                            if player_due:
                                if server.publish_card_batch(CardBatch(card_seq + 1, cards)):
                                    card_seq += 1
                                last_card_time = now

                remaining = frame_period - (time.perf_counter() - tick_start)
                if remaining > 0.0:
                    stop_event.wait(timeout=remaining)
        except Exception as exc:
            with self._lock:
                if self._server is server:
                    self._last_error = str(exc)

    def start_relay(self, config: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.is_camera_node:
            raise ValueError("start the bridge from the Windows Player PC")
        if config is not None and not isinstance(config, dict):
            raise ValueError("config must be a dict")
        cfg = dict(config or {})

        with self._lock:
            client: PerceptionClient | None = None
            relay: LocalPlayerRelay | None = None
            ipc: Any = None
            enabled_display = False
            failure = None
            try:
                raw_host = cfg.get("server_host", "127.0.0.1")
                if not isinstance(raw_host, str):
                    raise ValueError("server_host must be a string")
                server_host = require_private_host(
                    raw_host,
                    allow_bind_all=False,
                    label="server_host",
                )
                setup = cfg.get("setup")
                if setup not in (None, "player", "same_pc"):
                    raise ValueError("relay setup must be 'player' or 'same_pc'")
                if setup == "player":
                    address = IPv4Address(server_host)
                    if address.is_loopback or address.is_link_local:
                        raise ValueError("enter the private IPv4 address shown on the Camera PC")

                raw_port = cfg.get("control_port")
                if raw_port is None:
                    control_port = self._server.control_port if self._server is not None else 9700
                else:
                    control_port = _parse_int(raw_port, "control_port", 0, 65535)
                    if control_port <= 0:
                        control_port = (
                            self._server.control_port if self._server is not None else 9700
                        )

                want_card = _parse_bool(cfg.get("want_card", False), "want_card")
                want_skeleton = _parse_bool(cfg.get("want_skeleton", True), "want_skeleton")
                representation = str(cfg.get("representation", "proxy_only")).strip()
                if representation not in _VALID_REPRESENTATIONS:
                    raise ValueError(
                        f"representation must be one of {_VALID_REPRESENTATIONS}, got {representation!r}"
                    )
                pipe_name = str(cfg.get("pipe_name", _DEFAULT_PIPE))
                dry_run = _parse_bool(cfg.get("dry_run", False), "dry_run")

                self.stop_relay()
                self._relay_dry_run = dry_run
                failure = "camera_unreachable"

                initial_streams = StreamConfig(
                    want_skeleton=want_skeleton,
                    want_card=want_card,
                )
                client = PerceptionClient(
                    server_host=server_host,
                    control_port=control_port,
                    initial_streams=initial_streams,
                    want_card_batches=want_card,
                )
                client.connect(timeout=5.0)
                caps = client.capabilities()
                self._relay_camera_verified = True

                if dry_run:
                    relay = LocalPlayerRelay(
                        client,
                        pose_sink=lambda _pose: None,
                        card_sink=lambda _card: None,
                        card_batch_sink=lambda _batch: None,
                    )
                else:
                    failure = "player_unavailable"
                    try:
                        from ..transport import connect as connect_pipe
                    except ImportError:
                        from transport import connect as connect_pipe

                    ipc = connect_pipe(pipe_name)
                    stream_cfg = client.stream_config()
                    topology = (
                        "local"
                        if server_host in ("127.0.0.1", "localhost", "::1")
                        else "remote"
                    )
                    ipc_payload: dict[str, Any] = {
                        "want_skeleton": stream_cfg.want_skeleton,
                        "want_card": stream_cfg.want_card,
                        "card_max_side": stream_cfg.card_max_side,
                        "card_fps": stream_cfg.card_fps,
                        "representation": representation,
                        "topology": topology,
                        "connected": True,
                        "remote_host": server_host,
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
                        # A newly connected producer can start its timestamps at zero.
                        ipc.call("input.clear_body_poses")

                    pose_sink = lambda pose: ipc.call(
                        "input.set_body_poses",
                        t=pose["t"],
                        persons=pose["persons"],
                    )
                    card_sink = None if want_card else (lambda _card: None)
                    relay = LocalPlayerRelay(client, pose_sink=pose_sink, card_sink=card_sink)

                relay.start()
                self._client = client
                self._relay = relay
                self._relay_ipc = ipc
                self._relay_enabled_display = enabled_display
                self._relay_target = f"{server_host}:{control_port}"
                self._relay_started_at = time.monotonic()
                return self.status()
            except Exception as exc:
                self._relay_error = str(exc)
                self._relay_failure = failure
                if relay is not None:
                    try:
                        relay.stop()
                    except Exception:
                        pass
                if client is not None:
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
                raise

    def stop_relay(self) -> dict[str, Any]:
        with self._lock:
            relay = self._relay
            client = self._client
            ipc = self._relay_ipc
            enabled_display = self._relay_enabled_display
            self._relay = None
            self._client = None
            self._relay_ipc = None
            self._relay_enabled_display = False
            self._relay_target = None
            self._relay_error = ""
            self._relay_failure = None
            self._relay_camera_verified = False
            self._relay_dry_run = False

        if relay is not None:
            try:
                relay.stop()
            except Exception:
                pass
        if client is not None:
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

        return self.status()

    def get_preview_jpeg(self, camera_id: str) -> bytes | None:
        with self._preview_lock:
            rgb = self._latest_rgb.get(camera_id)
        if rgb is None:
            return None
        return _encode_jpeg(rgb)

    def live_pose(self) -> dict[str, Any]:
        with self._lock:
            monitor, rig = self._live_monitor, self._rig
            revision = self._calibration_revision
        return monitor.pose_payload(rig, revision)

    def live_camera(self, camera_id: str) -> dict[str, Any]:
        with self._lock:
            if not self._rig.camera(camera_id).enabled:
                return {"camera_id": camera_id, "frame": None}
            monitor = self._live_monitor
        return monitor.camera_payload(camera_id)

    def live_card(self) -> dict[str, Any]:
        with self._lock:
            monitor, hero_id = self._live_monitor, self._rig.hero_camera_id
        return monitor.card_payload(hero_id)

    def status(self) -> dict[str, Any]:
        with self._lock:
            server = self._server
            relay = self._relay
            client = self._client
            server_running = server is not None
            relay_running = relay is not None
            server_stats = server.stats() if server is not None else None
            relay_stats = relay.stats() if relay is not None else None
            client_stats = client.stats() if client is not None else None
            capture_age = server_stats.get("capture_age_seconds") if server_stats else None
            pose_age = relay_stats.get("pose_age_seconds") if relay_stats else None
            card_age = relay_stats.get("card_age_seconds") if relay_stats else None
            pose_live = pose_age is not None and pose_age <= _STREAM_FRESH_SECONDS
            card_live = card_age is not None and card_age <= _STREAM_FRESH_SECONDS
            capture_live = capture_age is not None and capture_age <= _STREAM_FRESH_SECONDS
            relay_phase = self._relay_failure or "idle"
            if relay_running and client_stats and relay_stats:
                if not client_stats["want_skeleton"] and not client_stats["want_card"]:
                    relay_phase = "idle"
                elif (not client_stats["want_skeleton"] or pose_live) and (
                    not client_stats["want_card"] or card_live
                ):
                    relay_phase = "streaming"
                elif relay_stats["errors"] and (not pose_live or not card_live):
                    relay_phase = "forwarding_failed"
                elif time.monotonic() - self._relay_started_at > _STREAM_FRESH_SECONDS:
                    relay_phase = "stream_stalled"
                else:
                    relay_phase = "waiting_stream"
            return {
                "server_running": server_running,
                "mode": self._mode,
                "host": self._server_host,
                "control_port": server.control_port if server is not None else None,
                "card_port": server.card_port if server is not None else None,
                "relay_running": relay_running,
                "relay_target": self._relay_target,
                "server_stats": server_stats,
                "relay_stats": relay_stats,
                "client_stats": client_stats,
                "last_error": self._last_error,
                "rig_path": str(self._rig_path) if self._rig_path is not None else None,
                "rig_saved": self._rig_path is not None and self._rig_path.is_file(),
                "camera_node": self.is_camera_node,
                "camera_profile": self._camera_profile.to_dict() if self._camera_profile else None,
                "camera_profile_path": (
                    str(self._camera_profile_path) if self._camera_profile_path is not None else None
                ),
                "camera_profile_error": self._camera_profile_error or self._rig_load_error,
                "machine_name": socket.gethostname(),
                "lan_addresses": self._lan_addresses,
                "health": {
                    "capture_live": capture_live,
                    "lan_enabled": server_running and self._server_host != "127.0.0.1",
                    "camera_verified": self._relay_camera_verified,
                    "player_verified": relay_running and not self._relay_dry_run,
                    "relay_phase": relay_phase,
                    "pose_live": pose_live,
                    "card_live": card_live,
                    "relay_error": self._relay_error,
                },
                "privacy": dict(PRIVACY_POLICY),
            }

    def shutdown(self) -> None:
        self.stop_relay()
        self.stop_server()
