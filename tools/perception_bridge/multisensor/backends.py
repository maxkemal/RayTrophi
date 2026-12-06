"""Optional sensor SDK adapters, MediaPipe pose estimator, and hero card extractor."""
from __future__ import annotations

import importlib.util
import math
import time
from typing import Any

import numpy as np

from .protocol import CardFrame
from .rig_schema import CameraRigEntry
from .sensor_adapter import (
    CameraObservation,
    OpenCvRgbAdapter,
    PersonObservation,
    PoseEstimator,
    SensorAdapter,
    SensorFrame,
)
from .synthetic import JOINTS, SyntheticSensorAdapter

_OPTIONAL_BACKENDS: tuple[str, ...] = (
    "cv2",
    "mediapipe",
    "pyrealsense2",
    "pyorbbecsdk",
    "numpy",
)

_MEDIAPIPE_DIRECT_JOINTS: tuple[tuple[str, int], ...] = (
    ("head", 0),
    ("l_shoulder", 11),
    ("r_shoulder", 12),
    ("l_elbow", 13),
    ("r_elbow", 14),
    ("l_wrist", 15),
    ("r_wrist", 16),
    ("l_hip", 23),
    ("r_hip", 24),
    ("l_knee", 25),
    ("r_knee", 26),
    ("l_ankle", 27),
    ("r_ankle", 28),
)


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _rotate_array(arr: np.ndarray, rotation_deg: int) -> np.ndarray:
    if rotation_deg == 0:
        return np.ascontiguousarray(arr)
    if rotation_deg == 90:
        return np.ascontiguousarray(np.rot90(arr, k=-1))
    if rotation_deg == 180:
        return np.ascontiguousarray(np.rot90(arr, k=2))
    if rotation_deg == 270:
        return np.ascontiguousarray(np.rot90(arr, k=1))
    raise ValueError(f"unsupported rotation_deg {rotation_deg!r}")


def _landmark_confidence(lm: Any) -> float:
    vis = getattr(lm, "visibility", None)
    pres = getattr(lm, "presence", None)
    vals = [float(v) for v in (vis, pres) if v is not None and math.isfinite(float(v))]
    if not vals:
        return 1.0
    return max(0.0, min(1.0, min(vals)))


def probe_available_backends() -> dict[str, bool]:
    """Probe availability of optional sensor/vision SDKs without importing them."""
    return {
        name: importlib.util.find_spec(name) is not None
        for name in _OPTIONAL_BACKENDS
    }


def sample_depth_median(
    depth_m: np.ndarray,
    u: float,
    v: float,
    radius: int = 2,
    min_m: float = 0.2,
    max_m: float = 10.0,
) -> float | None:
    """Return median valid depth in metres over a (2*radius+1) patch around (u, v)."""
    if not isinstance(depth_m, np.ndarray) or depth_m.ndim != 2:
        return None
    h, w = depth_m.shape
    if h == 0 or w == 0:
        return None
    if not (_is_finite_real(u) and _is_finite_real(v)):
        return None

    cx = max(0, min(w - 1, int(round(float(u)))))
    cy = max(0, min(h - 1, int(round(float(v)))))
    r = max(0, int(radius))

    x0 = max(0, cx - r)
    x1 = min(w, cx + r + 1)
    y0 = max(0, cy - r)
    y1 = min(h, cy + r + 1)

    patch = depth_m[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch >= min_m) & (patch <= max_m)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


class RealSenseRgbdAdapter(SensorAdapter):
    """Intel RealSense RGB-D adapter using lazy pyrealsense2 import."""

    def __init__(
        self,
        entry: CameraRigEntry,
        serial: str | None = None,
        fps: int = 30,
    ) -> None:
        if type(fps) is not int or fps <= 0:
            raise ValueError("fps must be a positive int")
        self._entry = entry
        self._serial = serial
        self._fps = fps
        self._rs: Any = None
        self._pipeline: Any = None
        self._align: Any = None
        self._depth_scale = 0.001
        self._frame_index = 0

    @property
    def camera_id(self) -> str:
        return self._entry.camera_id

    @property
    def kind(self) -> str:
        return "rgbd"

    def open(self) -> None:
        import pyrealsense2 as rs

        pipeline = rs.pipeline()
        config = rs.config()
        if self._serial is not None:
            config.enable_device(self._serial)

        w = self._entry.intrinsics.width
        h = self._entry.intrinsics.height
        config.enable_stream(rs.stream.color, w, h, rs.format.rgb8, self._fps)
        config.enable_stream(rs.stream.depth, w, h, rs.format.z16, self._fps)

        profile = pipeline.start(config)
        try:
            depth_sensor = profile.get_device().first_depth_sensor()
            self._depth_scale = float(depth_sensor.get_depth_scale())
        except Exception:
            self._depth_scale = 0.001

        self._rs = rs
        self._pipeline = pipeline
        self._align = rs.align(rs.stream.color)
        self._frame_index = 0

    def read(self) -> SensorFrame | None:
        if self._pipeline is None or self._align is None:
            raise RuntimeError("RealSenseRgbdAdapter must be opened before read()")

        frames = self._pipeline.wait_for_frames(timeout_ms=1000)
        if frames is None:
            return None

        aligned = self._align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None

        rgb = np.ascontiguousarray(np.asarray(color_frame.get_data()), dtype=np.uint8)
        units = (
            float(depth_frame.get_units())
            if hasattr(depth_frame, "get_units")
            else self._depth_scale
        )
        depth_raw = np.asarray(depth_frame.get_data(), dtype=np.float32)
        depth_m = np.ascontiguousarray(depth_raw * units, dtype=np.float32)

        if self._entry.rotation_deg != 0:
            rgb = _rotate_array(rgb, self._entry.rotation_deg)
            depth_m = _rotate_array(depth_m, self._entry.rotation_deg)

        idx = self._frame_index
        self._frame_index += 1
        return SensorFrame(
            camera_id=self._entry.camera_id,
            timestamp_ns=time.monotonic_ns(),
            frame_index=idx,
            intrinsics=self._entry.intrinsics,
            extrinsics_room=self._entry.extrinsics_room,
            rgb=rgb,
            depth_m=depth_m,
        )

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            finally:
                self._pipeline = None
                self._align = None


class OrbbecRgbdAdapter(SensorAdapter):
    """Orbbec RGB-D adapter using lazy pyorbbecsdk import."""

    def __init__(
        self,
        entry: CameraRigEntry,
        device_index: int = 0,
        fps: int = 30,
    ) -> None:
        if type(device_index) is not int or device_index < 0:
            raise ValueError("device_index must be a nonnegative int")
        if type(fps) is not int or fps <= 0:
            raise ValueError("fps must be a positive int")
        self._entry = entry
        self._device_index = device_index
        self._fps = fps
        self._ob: Any = None
        self._pipeline: Any = None
        self._align_filter: Any = None
        self._frame_index = 0

    @property
    def camera_id(self) -> str:
        return self._entry.camera_id

    @property
    def kind(self) -> str:
        return "rgbd"

    def _select_stream_profile(self, ob: Any, pipeline: Any, sensor_type: Any, fmt: Any) -> Any:
        profiles = pipeline.get_stream_profile_list(sensor_type)
        w = self._entry.intrinsics.width
        h = self._entry.intrinsics.height
        try:
            return profiles.get_video_stream_profile(w, h, fmt, self._fps)
        except Exception:
            return profiles.get_default_video_stream_profile()

    def open(self) -> None:
        import pyorbbecsdk as ob

        ctx = ob.Context()
        dev_list = ctx.query_devices()
        count = dev_list.get_count() if hasattr(dev_list, "get_count") else len(dev_list)
        if self._device_index >= count:
            raise RuntimeError(
                f"Orbbec device_index {self._device_index} out of range (found {count})"
            )
        device = (
            dev_list.get_device_by_index(self._device_index)
            if hasattr(dev_list, "get_device_by_index")
            else dev_list[self._device_index]
        )

        pipeline = ob.Pipeline(device)
        config = ob.Config()
        color_profile = self._select_stream_profile(
            ob, pipeline, ob.OBSensorType.COLOR_SENSOR, ob.OBFormat.RGB
        )
        depth_profile = self._select_stream_profile(
            ob, pipeline, ob.OBSensorType.DEPTH_SENSOR, ob.OBFormat.Y16
        )
        config.enable_stream(color_profile)
        config.enable_stream(depth_profile)

        align_filter = None
        if hasattr(ob, "AlignFilter") and hasattr(ob, "OBStreamType"):
            align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        elif hasattr(config, "set_align_mode") and hasattr(ob, "OBAlignMode"):
            config.set_align_mode(ob.OBAlignMode.SW_MODE)

        pipeline.start(config)
        self._ob = ob
        self._pipeline = pipeline
        self._align_filter = align_filter
        self._frame_index = 0

    def _decode_color_frame(self, color_frame: Any) -> np.ndarray:
        ch = int(color_frame.get_height())
        cw = int(color_frame.get_width())
        raw = np.asanyarray(color_frame.get_data())
        fmt = color_frame.get_format() if hasattr(color_frame, "get_format") else None
        ob = self._ob

        if ob is not None and fmt == getattr(ob.OBFormat, "MJPG", None):
            import cv2

            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("failed to decode Orbbec MJPG color frame")
            return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)

        arr = raw.reshape((ch, cw, 3)) if raw.ndim == 1 and raw.size == ch * cw * 3 else raw
        if ob is not None and fmt == getattr(ob.OBFormat, "BGR", None):
            arr = arr[:, :, ::-1]
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def _decode_depth_frame(self, depth_frame: Any) -> np.ndarray:
        dh = int(depth_frame.get_height())
        dw = int(depth_frame.get_width())
        scale = (
            float(depth_frame.get_depth_scale())
            if hasattr(depth_frame, "get_depth_scale")
            else 0.001
        )
        raw = np.asarray(depth_frame.get_data())
        if raw.dtype == np.uint8:
            u16 = np.frombuffer(raw.tobytes(), dtype=np.uint16).reshape((dh, dw))
        else:
            u16 = raw.reshape((dh, dw))
        return np.ascontiguousarray(u16.astype(np.float32) * scale, dtype=np.float32)

    def read(self) -> SensorFrame | None:
        if self._pipeline is None:
            raise RuntimeError("OrbbecRgbdAdapter must be opened before read()")

        frames = self._pipeline.wait_for_frames(1000)
        if frames is None:
            return None

        if self._align_filter is not None:
            frames = self._align_filter.process(frames)
            if frames is None:
                return None
            if hasattr(frames, "as_frame_set"):
                frames = frames.as_frame_set()

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if color_frame is None or depth_frame is None:
            return None

        rgb = self._decode_color_frame(color_frame)
        depth_m = self._decode_depth_frame(depth_frame)

        if self._entry.rotation_deg != 0:
            rgb = _rotate_array(rgb, self._entry.rotation_deg)
            depth_m = _rotate_array(depth_m, self._entry.rotation_deg)

        idx = self._frame_index
        self._frame_index += 1
        return SensorFrame(
            camera_id=self._entry.camera_id,
            timestamp_ns=time.monotonic_ns(),
            frame_index=idx,
            intrinsics=self._entry.intrinsics,
            extrinsics_room=self._entry.extrinsics_room,
            rgb=rgb,
            depth_m=depth_m,
        )

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            finally:
                self._pipeline = None
                self._align_filter = None


class MediaPipePoseEstimator(PoseEstimator):
    """MediaPipe PoseLandmarker wrapper emitting canonical CameraObservation."""

    def __init__(
        self,
        model_path: str,
        max_poses: int = 10,
        min_confidence: float = 0.5,
        output_masks: bool = False,
    ) -> None:
        if type(max_poses) is not int or max_poses <= 0:
            raise ValueError("max_poses must be a positive int")
        if not _is_finite_real(min_confidence) or not (0.0 <= float(min_confidence) <= 1.0):
            raise ValueError("min_confidence must be in [0, 1]")
        self._model_path = str(model_path)
        self._max_poses = max_poses
        self._min_confidence = float(min_confidence)
        self._output_masks = bool(output_masks)
        self._mp: Any = None
        self._landmarker: Any = None
        self._last_masks: list[np.ndarray | None] = []

    @property
    def last_masks(self) -> list[np.ndarray | None]:
        """Segmentation masks from the most recent estimate() call."""
        return list(self._last_masks)

    def _ensure_landmarker(self) -> None:
        if self._landmarker is not None:
            return
        import mediapipe as mp

        base_options = mp.tasks.BaseOptions(model_asset_path=self._model_path)
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=self._max_poses,
            min_pose_detection_confidence=self._min_confidence,
            min_pose_presence_confidence=self._min_confidence,
            min_tracking_confidence=self._min_confidence,
            output_segmentation_masks=self._output_masks,
        )
        self._mp = mp
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)

    def _map_landmarks(
        self,
        landmarks: Any,
        width: int,
        height: int,
    ) -> dict[str, tuple[float, float, float]]:
        joints_2d: dict[str, tuple[float, float, float]] = {}
        for name, idx in _MEDIAPIPE_DIRECT_JOINTS:
            lm = landmarks[idx]
            u = float(lm.x) * width
            v = float(lm.y) * height
            conf = _landmark_confidence(lm)
            joints_2d[name] = (u, v, conf)

        l_sh = joints_2d["l_shoulder"]
        r_sh = joints_2d["r_shoulder"]
        joints_2d["neck"] = (
            0.5 * (l_sh[0] + r_sh[0]),
            0.5 * (l_sh[1] + r_sh[1]),
            min(l_sh[2], r_sh[2]),
        )

        l_hip = joints_2d["l_hip"]
        r_hip = joints_2d["r_hip"]
        joints_2d["pelvis"] = (
            0.5 * (l_hip[0] + r_hip[0]),
            0.5 * (l_hip[1] + r_hip[1]),
            min(l_hip[2], r_hip[2]),
        )
        return joints_2d

    def estimate(self, frame: SensorFrame) -> CameraObservation:
        frame_kind = getattr(frame, "kind", "rgbd" if frame.depth_m is not None else "rgb")
        if frame.rgb is None:
            self._last_masks = []
            return CameraObservation(
                camera_id=frame.camera_id,
                timestamp_ns=frame.timestamp_ns,
                frame_index=frame.frame_index,
                kind=frame_kind,
                persons=[],
            )

        self._ensure_landmarker()
        rgb = np.ascontiguousarray(frame.rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]

        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        has_rgbd = frame_kind == "rgbd" and frame.depth_m is not None
        R = frame.extrinsics_room[:3, :3]
        t = frame.extrinsics_room[:3, 3]

        persons: list[PersonObservation] = []
        pose_landmarks = getattr(result, "pose_landmarks", None) or []
        for local_id, landmarks in enumerate(pose_landmarks):
            if len(landmarks) < 29:
                continue
            joints_2d = self._map_landmarks(landmarks, w, h)

            joints_3d_room: dict[str, tuple[float, float, float, float]] | None = None
            if has_rgbd and frame.depth_m is not None:
                joints_3d_room = {}
                for j in JOINTS:
                    u, v, conf = joints_2d[j]
                    if conf < self._min_confidence or not frame.intrinsics.in_frame(u, v):
                        continue
                    d_m = sample_depth_median(frame.depth_m, u, v)
                    if d_m is None:
                        continue
                    p_cam = frame.intrinsics.unproject_depth(u, v, d_m)
                    p_room = R @ p_cam + t
                    joints_3d_room[j] = (
                        float(p_room[0]),
                        float(p_room[1]),
                        float(p_room[2]),
                        float(conf),
                    )

            visible = [(u, v) for u, v, c in joints_2d.values() if c >= self._min_confidence]
            if not visible:
                visible = [(u, v) for u, v, c in joints_2d.values() if c > 0.0]
            if visible:
                us = [pt[0] for pt in visible]
                vs = [pt[1] for pt in visible]
                bbox: tuple[float, float, float, float] | None = (
                    min(us),
                    min(vs),
                    max(us),
                    max(vs),
                )
            else:
                bbox = None

            person_conf = sum(c for _, _, c in joints_2d.values()) / len(joints_2d)
            persons.append(
                PersonObservation(
                    local_id=local_id,
                    confidence=float(person_conf),
                    joints_2d=joints_2d,
                    joints_3d_room=joints_3d_room,
                    bbox=bbox,
                )
            )

        masks: list[np.ndarray | None] = []
        if self._output_masks:
            raw_masks = getattr(result, "segmentation_masks", None) or []
            for seg in raw_masks:
                arr = seg.numpy_view() if hasattr(seg, "numpy_view") else np.asarray(seg)
                arr = np.asarray(arr, dtype=np.float32)
                if arr.ndim == 3 and arr.shape[2] == 1:
                    arr = arr[:, :, 0]
                # Preserve MediaPipe's detection index even when a mask is unusable.
                masks.append(np.ascontiguousarray(arr, dtype=np.float32) if arr.ndim == 2 else None)
        self._last_masks = masks

        return CameraObservation(
            camera_id=frame.camera_id,
            timestamp_ns=frame.timestamp_ns,
            frame_index=frame.frame_index,
            kind=frame_kind,
            persons=persons,
        )


def _resize_mask_to_frame(mask: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    mh, mw = mask.shape[:2]
    if (mh, mw) == (target_h, target_w):
        return mask
    try:
        import cv2

        return np.asarray(
            cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
    except ImportError:
        ys = np.linspace(0, mh - 1, target_h, dtype=np.intp)
        xs = np.linspace(0, mw - 1, target_w, dtype=np.intp)
        return np.ascontiguousarray(mask[np.ix_(ys, xs)], dtype=np.float32)


def _downsample_card(
    rgba: np.ndarray,
    depth_crop: np.ndarray | None,
    max_side: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    ch, cw = rgba.shape[:2]
    if max(ch, cw) <= max_side:
        return rgba, depth_crop

    scale = max_side / float(max(ch, cw))
    new_w = max(1, min(max_side, int(round(cw * scale))))
    new_h = max(1, min(max_side, int(round(ch * scale))))
    try:
        import cv2

        resized_rgba = cv2.resize(rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)
        resized_rgba[resized_rgba[:, :, 3] == 0, :3] = 0
        resized_depth = (
            cv2.resize(depth_crop, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            if depth_crop is not None
            else None
        )
        return (
            np.ascontiguousarray(resized_rgba, dtype=np.uint8),
            np.ascontiguousarray(resized_depth, dtype=np.float32)
            if resized_depth is not None
            else None,
        )
    except ImportError:
        step = max(1, math.ceil(max(ch, cw) / max_side))
        resized_rgba = np.ascontiguousarray(rgba[::step, ::step], dtype=np.uint8)
        resized_depth = (
            np.ascontiguousarray(depth_crop[::step, ::step], dtype=np.float32)
            if depth_crop is not None
            else None
        )
        return resized_rgba, resized_depth


def _compute_card_anchor_and_height(person_pose: dict[str, Any]) -> tuple[float, float, float]:
    joints = person_pose.get("joints", {}) if isinstance(person_pose, dict) else {}
    valid_ankles: list[Any] = []
    for key in ("l_ankle", "r_ankle"):
        joint = joints.get(key)
        if (
            isinstance(joint, (list, tuple))
            and len(joint) >= 4
            and all(_is_finite_real(joint[i]) for i in range(4))
            and float(joint[3]) > 0.0
        ):
            valid_ankles.append(joint)

    if valid_ankles:
        anchor_x = sum(float(j[0]) for j in valid_ankles) / len(valid_ankles)
        anchor_z = sum(float(j[2]) for j in valid_ankles) / len(valid_ankles)
    else:
        pelvis = joints.get("pelvis")
        if (
            isinstance(pelvis, (list, tuple))
            and len(pelvis) >= 3
            and _is_finite_real(pelvis[0])
            and _is_finite_real(pelvis[2])
        ):
            anchor_x = float(pelvis[0])
            anchor_z = float(pelvis[2])
        else:
            anchor_x = 0.0
            anchor_z = 0.0

    head = joints.get("head")
    if (
        valid_ankles
        and isinstance(head, (list, tuple))
        and len(head) >= 4
        and _is_finite_real(head[1])
        and _is_finite_real(head[3])
        and float(head[3]) > 0.0
    ):
        min_ankle_y = min(float(j[1]) for j in valid_ankles)
        raw_height = float(head[1]) - min_ankle_y
        card_height = (
            max(0.3, min(3.2, raw_height))
            if math.isfinite(raw_height) and raw_height > 0.0
            else 1.2
        )
    else:
        card_height = 1.2

    return float(anchor_x), float(anchor_z), float(card_height)


def extract_hero_card(
    frame: SensorFrame,
    person_pose: dict,
    mask: np.ndarray,
    seq: int,
    max_side: int = 640,
    *,
    include_depth: bool = True,
) -> CardFrame | None:
    """Extract a cropped RGBA (and optional depth) hero CardFrame from a SensorFrame."""
    if frame.rgb is None or mask is None:
        return None
    if type(max_side) is not int or max_side <= 0:
        raise ValueError("max_side must be a positive int")

    rgb = np.asarray(frame.rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return None
    if rgb.shape[2] > 3:
        rgb = rgb[:, :, :3]
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return None

    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3 and m.shape[2] == 1:
        m = m[:, :, 0]
    if m.ndim != 2 or m.shape[0] == 0 or m.shape[1] == 0:
        return None
    if m.shape != (h, w):
        m = _resize_mask_to_frame(m, h, w)

    alpha = np.uint8(np.clip((m - 0.35) / 0.45, 0.0, 1.0) * 255.0)
    fg = np.argwhere(alpha > 0)
    if fg.size == 0:
        return None

    y0 = int(fg[:, 0].min())
    x0 = int(fg[:, 1].min())
    y1 = int(fg[:, 0].max()) + 1
    x1 = int(fg[:, 1].max()) + 1

    alpha_crop = alpha[y0:y1, x0:x1]
    ch, cw = alpha_crop.shape[:2]
    rgba = np.empty((ch, cw, 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb[y0:y1, x0:x1]
    rgba[:, :, 3] = alpha_crop
    rgba[alpha_crop == 0, :3] = 0

    depth_crop: np.ndarray | None = None
    if include_depth and frame.depth_m is not None:
        depth_crop = np.array(frame.depth_m[y0:y1, x0:x1], dtype=np.float32, copy=True)
        invalid = ~np.isfinite(depth_crop) | (depth_crop < 0.0) | (depth_crop > 10000.0)
        if np.any(invalid):
            depth_crop[invalid] = 0.0

    rgba, depth_crop = _downsample_card(rgba, depth_crop, max_side)
    anchor_x, anchor_z, card_height = _compute_card_anchor_and_height(person_pose)

    return CardFrame(
        seq=seq,
        anchor_x=anchor_x,
        anchor_z=anchor_z,
        card_height=card_height,
        rgba=rgba,
        depth_m=depth_crop,
    )


def create_adapter(
    entry: CameraRigEntry,
    driver: str,
    source: Any = 0,
    fps: int = 30,
) -> SensorAdapter:
    """Instantiate a SensorAdapter for the given driver name."""
    if not isinstance(driver, str):
        raise ValueError(f"driver must be a string, got {driver!r}")
    key = driver.strip().lower()
    if key == "opencv":
        return OpenCvRgbAdapter(entry, source=source)
    if key == "realsense":
        serial = source if isinstance(source, str) and source else None
        return RealSenseRgbdAdapter(entry, serial=serial, fps=fps)
    if key == "orbbec":
        dev_idx = source if type(source) is int else 0
        return OrbbecRgbdAdapter(entry, device_index=dev_idx, fps=fps)
    if key == "synthetic":
        return SyntheticSensorAdapter(entry, fps=fps)
    raise ValueError(f"unknown sensor driver {driver!r}")
