"""Sensor adapter, pose estimator, and observation data structures."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from .rig_schema import CameraRigEntry, PinholeIntrinsics


@dataclass
class SensorFrame:
    """Single synchronised sensor capture from one camera."""

    camera_id: str
    timestamp_ns: int
    frame_index: int
    intrinsics: PinholeIntrinsics
    extrinsics_room: np.ndarray
    rgb: np.ndarray | None = None
    depth_m: np.ndarray | None = None


@dataclass
class PersonObservation:
    """Single-camera 2D (and optional metric 3D) skeleton detection."""

    local_id: int
    confidence: float
    joints_2d: dict[str, tuple[float, float, float]]
    joints_3d_room: dict[str, tuple[float, float, float, float]] | None = None
    bbox: tuple[float, float, float, float] | None = None


@dataclass
class CameraObservation:
    """Per-frame detections emitted by a PoseEstimator for one camera."""

    camera_id: str
    timestamp_ns: int
    frame_index: int
    kind: str
    persons: list[PersonObservation]


@dataclass
class StreamConfig:
    """Output stream configuration for multi-sensor pipelines."""

    want_skeleton: bool = True
    want_card: bool = False
    card_max_side: int = 640
    card_fps: int = 30


class SensorAdapter(ABC):
    """Abstract frame source for RGB or RGB-D cameras."""

    @property
    @abstractmethod
    def camera_id(self) -> str:
        """Unique camera identifier matching the rig entry."""

    @property
    @abstractmethod
    def kind(self) -> str:
        """Sensor kind ('rgb' or 'rgbd')."""

    @abstractmethod
    def open(self) -> None:
        """Open the underlying sensor or video stream."""

    @abstractmethod
    def read(self) -> SensorFrame | None:
        """Read the next frame, or None on end-of-stream / unavailable frame."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying sensor resources."""

    def __enter__(self) -> SensorAdapter:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class PoseEstimator(ABC):
    """Abstract single-camera pose estimator consuming SensorFrame."""

    @abstractmethod
    def estimate(self, frame: SensorFrame) -> CameraObservation:
        """Run pose estimation on one sensor frame."""


class OpenCvRgbAdapter(SensorAdapter):
    """Cross-platform OpenCV VideoCapture adapter with lazy cv2 import."""

    def __init__(self, entry: CameraRigEntry, source: int | str = 0) -> None:
        self._entry = entry
        self._source = source
        self._cap: Any = None
        self._cv2: Any = None
        self._frame_index = 0

    @property
    def camera_id(self) -> str:
        return self._entry.camera_id

    @property
    def kind(self) -> str:
        return "rgb"

    def open(self) -> None:
        import cv2

        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"failed to open OpenCV video source {self._source!r}")
        self._cv2 = cv2
        self._cap = cap
        self._frame_index = 0

    def read(self) -> SensorFrame | None:
        if self._cap is None or self._cv2 is None:
            raise RuntimeError("OpenCvRgbAdapter must be opened before read()")
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        idx = self._frame_index
        self._frame_index += 1
        return SensorFrame(
            camera_id=self._entry.camera_id,
            timestamp_ns=time.monotonic_ns(),
            frame_index=idx,
            intrinsics=self._entry.intrinsics,
            extrinsics_room=self._entry.extrinsics_room,
            rgb=rgb,
            depth_m=None,
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
