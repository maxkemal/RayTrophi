"""Memory-only snapshots from the capture loop, independent of Player streams."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import math
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np

from .protocol import CardFrame
from .rig_schema import RoomRig
from .sensor_adapter import CameraObservation

_CARD_LEASE_SECONDS = 2.0
_CARD_PERIOD_SECONDS = 0.2
_MAX_PREVIEW_SIDE = 720


def _image_data(image: np.ndarray, extension: str) -> str | None:
    try:
        import cv2
    except ImportError:
        return None
    height, width = image.shape[:2]
    scale = min(1.0, _MAX_PREVIEW_SIDE / max(width, height))
    if scale < 1.0:
        image = cv2.resize(
            image, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    if extension == ".jpg":
        conversion = cv2.COLOR_RGB2BGR
        arguments = [cv2.IMWRITE_JPEG_QUALITY, 76]
    else:
        conversion = cv2.COLOR_RGBA2BGRA
        arguments = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    ok, encoded = cv2.imencode(extension, cv2.cvtColor(image, conversion), arguments)
    return base64.b64encode(encoded).decode("ascii") if ok else None


@dataclass(frozen=True)
class CameraSnapshot:
    observation: CameraObservation
    width: int
    height: int
    rgb: np.ndarray | None
    captured_at: float


class LiveMonitor:
    """Keep one fused sample, one frame per camera and one optional card per run."""

    def __init__(self, mode: str = "idle") -> None:
        self._lock = threading.Lock()
        self.session = uuid4().hex
        self.mode = mode
        self._pose: tuple[float, RoomRig, dict[str, Any]] | None = None
        self._cameras: dict[str, CameraSnapshot] = {}
        self._card: tuple[int, float, str, CardFrame] | None = None
        self._card_id = 0
        self._card_sampled_at = float("-inf")
        self._card_requested_until = 0.0

    def record_pose(self, pose: dict[str, Any], rig: RoomRig) -> None:
        with self._lock:
            self._pose = time.monotonic(), rig, pose

    def record_camera(
        self, observation: CameraObservation, width: int, height: int,
        rgb: np.ndarray | None = None,
    ) -> None:
        if rgb is not None:
            height, width = rgb.shape[:2]
        snapshot = CameraSnapshot(observation, width, height, rgb, time.monotonic())
        with self._lock:
            self._cameras[observation.camera_id] = snapshot

    def card_due(self, now: float) -> bool:
        with self._lock:
            if now > self._card_requested_until:
                self._card = None
                return False
            return now - self._card_sampled_at >= _CARD_PERIOD_SECONDS

    def record_card(self, camera_id: str, card: CardFrame | None, now: float) -> None:
        with self._lock:
            self._card_sampled_at = now
            if card is None:
                self._card = None
                return
            self._card_id += 1
            self._card = self._card_id, now, camera_id, card

    def pose_payload(self, rig: RoomRig, calibration_revision: int) -> dict[str, Any]:
        with self._lock:
            pose_sample = self._pose
            captured_at = {camera: frame.captured_at for camera, frame in self._cameras.items()}
        now = time.monotonic()
        if pose_sample is None or pose_sample[1] is not rig:
            pose, age = None, None
        else:
            pose, age = pose_sample[2], now - pose_sample[0]
        cameras = []
        for camera in rig.cameras:
            timestamp = captured_at.get(camera.camera_id)
            cameras.append({
                "camera_id": camera.camera_id,
                "kind": camera.kind,
                "enabled": camera.enabled,
                "center": camera.camera_center_room().tolist(),
                "forward": camera.extrinsics_room[:3, 2].tolist(),
                "age_seconds": max(0, now - timestamp) if timestamp is not None else None,
            })
        return {
            "session": self.session,
            "mode": self.mode,
            "age_seconds": age,
            "pose": pose,
            "room_bounds": rig.room_bounds.to_dict(),
            "cameras": cameras,
            "hero_camera_id": rig.hero_camera_id,
            "calibration_revision": calibration_revision,
        }

    def camera_payload(self, camera_id: str) -> dict[str, Any]:
        with self._lock:
            sample = self._cameras.get(camera_id)
        if sample is None:
            return {"camera_id": camera_id, "frame": None}
        age = time.monotonic() - sample.captured_at
        people = [
            {
                "local_id": int(person.local_id),
                "confidence": float(person.confidence),
                "joints": {
                    name: [float(value) for value in joint]
                    for name, joint in person.joints_2d.items()
                    if all(math.isfinite(value) for value in joint)
                },
            }
            for person in sample.observation.persons
            if math.isfinite(person.confidence)
        ]
        return {
            "camera_id": camera_id,
            "session": self.session,
            "mode": self.mode,
            "seq": sample.observation.frame_index,
            "age_seconds": age,
            "width": sample.width,
            "height": sample.height,
            "image_jpeg": _image_data(sample.rgb, ".jpg") if sample.rgb is not None else None,
            "persons": people,
        }

    def card_payload(self, camera_id: str) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._card_requested_until = now + _CARD_LEASE_SECONDS
            sample = self._card
        if sample is None or sample[2] != camera_id or now - sample[1] > _CARD_LEASE_SECONDS:
            return {"camera_id": camera_id, "card": None}
        identifier, captured_at, _, card = sample
        png = _image_data(card.rgba, ".png")
        if png is None:
            return {"camera_id": camera_id, "card": None}
        return {
            "camera_id": camera_id,
            "session": self.session,
            "seq": identifier,
            "age_seconds": now - captured_at,
            "png": png,
            "anchor_x": card.anchor_x,
            "anchor_z": card.anchor_z,
            "card_height": card.card_height,
        }
