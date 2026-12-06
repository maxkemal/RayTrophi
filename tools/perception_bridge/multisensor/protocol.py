"""Cross-platform binary and JSON framing for multi-sensor pose and card streams."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import platform
import struct
from typing import Any
import zlib

import numpy as np

try:
    from ..schema import validate_pose
except ImportError:
    from schema import validate_pose

from .rig_schema import RoomRig

PROTOCOL_VERSION = 1
POSE_MAGIC = b"RTP1"
CARD_MAGIC = b"RTC1"
CARD_BATCH_MAGIC = b"RTC2"
MAX_POSE_DATAGRAM_BYTES = 60000
CARD_FLAG_HAS_DEPTH = 0x01
CARD_FLAG_ZLIB = 0x02

POSE_HEADER = struct.Struct("<4sB3xQ")
CARD_HEADER = struct.Struct("<4sBB2xQfffHHI")
CARD_BATCH_HEADER = struct.Struct("<4sBB2xQHI")
CARD_BATCH_ITEM_HEADER = struct.Struct("<iI")

_MAX_CARD_SIDE = 1024
_MAX_CARD_PAYLOAD_BYTES = 16 * 1024 * 1024
_MAX_CARD_BATCH_CARDS = 10
_MAX_CARD_BATCH_PAYLOAD_BYTES = _MAX_CARD_PAYLOAD_BYTES * _MAX_CARD_BATCH_CARDS
_KNOWN_CARD_FLAGS = CARD_FLAG_HAS_DEPTH | CARD_FLAG_ZLIB


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass
class Capabilities:
    """Sender rig capabilities advertised over the control channel."""

    camera_count: int
    kinds: tuple[str, ...]
    has_depth: bool
    supports_card: bool
    hero_camera_id: str
    room_bounds: dict[str, Any]
    platform_name: str = ""

    def __post_init__(self) -> None:
        if type(self.camera_count) is not int or self.camera_count < 0:
            raise ValueError("camera_count must be a nonnegative int")
        if isinstance(self.kinds, (str, bytes)):
            raise ValueError("kinds must be a sequence of camera kind strings")
        self.kinds = tuple(str(kind) for kind in self.kinds)
        if type(self.has_depth) is not bool:
            raise ValueError("has_depth must be a bool")
        if type(self.supports_card) is not bool:
            raise ValueError("supports_card must be a bool")
        if not isinstance(self.hero_camera_id, str) or not self.hero_camera_id.strip():
            raise ValueError("hero_camera_id must be a non-empty string")
        if not isinstance(self.room_bounds, dict):
            raise ValueError("room_bounds must be a dict")
        self.room_bounds = dict(self.room_bounds)
        if not isinstance(self.platform_name, str):
            raise ValueError("platform_name must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_count": self.camera_count,
            "kinds": list(self.kinds),
            "has_depth": self.has_depth,
            "supports_card": self.supports_card,
            "hero_camera_id": self.hero_camera_id,
            "room_bounds": dict(self.room_bounds),
            "platform_name": self.platform_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Capabilities:
        if not isinstance(data, dict):
            raise ValueError("capabilities data must be a dict")
        required = (
            "camera_count",
            "kinds",
            "has_depth",
            "supports_card",
            "hero_camera_id",
            "room_bounds",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"capabilities missing required fields: {missing}")
        kinds = data["kinds"]
        if isinstance(kinds, (str, bytes)) or not isinstance(kinds, (list, tuple)):
            raise ValueError("capabilities kinds must be a list or tuple of strings")
        return cls(
            camera_count=data["camera_count"],
            kinds=tuple(kinds),
            has_depth=data["has_depth"],
            supports_card=data["supports_card"],
            hero_camera_id=data["hero_camera_id"],
            room_bounds=data["room_bounds"],
            platform_name=data.get("platform_name", ""),
        )

    @classmethod
    def from_rig(cls, rig: RoomRig, supports_card: bool = True) -> Capabilities:
        if not isinstance(rig, RoomRig):
            raise ValueError("rig must be a RoomRig instance")
        if type(supports_card) is not bool:
            raise ValueError("supports_card must be a bool")
        enabled = rig.enabled_cameras()
        kinds = tuple(entry.kind for entry in enabled)
        has_depth = any(entry.kind == "rgbd" for entry in enabled)
        plat = platform.platform() or f"{platform.system()}-{platform.machine()}"
        return cls(
            camera_count=len(enabled),
            kinds=kinds,
            has_depth=has_depth,
            supports_card=supports_card,
            hero_camera_id=rig.hero_camera_id,
            room_bounds=rig.room_bounds.to_dict(),
            platform_name=plat,
        )


@dataclass
class CardFrame:
    """RGBA (and optional metric depth) billboard card frame."""

    seq: int
    anchor_x: float
    anchor_z: float
    card_height: float
    rgba: np.ndarray
    depth_m: np.ndarray | None = None

    def __post_init__(self) -> None:
        if type(self.seq) is not int or not (0 <= self.seq <= 0xFFFFFFFFFFFFFFFF):
            raise ValueError("seq must be a nonnegative uint64 int")
        for name in ("anchor_x", "anchor_z", "card_height"):
            val = getattr(self, name)
            if not _is_finite_real(val):
                raise ValueError(f"{name} must be a finite float")
            setattr(self, name, float(val))
        if not (0.1 <= self.card_height <= 5.0):
            raise ValueError("card_height must be in [0.1, 5.0] metres")

        if not isinstance(self.rgba, np.ndarray):
            raise ValueError("rgba must be a numpy.ndarray")
        if self.rgba.ndim != 3 or self.rgba.shape[2] != 4:
            raise ValueError(f"rgba must have shape (H, W, 4), got {self.rgba.shape}")
        if self.rgba.dtype != np.uint8:
            raise ValueError(f"rgba must have dtype uint8, got {self.rgba.dtype}")
        h, w = self.rgba.shape[:2]
        if not (1 <= h <= _MAX_CARD_SIDE and 1 <= w <= _MAX_CARD_SIDE):
            raise ValueError(f"rgba dimensions must be in 1..{_MAX_CARD_SIDE}, got {(h, w)}")
        self.rgba = np.ascontiguousarray(self.rgba, dtype=np.uint8)

        if self.depth_m is not None:
            if not isinstance(self.depth_m, np.ndarray):
                raise ValueError("depth_m must be a numpy.ndarray or None")
            if self.depth_m.shape != (h, w):
                raise ValueError(f"depth_m must have shape {(h, w)}, got {self.depth_m.shape}")
            depth = np.ascontiguousarray(self.depth_m, dtype="<f4")
            if not np.all(np.isfinite(depth)):
                raise ValueError("depth_m must contain only finite values")
            if np.any((depth < 0.0) | (depth > 10000.0)):
                raise ValueError("depth_m values must be in [0.0, 10000.0] metres")
            self.depth_m = depth


@dataclass
class CardBatch:
    """An atomic set of tracked card frames for one capture sequence."""

    seq: int
    cards: Any

    def __post_init__(self) -> None:
        if type(self.seq) is not int or not (0 <= self.seq <= 0xFFFFFFFFFFFFFFFF):
            raise ValueError("seq must be a nonnegative uint64 int")
        if isinstance(self.cards, (str, bytes, bytearray)):
            raise ValueError("cards must be a sequence of (track_id, CardFrame) pairs")
        try:
            cards = list(self.cards)
        except TypeError as exc:
            raise ValueError("cards must be a sequence of (track_id, CardFrame) pairs") from exc
        if len(cards) > _MAX_CARD_BATCH_CARDS:
            raise ValueError(f"cards may contain at most {_MAX_CARD_BATCH_CARDS} entries")
        seen: set[int] = set()
        normalized: list[tuple[int, CardFrame]] = []
        for item in cards:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("each card entry must be (track_id, CardFrame)")
            track_id, card = item
            if type(track_id) is not int or not (0 <= track_id <= 0x7FFFFFFF):
                raise ValueError("track_id must be a nonnegative int32")
            if track_id in seen:
                raise ValueError(f"duplicate track_id {track_id}")
            if not isinstance(card, CardFrame):
                raise ValueError("each card entry must contain a CardFrame")
            seen.add(track_id)
            normalized.append((track_id, card))
        self.cards = tuple(normalized)


def encode_pose_datagram(pose_packet: dict[str, Any], seq: int) -> bytes:
    """Encode and validate a pose packet into a UDP datagram."""
    if type(seq) is not int or not (0 <= seq <= 0xFFFFFFFFFFFFFFFF):
        raise ValueError("seq must be a nonnegative uint64 int")
    validate_pose(pose_packet)
    payload = json.dumps(pose_packet, separators=(",", ":"), allow_nan=False).encode("utf-8")
    datagram = POSE_HEADER.pack(POSE_MAGIC, PROTOCOL_VERSION, seq) + payload
    if len(datagram) > MAX_POSE_DATAGRAM_BYTES:
        raise ValueError(
            f"pose datagram size {len(datagram)} exceeds limit {MAX_POSE_DATAGRAM_BYTES}"
        )
    return datagram


def decode_pose_datagram(data: bytes) -> tuple[int, dict[str, Any]]:
    """Decode and validate a pose UDP datagram into (seq, pose_packet)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("data must be bytes-like")
    if len(data) < POSE_HEADER.size:
        raise ValueError("pose datagram shorter than header")
    magic, version, seq = POSE_HEADER.unpack_from(data, 0)
    if magic != POSE_MAGIC:
        raise ValueError(f"invalid pose magic {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ValueError(f"unsupported pose protocol version {version}")
    try:
        text = bytes(memoryview(data)[POSE_HEADER.size:]).decode("utf-8")
        packet = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("corrupt pose datagram JSON payload") from exc
    validate_pose(packet)
    return seq, packet


def encode_card_frame(card: CardFrame, compress_level: int = 1) -> bytes:
    """Encode a CardFrame into a framed binary message with optional zlib compression."""
    if not isinstance(card, CardFrame):
        raise ValueError("card must be a CardFrame instance")
    if type(compress_level) is not int or not (0 <= compress_level <= 9):
        raise ValueError("compress_level must be an int in 0..9")

    h, w = card.rgba.shape[:2]
    raw_parts = [np.ascontiguousarray(card.rgba, dtype=np.uint8).tobytes()]
    flags = 0
    if card.depth_m is not None:
        flags |= CARD_FLAG_HAS_DEPTH
        raw_parts.append(np.ascontiguousarray(card.depth_m, dtype="<f4").tobytes())
    raw_payload = b"".join(raw_parts)

    if compress_level > 0:
        payload = zlib.compress(raw_payload, level=compress_level)
        flags |= CARD_FLAG_ZLIB
    else:
        payload = raw_payload

    header = CARD_HEADER.pack(
        CARD_MAGIC,
        PROTOCOL_VERSION,
        flags,
        card.seq,
        card.anchor_x,
        card.anchor_z,
        card.card_height,
        w,
        h,
        len(payload),
    )
    if len(payload) > _MAX_CARD_PAYLOAD_BYTES:
        raise ValueError(f"card payload exceeds limit {_MAX_CARD_PAYLOAD_BYTES}")
    return header + payload


def decode_card_frame(data: bytes) -> CardFrame:
    """Decode and validate a framed binary CardFrame message."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("data must be bytes-like")
    if len(data) < CARD_HEADER.size:
        raise ValueError("card frame shorter than header")

    magic, version, flags, seq, anchor_x, anchor_z, card_height, w, h, payload_len = (
        CARD_HEADER.unpack_from(data, 0)
    )
    if magic != CARD_MAGIC:
        raise ValueError(f"invalid card magic {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ValueError(f"unsupported card protocol version {version}")
    if flags & ~_KNOWN_CARD_FLAGS:
        raise ValueError(f"unsupported card flags {flags:#x}")
    if not (1 <= w <= _MAX_CARD_SIDE and 1 <= h <= _MAX_CARD_SIDE):
        raise ValueError(f"card dimensions out of range: {(w, h)}")
    if len(data) != CARD_HEADER.size + payload_len:
        raise ValueError(
            f"card payload length mismatch: expected {CARD_HEADER.size + payload_len}, "
            f"got {len(data)}"
        )

    payload = bytes(memoryview(data)[CARD_HEADER.size:])
    if flags & CARD_FLAG_ZLIB:
        try:
            raw_payload = zlib.decompress(payload)
        except zlib.error as exc:
            raise ValueError("corrupt compressed card payload") from exc
    else:
        raw_payload = payload

    rgba_bytes = w * h * 4
    has_depth = bool(flags & CARD_FLAG_HAS_DEPTH)
    expected_bytes = rgba_bytes + (w * h * 4 if has_depth else 0)
    if len(raw_payload) != expected_bytes:
        raise ValueError(
            f"decompressed card payload size {len(raw_payload)} != expected {expected_bytes}"
        )

    rgba = np.frombuffer(raw_payload, dtype=np.uint8, count=rgba_bytes).reshape((h, w, 4)).copy()
    depth_m: np.ndarray | None = None
    if has_depth:
        depth_m = (
            np.frombuffer(raw_payload, dtype="<f4", count=w * h, offset=rgba_bytes)
            .reshape((h, w))
            .astype(np.float32, copy=True)
        )

    return CardFrame(
        seq=seq,
        anchor_x=anchor_x,
        anchor_z=anchor_z,
        card_height=card_height,
        rgba=rgba,
        depth_m=depth_m,
    )


def read_exact(sock: Any, n: int, *, frame_started: bool = False) -> bytes | None:
    """Read exactly n bytes from sock.

    Returns None on clean EOF before any bytes are received.
    Raises ValueError on truncated mid-frame EOF.
    If TimeoutError (including socket.timeout) occurs before any bytes are read,
    it is propagated so receiver loops can check stop flags. Once a frame has
    started, reading continues until the requested bytes or closure.
    """
    if type(n) is not int or n < 0:
        raise ValueError("n must be a nonnegative int")
    if n == 0:
        return b""

    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except TimeoutError:
            if len(buf) == 0 and not frame_started:
                raise
            continue
        if not chunk:
            if len(buf) == 0:
                return None
            raise ValueError(f"truncated stream: expected {n} bytes, got {len(buf)}")
        buf.extend(chunk)
    return bytes(buf)


def read_card_frame_from_socket(sock: Any) -> CardFrame | None:
    """Read and decode a single CardFrame from a stream socket.

    Returns None on clean EOF before the header; propagates TimeoutError when
    a timeout occurs before any header byte is received.
    """
    header_bytes = read_exact(sock, CARD_HEADER.size)
    if header_bytes is None:
        return None

    magic, version, flags, _seq, _ax, _az, _ch, w, h, payload_len = CARD_HEADER.unpack(
        header_bytes
    )
    if magic != CARD_MAGIC:
        raise ValueError(f"invalid card magic {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ValueError(f"unsupported card protocol version {version}")
    if flags & ~_KNOWN_CARD_FLAGS:
        raise ValueError(f"unsupported card flags {flags:#x}")
    if not (1 <= w <= _MAX_CARD_SIDE and 1 <= h <= _MAX_CARD_SIDE):
        raise ValueError(f"card dimensions out of range: {(w, h)}")
    if payload_len > _MAX_CARD_PAYLOAD_BYTES:
        raise ValueError(f"card payload length {payload_len} exceeds limit {_MAX_CARD_PAYLOAD_BYTES}")

    payload_bytes = read_exact(sock, payload_len)
    if payload_bytes is None:
        raise ValueError("unexpected EOF while reading card payload")
    return decode_card_frame(header_bytes + payload_bytes)


def encode_card_batch(batch: CardBatch, compress_level: int = 1) -> bytes:
    """Encode an atomic RTC2 batch. Empty batches are valid and clear the receiver."""
    if not isinstance(batch, CardBatch):
        raise ValueError("batch must be a CardBatch instance")
    payload_parts: list[bytes] = []
    for track_id, card in batch.cards:
        frame = encode_card_frame(card, compress_level=compress_level)
        payload_parts.append(CARD_BATCH_ITEM_HEADER.pack(track_id, len(frame)))
        payload_parts.append(frame)
    payload = b"".join(payload_parts)
    if len(payload) > _MAX_CARD_BATCH_PAYLOAD_BYTES:
        raise ValueError(f"card batch payload exceeds limit {_MAX_CARD_BATCH_PAYLOAD_BYTES}")
    return CARD_BATCH_HEADER.pack(
        CARD_BATCH_MAGIC,
        PROTOCOL_VERSION,
        0,
        batch.seq,
        len(batch.cards),
        len(payload),
    ) + payload


def decode_card_batch(data: bytes) -> CardBatch:
    """Decode and validate one complete RTC2 batch with no trailing bytes."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("data must be bytes-like")
    if len(data) < CARD_BATCH_HEADER.size:
        raise ValueError("card batch shorter than header")
    magic, version, flags, seq, card_count, payload_len = CARD_BATCH_HEADER.unpack_from(data, 0)
    if magic != CARD_BATCH_MAGIC:
        raise ValueError(f"invalid card batch magic {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ValueError(f"unsupported card batch protocol version {version}")
    if flags != 0:
        raise ValueError(f"unsupported card batch flags {flags:#x}")
    if card_count > _MAX_CARD_BATCH_CARDS:
        raise ValueError(f"card batch contains too many cards: {card_count}")
    if payload_len > _MAX_CARD_BATCH_PAYLOAD_BYTES:
        raise ValueError(f"card batch payload exceeds limit {_MAX_CARD_BATCH_PAYLOAD_BYTES}")
    if len(data) != CARD_BATCH_HEADER.size + payload_len:
        raise ValueError("card batch payload length mismatch")
    payload = memoryview(data)[CARD_BATCH_HEADER.size:]
    offset = 0
    cards: list[tuple[int, CardFrame]] = []
    seen: set[int] = set()
    for _ in range(card_count):
        if offset + CARD_BATCH_ITEM_HEADER.size > len(payload):
            raise ValueError("truncated card batch item header")
        track_id, frame_len = CARD_BATCH_ITEM_HEADER.unpack_from(payload, offset)
        offset += CARD_BATCH_ITEM_HEADER.size
        if track_id < 0 or track_id in seen:
            raise ValueError("invalid or duplicate card batch track_id")
        if frame_len > _MAX_CARD_PAYLOAD_BYTES + CARD_HEADER.size:
            raise ValueError("card batch frame exceeds limit")
        end = offset + frame_len
        if end > len(payload):
            raise ValueError("truncated card batch frame")
        cards.append((track_id, decode_card_frame(payload[offset:end])))
        seen.add(track_id)
        offset = end
    if offset != len(payload):
        raise ValueError("trailing garbage in card batch payload")
    return CardBatch(seq=seq, cards=cards)


def read_card_message_from_socket(sock: Any) -> CardFrame | CardBatch | None:
    """Read either a legacy RTC1 frame or an RTC2 batch from a stream socket."""
    magic = read_exact(sock, 4)
    if magic is None:
        return None
    if magic == CARD_MAGIC:
        rest = read_exact(sock, CARD_HEADER.size - 4, frame_started=True)
        if rest is None:
            raise ValueError("unexpected EOF while reading card header")
        header = magic + rest
        _magic, version, flags, _seq, _ax, _az, _ch, w, h, payload_len = CARD_HEADER.unpack(header)
        if version != PROTOCOL_VERSION or flags & ~_KNOWN_CARD_FLAGS:
            raise ValueError("invalid RTC1 card header")
        if not (1 <= w <= _MAX_CARD_SIDE and 1 <= h <= _MAX_CARD_SIDE):
            raise ValueError("card dimensions out of range")
        if payload_len > _MAX_CARD_PAYLOAD_BYTES:
            raise ValueError("card payload exceeds limit")
        payload = read_exact(sock, payload_len, frame_started=True)
        if payload is None:
            raise ValueError("unexpected EOF while reading card payload")
        return decode_card_frame(header + payload)
    if magic == CARD_BATCH_MAGIC:
        rest = read_exact(sock, CARD_BATCH_HEADER.size - 4, frame_started=True)
        if rest is None:
            raise ValueError("unexpected EOF while reading card batch header")
        header = magic + rest
        _magic, version, flags, _seq, count, payload_len = CARD_BATCH_HEADER.unpack(header)
        if version != PROTOCOL_VERSION or flags != 0 or count > _MAX_CARD_BATCH_CARDS:
            raise ValueError("invalid RTC2 card batch header")
        if payload_len > _MAX_CARD_BATCH_PAYLOAD_BYTES:
            raise ValueError("card batch payload exceeds limit")
        payload = read_exact(sock, payload_len, frame_started=True)
        if payload is None:
            raise ValueError("unexpected EOF while reading card batch payload")
        return decode_card_batch(header + payload)
    raise ValueError(f"invalid card message magic {magic!r}")


def encode_control_message(msg: dict[str, Any]) -> bytes:
    """Encode a control JSON object as a single newline-delimited UTF-8 line."""
    if not isinstance(msg, dict):
        raise ValueError("control message must be a dict")
    return json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"


def decode_control_message(line: bytes | str) -> dict[str, Any]:
    """Decode one newline-delimited UTF-8 JSON control message dict."""
    if isinstance(line, (bytes, bytearray)):
        try:
            text = bytes(line).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("invalid UTF-8 in control message") from exc
    elif isinstance(line, str):
        text = line
    else:
        raise ValueError("control line must be bytes or str")

    stripped = text.strip()
    if not stripped:
        raise ValueError("empty control message")
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid JSON in control message") from exc
    if not isinstance(obj, dict):
        raise ValueError("control message must be a JSON object")
    return obj
