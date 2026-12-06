"""Publish up to ten RGBA8 tracked cards through a Windows shared mapping.

The encoder is deliberately independent of the Windows publisher so protocol tests can
run on every development host.  The optional v1 mirror is only constructed when asked
for; this lets newer readers use the v2 mapping without taking the legacy writer lock.
"""

import ctypes
import math
import mmap
import struct
import time

if __package__:
    from .multisensor.protocol import CardBatch, CardFrame
else:
    from multisensor.protocol import CardBatch, CardFrame


MAX_SIDE = 640
MAX_CARDS = 10
FRAME_MAP = r"Local\RayTrophiVideoCards.v2"
FRAME_LOCK = FRAME_MAP + ".lock"
WRITER_LOCK = FRAME_MAP + ".writer"
MAGIC = 0x32435652  # RVC2
HEADER = struct.Struct("<QQII")
ENTRY = struct.Struct("<IHHfffII")
TABLE_SIZE = ENTRY.size * MAX_CARDS
PAYLOAD_CAPACITY = MAX_CARDS * MAX_SIDE * MAX_SIDE * 4
MAPPING_SIZE = HEADER.size + TABLE_SIZE + PAYLOAD_CAPACITY


def _validate_batch(batch: CardBatch) -> list[tuple[int, CardFrame]]:
    if not isinstance(batch, CardBatch):
        raise ValueError("batch must be a CardBatch")
    if type(batch.seq) is not int or not 0 <= batch.seq <= 0xFFFFFFFFFFFFFFFF:
        raise ValueError("batch seq must be a nonnegative uint64 int")
    if len(batch.cards) > MAX_CARDS:
        raise ValueError(f"batch contains more than {MAX_CARDS} cards")

    seen: set[int] = set()
    validated: list[tuple[int, CardFrame]] = []
    payload_total = 0
    for item in batch.cards:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("each card must be a (track_id, CardFrame) pair")
        track_id, card = item
        if type(track_id) is not int or not 0 <= track_id <= 0x7FFFFFFF:
            raise ValueError("track_id must be a nonnegative int32")
        if track_id in seen:
            raise ValueError(f"duplicate track_id {track_id}")
        seen.add(track_id)
        rgba = getattr(card, "rgba", None)
        shape = getattr(rgba, "shape", None)
        if shape is None or len(shape) != 3 or shape[2] != 4:
            raise ValueError("card rgba must have shape (height, width, 4)")
        height, width = shape[:2]
        if (type(width) is not int or type(height) is not int or
                not 1 <= width <= MAX_SIDE or not 1 <= height <= MAX_SIDE):
            raise ValueError("card dimensions must be in 1..640")
        dtype = getattr(rgba, "dtype", None)
        if dtype is not None and str(dtype) != "uint8":
            raise ValueError("card rgba must use uint8")
        for name in ("anchor_x", "anchor_z", "card_height"):
            value = getattr(card, name, None)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"card {name} must be numeric")
        if abs(card.anchor_x) > 10000 or abs(card.anchor_z) > 10000:
            raise ValueError("card anchor must be within 10000 metres")
        if not 0.3 <= float(card.card_height) <= 3.2:
            raise ValueError("card card_height must be in [0.3, 3.2] metres")
        expected = width * height * 4
        if rgba.nbytes != expected:
            raise ValueError("card rgba must contain RGBA8 pixels")
        payload_total += expected
        validated.append((track_id, card))
    if payload_total > PAYLOAD_CAPACITY:
        raise ValueError("card payload exceeds mapping capacity")
    return validated


def _pack_cards(cards: list[tuple[int, CardFrame]]) -> tuple[bytes, bytes]:
    table = bytearray(TABLE_SIZE)
    payload = bytearray()
    for index, (track_id, card) in enumerate(cards):
        rgba = card.rgba
        height, width = rgba.shape[:2]
        data = rgba.tobytes()
        offset = len(payload)
        ENTRY.pack_into(table, index * ENTRY.size, track_id, width, height,
                        float(card.anchor_x), float(card.anchor_z),
                        float(card.card_height), offset, len(data))
        payload.extend(data)
    return bytes(table), bytes(payload)


def pack_shared_batch(batch: CardBatch) -> tuple[bytes, bytes]:
    """Return ``(fixed_table, packed_payload)`` after validating the complete batch."""
    return _pack_cards(_validate_batch(batch))


class MultiCardPublisher:
    """Own and publish the v2 mapping, optionally mirroring the first card to v1."""

    def __init__(self, *, mirror_legacy: bool = True):
        self.kernel = None
        self.writer = None
        self.lock = None
        self.mapping = None
        self.legacy = None
        self.serial = 0
        self.legacy_visible = False
        try:
            if mirror_legacy:
                if __package__:
                    from .video_card import VideoCardPublisher
                else:
                    from video_card import VideoCardPublisher
                self.legacy = VideoCardPublisher()
            self._open_mapping()
            self.publish(CardBatch(0, ()))
        except BaseException:
            self.close()
            raise

    def _open_mapping(self) -> None:
        if not hasattr(ctypes, "windll"):  # pragma: no cover - absent off Windows
            raise OSError("multi-card publisher requires Windows")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
        kernel.CreateMutexW.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.WaitForSingleObject.restype = ctypes.c_uint32
        for fn in (kernel.ReleaseMutex, kernel.CloseHandle):
            fn.argtypes = [ctypes.c_void_p]
        kernel.GetTickCount64.restype = ctypes.c_uint64
        self.kernel = kernel
        ctypes.set_last_error(0)
        self.writer = kernel.CreateMutexW(None, False, WRITER_LOCK)
        if not self.writer:
            raise ctypes.WinError(ctypes.get_last_error())
        if ctypes.get_last_error() == 183:
            kernel.CloseHandle(self.writer)
            self.writer = None
            raise RuntimeError("a multi-card publisher is already running")
        self.lock = kernel.CreateMutexW(None, False, FRAME_LOCK)
        if not self.lock:
            raise ctypes.WinError(ctypes.get_last_error())
        self.mapping = mmap.mmap(-1, MAPPING_SIZE, FRAME_MAP, access=mmap.ACCESS_WRITE)

    def publish(self, batch: CardBatch) -> bool:
        cards = _validate_batch(batch)
        table, payload = _pack_cards(cards)
        if self.mapping is None or self.kernel is None or self.lock is None:
            return False
        status = self.kernel.WaitForSingleObject(self.lock, 0)
        if status == 258:
            return False
        if status not in (0, 128):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            self.serial = max(self.serial + 1, time.perf_counter_ns())
            received = self.kernel.GetTickCount64()
            self.mapping[HEADER.size:HEADER.size + TABLE_SIZE] = table
            if payload:
                start = HEADER.size + TABLE_SIZE
                self.mapping[start:start + len(payload)] = payload
            HEADER.pack_into(self.mapping, 0, self.serial, received, len(cards), MAGIC)
        finally:
            self.kernel.ReleaseMutex(self.lock)
        if self.legacy is not None and cards:
            card = cards[0][1]
            self.legacy_visible |= self.legacy.publish(
                (card.rgba, card.anchor_x, card.anchor_z, card.card_height)
            )
        elif self.legacy is not None and self.legacy_visible:
            self.legacy_visible = not self.legacy.publish(None)
        return True

    def close(self) -> None:
        try:
            if self.mapping is not None:
                try:
                    self.publish(CardBatch(self.serial, ()))
                finally:
                    self.mapping.close()
                    self.mapping = None
        finally:
            if self.lock is not None and self.kernel is not None:
                self.kernel.CloseHandle(self.lock)
                self.lock = None
            if self.writer is not None and self.kernel is not None:
                self.kernel.CloseHandle(self.writer)
                self.writer = None
            if self.legacy is not None:
                self.legacy.close()
                self.legacy = None
