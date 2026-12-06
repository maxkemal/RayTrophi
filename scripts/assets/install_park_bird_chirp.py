#!/usr/bin/env python3
"""Prepare the local Greaseball park bird one-shot.

This utility deliberately does not download or substitute an input recording.  It
accepts a user-supplied PCM WAV, trims it, downmixes stereo to mono, applies short
edge fades, and writes PCM16 WAV suitable for a positional one-shot.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import wave
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT
    / "RayTrophiStudio"
    / "assets"
    / "scenes"
    / "pastel-paint-workshop"
    / "workshop_audio"
    / "park_bird_greaseball_666600.wav"
)
WORKSHOP = DEFAULT_OUTPUT.parent.parent / "workshop.rtp"
SOURCE_URL = "https://freesound.org/people/Greaseball/sounds/666600/"


def _decode_sample(raw: bytes, offset: int, width: int) -> float:
    if width == 1:
        return (raw[offset] - 128) / 128.0
    if width == 2:
        return struct.unpack_from("<h", raw, offset)[0] / 32768.0
    if width == 3:
        value = raw[offset] | (raw[offset + 1] << 8) | (raw[offset + 2] << 16)
        if value & 0x800000:
            value -= 0x1000000
        return value / 8388608.0
    if width == 4:
        return struct.unpack_from("<i", raw, offset)[0] / 2147483648.0
    raise ValueError(f"unsupported PCM sample width: {width} bytes")


def _trim_and_downmix(
    source: Path, start_seconds: float, end_seconds: float, fade_seconds: float
) -> tuple[list[float], int]:
    with wave.open(str(source), "rb") as wav:
        if wav.getcomptype() != "NONE":
            raise ValueError("input must be uncompressed PCM WAV")
        channels = wav.getnchannels()
        if channels != 2:
            raise ValueError(f"input must be stereo PCM WAV (found {channels} channels)")
        rate = wav.getframerate()
        width = wav.getsampwidth()
        frame_count = wav.getnframes()
        start = max(0, int(round(start_seconds * rate)))
        end = min(frame_count, int(round(end_seconds * rate)))
        if end <= start:
            raise ValueError("trim end must be greater than trim start and inside the WAV")
        wav.setpos(start)
        raw = wav.readframes(end - start)

    frame_size = channels * width
    frames = len(raw) // frame_size
    mono = [
        0.5
        * (_decode_sample(raw, i * frame_size, width)
           + _decode_sample(raw, i * frame_size + width, width))
        for i in range(frames)
    ]
    fade_frames = min(int(round(fade_seconds * rate)), len(mono) // 2)
    if fade_frames:
        for i in range(fade_frames):
            gain = (i + 1) / fade_frames
            mono[i] *= gain
            mono[-1 - i] *= gain
    return mono, rate


def _write_pcm16(destination: Path, samples: list[float], rate: int, normalize: bool) -> None:
    peak = max((abs(sample) for sample in samples), default=0.0)
    if normalize and peak > 0.0:
        # -6 dBFS target: intentionally soft for a near positional one-shot.
        scale = 0.5 / peak
        samples = [sample * scale for sample in samples]
    packed = bytearray()
    for sample in samples:
        value = max(-1.0, min(1.0, sample))
        packed.extend(struct.pack("<h", int(round(value * 32767.0))))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(packed)


def _workshop_with_chirp(destination: Path, frames: int, rate: int) -> dict:
    project = json.loads(WORKSHOP.read_text(encoding="utf-8-sig"))
    audio = project["audio"]
    relative = destination.relative_to(WORKSHOP.parent).as_posix()
    existing_asset = next((item for item in audio["assets"] if item["path"] == relative), None)
    if existing_asset:
        asset_id = existing_asset["id"]
    else:
        asset_id = f'audio_asset_{audio["next_id"]}'
        audio["next_id"] += 1
    existing_source = next((e for e in audio["emitters"] if e["asset_id"] == asset_id), None)
    if existing_source:
        source_id = existing_source["id"]
    else:
        source_id = f'audio_source_{audio["next_id"]}'
        audio["next_id"] += 1
    source = next(e for e in audio["emitters"] if e["spatial"] and e["asset_id"])
    emitter = copy.deepcopy(source)
    emitter.update(id=source_id, asset_id=asset_id, name="Park Bird Chirp", bus="Effects",
                   gain=0.72, pitch=1.0, loop=False, parent="", position=[0, 0, 0],
                   min_distance=0.85, max_distance=20.0, rolloff=0.75)
    asset = {
        "id": asset_id, "name": destination.stem, "path": relative,
        "duration": frames / rate, "channels": 1, "sample_rate": rate, "frames": frames,
        "license": "CC0-1.0", "author": "Greaseball", "source": SOURCE_URL,
        "tags": ["bird", "park", "mono", "cc0", "trimmed"],
        "missing": False,
    }
    for collection, entry in ((audio["assets"], asset), (audio["emitters"], emitter)):
        collection[:] = [previous for previous in collection if previous["id"] != entry["id"]]
        collection.append(entry)
    project["game_design"]["balloon_demo"].setdefault("park_life", {})["bird_sound"] = source_id
    return project


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="local user-supplied Greaseball #666600 WAV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--start", type=float, default=28.82, help="trim start in seconds")
    parser.add_argument("--end", type=float, default=30.08, help="trim end in seconds")
    parser.add_argument("--fade", type=float, default=0.015, help="edge fade duration in seconds")
    parser.add_argument("--normalize", action="store_true", help="normalize safely to -6 dBFS peak")
    parser.add_argument("--install-workshop", action="store_true",
                        help="register the canonical positional source in workshop.rtp")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input WAV not found; no substitute or download is attempted: {args.input}")
    if not (math.isfinite(args.start) and math.isfinite(args.end) and args.start >= 0.0):
        parser.error("start/end must be finite, with start >= 0")
    if not math.isfinite(args.fade) or args.fade < 0.0:
        parser.error("fade must be finite and >= 0")
    if args.install_workshop and args.output.resolve() != DEFAULT_OUTPUT.resolve():
        parser.error("--install-workshop uses the default output path")
    try:
        samples, rate = _trim_and_downmix(args.input, args.start, args.end, args.fade)
        project = _workshop_with_chirp(DEFAULT_OUTPUT, len(samples), rate) if args.install_workshop else None
        _write_pcm16(args.output, samples, rate, args.normalize)
        if project is not None:
            staged = WORKSHOP.with_suffix(".rtp.park-chirp.tmp")
            staged.write_text(json.dumps(project, ensure_ascii=False, separators=(",", ":")),
                              encoding="utf-8")
            staged.replace(WORKSHOP)
            overlay_path = WORKSHOP.with_suffix(".distribution.json")
            if overlay_path.exists():
                overlay = json.loads(overlay_path.read_text(encoding="utf-8-sig"))
                cue = project["game_design"]["balloon_demo"]["park_life"]["bird_sound"]
                overlay["game_design"]["balloon_demo"].setdefault("park_life", {})["bird_sound"] = cue
                staged_overlay = overlay_path.with_suffix(".json.park-chirp.tmp")
                staged_overlay.write_text(json.dumps(overlay, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
                staged_overlay.replace(overlay_path)
    except (OSError, ValueError, KeyError, StopIteration, wave.Error) as exc:
        parser.error(str(exc))
    print(f"Wrote {args.output} ({len(samples) / rate:.3f}s, mono PCM16, {rate} Hz)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
