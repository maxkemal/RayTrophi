"""Offline QA for the packaged thunder variation WAV assets.

This intentionally has no project/runtime dependencies.  Run from the repository
root with ``python -B scripts/test/check_thunder_variations.py``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import wave
from pathlib import Path

try:
    import numpy as np
    from scipy import signal
except ImportError as exc:  # pragma: no cover - exercised only in a bare Python env
    raise SystemExit(f"numpy and scipy are required: {exc}") from exc


ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = ROOT / "RayTrophiStudio" / "assets" / "audio" / "thunder_variations"
EXPECTED_COUNT = 18
SAMPLE_RATE = 48_000
MIN_SECONDS = 2.0
MAX_SECONDS = 30.0
PEAK_LIMIT = 0.86
CORRELATION_LIMIT = 0.85
CORRELATION_RATE = 2_000


def read_pcm16(path: Path) -> tuple[np.ndarray, int, int]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        compression = wav.getcomptype()
        frames = wav.readframes(wav.getnframes())
    if channels != 1 or sample_rate != SAMPLE_RATE or sample_width != 2:
        raise ValueError(
            f"{path.name}: expected mono 48 kHz PCM16, got "
            f"channels={channels}, rate={sample_rate}, width={sample_width}"
        )
    if compression != "NONE":
        raise ValueError(f"{path.name}: compressed WAV ({compression}) is not allowed")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    return samples, sample_rate, len(samples)


def resample_for_correlation(samples: np.ndarray) -> np.ndarray:
    # Keep real time aligned when the two recordings have different lengths.
    reduced = signal.resample_poly(samples, CORRELATION_RATE, SAMPLE_RATE)
    reduced -= float(np.mean(reduced))
    norm = float(np.linalg.norm(reduced))
    return reduced / norm if norm > 1.0e-12 else reduced


def validate_sidecar(path: Path, samples: np.ndarray, duration: float) -> list[str]:
    errors: list[str] = []
    sidecar_path = path.with_suffix(".asset.json")
    if not sidecar_path.is_file():
        return [f"{path.name}: missing sidecar {sidecar_path.name}"]
    try:
        metadata = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"{sidecar_path.name}: invalid JSON ({exc})"]

    expected_id = "rt_thunder_" + path.stem
    if metadata.get("id") != expected_id:
        errors.append(f"{sidecar_path.name}: id must be {expected_id!r}")
    if metadata.get("entry") != path.name:
        errors.append(f"{sidecar_path.name}: entry must be {path.name!r}")
    tags = metadata.get("tags")
    if not isinstance(tags, list) or not any(tag in ("near", "far") for tag in tags):
        errors.append(f"{sidecar_path.name}: tags must contain near or far")
    if metadata.get("channels") != 1:
        errors.append(f"{sidecar_path.name}: channels must be 1")
    if metadata.get("sampleRate") != SAMPLE_RATE:
        errors.append(f"{sidecar_path.name}: sampleRate must be {SAMPLE_RATE}")
    metadata_duration = metadata.get("duration")
    if not isinstance(metadata_duration, (int, float)) or abs(metadata_duration - duration) > 0.01:
        errors.append(f"{sidecar_path.name}: duration disagrees with WAV ({duration:.4f}s)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if metadata.get("packaged_sha256") != digest:
        errors.append(f"{sidecar_path.name}: packaged_sha256 does not match WAV bytes")
    return errors


def main() -> int:
    if not ASSET_DIR.is_dir():
        print(f"FAIL: missing asset directory: {ASSET_DIR}")
        return 1
    wav_paths = sorted(ASSET_DIR.glob("*.wav"))
    errors: list[str] = []
    if len(wav_paths) != EXPECTED_COUNT:
        errors.append(f"expected {EXPECTED_COUNT} WAVs, found {len(wav_paths)}")

    clips: dict[str, np.ndarray] = {}
    hashes: dict[str, str] = {}
    for path in wav_paths:
        try:
            samples, _, frame_count = read_pcm16(path)
        except (OSError, ValueError, wave.Error) as exc:
            errors.append(str(exc))
            continue
        duration = frame_count / SAMPLE_RATE
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        endpoint_peak = max(
            abs(float(samples[0])) if samples.size else 0.0,
            abs(float(samples[-1])) if samples.size else 0.0,
        )
        if not MIN_SECONDS <= duration <= MAX_SECONDS:
            errors.append(f"{path.name}: duration {duration:.3f}s outside 2-30s")
        if peak > PEAK_LIMIT:
            errors.append(f"{path.name}: peak {peak:.5f} exceeds {PEAK_LIMIT:.2f}")
        if endpoint_peak > 1 / 32768 or peak < 0.01:
            errors.append(f"{path.name}: nonzero endpoint or silent clip")
        errors.extend(validate_sidecar(path, samples, duration))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            errors.append(f"duplicate WAV bytes: {path.name} == {hashes[digest]}")
        else:
            hashes[digest] = path.name
        clips[path.name] = resample_for_correlation(samples)

    highest: tuple[float, str, str, int] | None = None
    names = sorted(clips)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            correlation = signal.correlate(clips[left_name], clips[right_name], mode="full")
            peak_index = int(np.argmax(np.abs(correlation)))
            score = float(abs(correlation[peak_index]))
            lag = peak_index - (clips[right_name].size - 1)
            candidate = (score, left_name, right_name, lag)
            if highest is None or candidate[0] > highest[0]:
                highest = candidate
            if score > CORRELATION_LIMIT:
                errors.append(
                    f"high correlation {score:.4f} (> {CORRELATION_LIMIT:.2f}): "
                    f"{left_name} vs {right_name}, lag={lag} downsampled samples"
                )

    print(f"Thunder variations: {len(wav_paths)}/{EXPECTED_COUNT} WAVs inspected")
    if highest is not None:
        score, left_name, right_name, lag = highest
        print(
            f"max pairwise normalized correlation: {score:.4f} "
            f"({left_name} vs {right_name}, lag={lag} downsampled samples)"
        )
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print("PASS: format, duration, levels, sidecars, hashes, duplicates, and similarity checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
