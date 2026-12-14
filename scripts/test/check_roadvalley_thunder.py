"""Offline validation for the RoadValley thunder variation bindings.

The check deliberately matches the scene's copied WAVs by SHA-256 rather than
by ``audio_asset_*`` number.  Studio saves may renumber assets while retaining
the audio content and near/far role.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import wave


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE = (
    ROOT
    / "RayTrophiStudio/assets/scenes/son_sinyal/"
    "Son_Sinyal_Highlands_RoadValley.rtp"
)
BANK = ROOT / "RayTrophiStudio/assets/audio/thunder_variations"
EXPECTED_PER_ROLE = 9
SAMPLE_RATE = 48_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wav_metadata(path: Path) -> tuple[int, int, int, float]:
    with wave.open(str(path), "rb") as wav:
        return (
            wav.getnchannels(),
            wav.getframerate(),
            wav.getsampwidth(),
            wav.getnframes() / wav.getframerate(),
        )


def role(tags: list[str]) -> str:
    matches = [candidate for candidate in ("near", "far") if candidate in tags]
    if len(matches) != 1:
        raise AssertionError(f"expected exactly one near/far role, got {tags!r}")
    return matches[0]


def check(scene_path: Path) -> dict[str, int]:
    if not scene_path.is_file():
        raise AssertionError(f"missing scene: {scene_path}")
    if not BANK.is_dir():
        raise AssertionError(f"missing thunder variation bank: {BANK}")

    manifest = json.loads((BANK / "manifest.json").read_text(encoding="utf-8"))
    candidates = manifest.get("assets")
    if not isinstance(candidates, list) or len(candidates) != 18:
        raise AssertionError("manifest must contain exactly 18 thunder assets")

    by_hash: dict[str, tuple[dict, Path]] = {}
    expected_roles = {"near": 0, "far": 0}
    for candidate in candidates:
        entry = candidate.get("entry")
        source = BANK / entry if isinstance(entry, str) else None
        if source is None or not source.is_file():
            raise AssertionError(f"missing source WAV for {candidate.get('id')!r}")
        channels, sample_rate, sample_width, duration = wav_metadata(source)
        if (channels, sample_rate, sample_width) != (1, SAMPLE_RATE, 2):
            raise AssertionError(f"invalid source WAV format: {source.name}")
        if abs(duration - float(candidate["duration"])) > 1.0 / SAMPLE_RATE:
            raise AssertionError(f"source duration metadata mismatch: {source.name}")
        digest = sha256(source)
        if digest != candidate.get("packaged_sha256"):
            raise AssertionError(f"source hash mismatch: {source.name}")
        source_role = role(candidate.get("tags", []))
        expected_roles[source_role] += 1
        if digest in by_hash:
            raise AssertionError(f"duplicate source WAV hash: {source.name}")
        by_hash[digest] = (candidate, source)

    if expected_roles != {"near": EXPECTED_PER_ROLE, "far": EXPECTED_PER_ROLE}:
        raise AssertionError(f"unexpected source role counts: {expected_roles}")

    root = json.loads(scene_path.read_bytes())
    audio = root.get("audio")
    if not isinstance(audio, dict):
        raise AssertionError("scene has no audio object")
    thunder = audio.get("thunder")
    if not isinstance(thunder, dict) or thunder.get("enabled") is not True:
        raise AssertionError("RoadValley thunder is not enabled")
    assets = {
        asset.get("id"): asset
        for asset in audio.get("assets", [])
        if isinstance(asset, dict) and isinstance(asset.get("id"), str)
    }
    scene_dir = scene_path.parent
    matched: dict[str, int] = {"near": 0, "far": 0}
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for group in ("near_assets", "far_assets"):
        ids = thunder.get(group)
        expected_role = group.removesuffix("_assets")
        if not isinstance(ids, list) or len(ids) != EXPECTED_PER_ROLE:
            raise AssertionError(f"{group} must contain {EXPECTED_PER_ROLE} asset ids")
        for asset_id in ids:
            if not isinstance(asset_id, str) or asset_id in seen_ids:
                raise AssertionError(f"duplicate or invalid scene asset id: {asset_id!r}")
            seen_ids.add(asset_id)
            asset = assets.get(asset_id)
            if asset is None:
                raise AssertionError(f"{group} references missing asset: {asset_id}")
            tags = asset.get("tags")
            if role(tags) != expected_role:
                raise AssertionError(f"{asset_id} has the wrong thunder role")
            path_value = asset.get("path")
            if not isinstance(path_value, str):
                raise AssertionError(f"{asset_id} has no portable path")
            wav_path = scene_dir / path_value
            if not wav_path.is_file():
                raise AssertionError(f"missing scene WAV: {wav_path}")
            digest = sha256(wav_path)
            if digest in seen_hashes:
                raise AssertionError(f"duplicate copied WAV: {wav_path.name}")
            seen_hashes.add(digest)
            candidate_pair = by_hash.get(digest)
            if candidate_pair is None:
                raise AssertionError(f"scene WAV is not in the 18-file source bank: {wav_path.name}")
            candidate, _ = candidate_pair
            if role(candidate["tags"]) != expected_role:
                raise AssertionError(f"source role mismatch for {wav_path.name}")
            channels, sample_rate, sample_width, duration = wav_metadata(wav_path)
            if (channels, sample_rate, sample_width) != (1, SAMPLE_RATE, 2):
                raise AssertionError(f"invalid scene WAV format: {wav_path.name}")
            if asset.get("channels") != channels or asset.get("sample_rate") != sample_rate:
                raise AssertionError(f"scene audio metadata mismatch: {asset_id}")
            if asset.get("frames") != round(duration * sample_rate):
                raise AssertionError(f"scene frame metadata mismatch: {asset_id}")
            if abs(float(asset.get("duration", -1)) - duration) > 1.0 / SAMPLE_RATE:
                raise AssertionError(f"scene duration metadata mismatch: {asset_id}")
            matched[expected_role] += 1

    if len(seen_hashes) != len(candidates):
        raise AssertionError(f"scene selected {len(seen_hashes)} unique bank files, expected 18")
    return matched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=DEFAULT_SCENE)
    args = parser.parse_args()
    matched = check(args.scene)
    print(f"RoadValley thunder: {matched['near']} near + {matched['far']} far; PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
