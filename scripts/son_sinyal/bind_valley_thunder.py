"""Bind the local thunder bank to a closed RoadValley RTP without rewriting other data."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import wave


ASSETS = Path(__file__).resolve().parents[2] / "RayTrophiStudio/assets"
BANK = ASSETS / "audio/thunder_variations"
SCENE = ASSETS / "scenes/son_sinyal/Son_Sinyal_Highlands_RoadValley.rtp"


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def bind(scene):
    original = scene.read_bytes()
    text = original.decode("utf-8")
    token = '"audio":'
    if text.count(token) != 1:
        raise ValueError("Expected one compact RTP audio section")
    start = text.index(token) + len(token)
    audio, end = json.JSONDecoder().raw_decode(text, start)
    if json.loads(text)["audio"] != audio:
        raise ValueError("Unexpected RTP audio section")
    target = scene.with_name(scene.stem + "_audio")
    groups = {"near": [], "far": []}
    existing = {}
    for item in audio["assets"]:
        if "thunder" not in item.get("tags", []):
            continue
        path = scene.parent / item["path"]
        if path.is_file():
            existing[hashlib.sha256(path.read_bytes()).hexdigest()] = item["id"]
    pending = []
    for record in json.loads((BANK / "manifest.json").read_bytes())["assets"]:
        source = BANK / record["entry"]
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != record["packaged_sha256"]:
            raise ValueError(f"Modified bank file: {source}")
        role, = [r for r in groups if r in record["tags"]]
        key = existing.get(digest)
        if key is None:
            key = f"audio_asset_{audio['next_id']}"
            audio["next_id"] += 1
            dest = target / (key + ".wav")
            if any(asset["id"] == key for asset in audio["assets"]):
                raise ValueError(f"Asset id already exists: {key}")
            if dest.exists() and dest.read_bytes() != data:
                raise FileExistsError(dest)
            with wave.open(str(source)) as wav:
                frames = wav.getnframes()
                rate = wav.getframerate()
                channels = wav.getnchannels()
            item = {k: record[k] for k in ("author", "license", "name", "source", "tags")}
            item.update(id=key, channels=channels, frames=frames, duration=frames / rate,
                        sample_rate=rate, missing=False, path=dest.relative_to(scene.parent).as_posix())
            audio["assets"].append(item)
            pending.append((dest, data))
        groups[role].append(key)
    if any(len(ids) != 9 for ids in groups.values()) or len(set(groups["near"] + groups["far"])) != 18:
        raise ValueError("Expected 9 distinct near and 9 distinct far recordings")
    audio["thunder"].update(enabled=True, near_assets=groups["near"], far_assets=groups["far"])
    if not pending and json.loads(text[start:end]) == audio:
        return False
    target.mkdir(exist_ok=True)
    for dest, data in pending:
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(data)
        if dest.read_bytes() != data:
            raise OSError(f"Copy verification failed: {dest}")
    with tempfile.TemporaryDirectory(dir=scene.parent) as folder:
        staged = Path(folder) / scene.name
        staged.write_bytes((text[:start] + encode(audio) + text[end:]).encode("utf-8"))
        if scene.read_bytes() != original:
            raise RuntimeError("Scene was edited during audio import")
        staged.replace(scene)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=SCENE)
    args = parser.parse_args()
    print("Thunder bank installed" if bind(args.scene) else "Thunder bank already installed")
