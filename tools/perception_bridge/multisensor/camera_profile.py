"""Persistent camera inputs consumed by the camera node at boot."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Any


@dataclass(frozen=True)
class CameraProfile:
    auto_start: bool
    drivers: tuple[str, ...]
    sources: tuple[str | int | None, ...]
    fps: int

    def server_config(self) -> dict[str, Any]:
        return {
            "setup": "camera",
            "mode": "live",
            "live_camera_count": len(self.drivers),
            "driver": list(self.drivers),
            "sources": list(self.sources),
            "fps": self.fps,
        }

    def to_dict(self) -> dict[str, Any]:
        config = self.server_config()
        del config["setup"], config["mode"]
        return {"version": 1, "auto_start": self.auto_start, **config}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        contents = json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(contents)
            temporary_path.replace(path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
