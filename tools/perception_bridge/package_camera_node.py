"""Build the relocatable Linux RayTrophi camera-node archive.

The archive deliberately contains the camera bridge only: the Python
``multisensor`` package, the pose model, Linux launchers, and the field guide.
It does not contain the Windows embedded runtime, Player binaries, or Windows
launchers. Dependency installation is left to the Linux installer so the venv
is native to the target arm64/x86_64 machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "pose_landmarker.task"
DEFAULT_OUTPUT = ROOT.parents[1] / "dist" / "RayTrophiCameraNode-linux.tar.gz"


def _copy_tree(source: Path, destination: Path) -> None:
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))


def _linux_archive_member(member: tarfile.TarInfo) -> tarfile.TarInfo:
    member.uid = member.gid = 0
    member.uname = member.gname = "root"
    member.mode = 0o755 if member.isdir() or member.name.endswith(".sh") else 0o644
    return member


def build_archive(output: Path, model: Path) -> dict[str, object]:
    """Create *output* atomically and return its manifest."""
    model = model.expanduser().resolve(strict=True)
    if not model.is_file():
        raise FileNotFoundError(f"pose model is not a file: {model}")
    output = output.expanduser().resolve()
    if output.suffixes[-2:] != [".tar", ".gz"]:
        raise ValueError("output must use the .tar.gz extension")
    if output == model or output == ROOT or ROOT in output.parents:
        raise ValueError("output must be outside the source bridge tree")

    required = (
        ROOT / "multisensor" / "cli.py",
        ROOT / "multisensor" / "node_manager.py",
        ROOT / "launchers" / "install_service_linux.sh",
        ROOT / "launchers" / "requirements_linux_node.txt",
        ROOT / "launchers" / "start_perception_node_linux.sh",
        ROOT.parents[1] / "docs" / "dev" / "PERCEPTION_FIELD_GUIDE.md",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("required camera-node files are missing: " + ", ".join(missing))

    top = "RayTrophiCameraNode"
    with tempfile.TemporaryDirectory(prefix="raytrophi-camera-node-") as temporary:
        staging = Path(temporary) / top
        bridge = staging / "bridge"
        launchers = staging / "launchers"
        docs = staging / "docs"
        models = staging / "models"
        bridge.mkdir(parents=True)
        launchers.mkdir()
        docs.mkdir()
        models.mkdir()

        shutil.copy2(ROOT / "__init__.py", bridge / "__init__.py")
        for name in ("schema.py", "fake_children.py", "tracking.py", "transport.py"):
            shutil.copy2(ROOT / name, bridge / name)
        _copy_tree(ROOT / "multisensor", bridge / "multisensor")
        for name in (
            "install_service_linux.sh",
            "start_perception_node_linux.sh",
            "requirements_linux_node.txt",
        ):
            shutil.copy2(ROOT / "launchers" / name, launchers / name)
        guide = ROOT.parents[1] / "docs" / "dev" / "PERCEPTION_FIELD_GUIDE.md"
        shutil.copy2(guide, docs / guide.name)
        shutil.copy2(model, models / "pose_landmarker.task")

        manifest = {
            "format": "raytrophi-camera-node-v1",
            "platform": "linux",
            "top_level": top,
            "bridge": "bridge/multisensor",
            "model": "models/pose_landmarker.task",
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "install": "launchers/install_service_linux.sh",
            "windows_runtime_included": False,
            "player_included": False,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (staging / "README.md").write_text(
            "# RayTrophi Linux Camera Node\n\n"
            "Extract this archive and run `launchers/install_service_linux.sh`. "
            "The installer creates a native Linux virtual environment, installs "
            "the live camera dependencies, and registers the LAN-only systemd "
            "manager. A saved camera profile is required before capture starts.\n",
            encoding="utf-8",
        )

        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as tmp:
                temporary_output = Path(tmp.name)
            with tarfile.open(temporary_output, "w:gz") as archive:
                archive.add(staging, arcname=top, recursive=True, filter=_linux_archive_member)
            temporary_output.replace(output)
        finally:
            if temporary_output is not None:
                temporary_output.unlink(missing_ok=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Destination .tar.gz (default: dist/RayTrophiCameraNode-linux.tar.gz).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="MediaPipe pose_landmarker.task to include (default: tools/perception_bridge/models).")
    args = parser.parse_args(argv)
    print(json.dumps(build_archive(args.output, args.model), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
