"""Package the currently installed Windows bridge environment without a venv link.

Run using the bridge venv's Python. No pip install or network access is performed.
The destination must not exist; validation precedes publication by the main packager.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


def pinned_versions():
    """name -> exact version from requirements.txt ('name==x.y.z' lines only)."""
    pins = {}
    for line in (Path(__file__).resolve().parent / "requirements.txt").read_text(
            encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, version = (part.strip() for part in line.split("==", 1))
            pins[name.lower()] = version
    return pins


def package(destination, model):
    destination = Path(destination).resolve()
    model = Path(model).resolve(strict=True)
    source = Path(__file__).resolve().parent
    base = Path(sys.base_prefix).resolve()
    site = Path(sysconfig.get_path("purelib")).resolve()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 10):
        raise RuntimeError("the validated bridge runtime requires Windows Python 3.10")
    for origin in (source, base, site):
        if destination == origin or origin in destination.parents:
            raise ValueError("package destination must be outside the source/runtime trees")
    if destination.exists():
        raise FileExistsError(destination)
    required_bridge_files = (source / "multisensor" / "cli.py",)
    for required in required_bridge_files:
        if not required.is_file():
            raise RuntimeError(f"required multisensor runtime file is missing: {required}")
    required_launchers = (
        "Baslat_Algi_Sunucusu_Windows.bat",
        "Baslat_Player_Kopru_Windows.bat",
        "RayTrophi_Kontrol_Paneli.vbs",
        "Kur_Web_Servisi_Windows.ps1",
    )
    launcher_source = source / "launchers"
    missing_launchers = [name for name in required_launchers
                         if not (launcher_source / name).is_file()]
    if missing_launchers:
        raise RuntimeError("required Windows launchers are missing: " +
                           ", ".join(missing_launchers))
    versions = {name: importlib.metadata.version(name)
                for name in ("mediapipe", "opencv-contrib-python", "numpy")}
    # Ship only the validated versions: MediaPipe changed its segmentation mask from (h, w) to
    # (h, w, 1) within 0.10.x and the cutout broke silently until a pose had visible ankles.
    pinned = pinned_versions()
    drift = {name: (versions[name], pinned.get(name)) for name in versions
             if versions[name] != pinned.get(name)}
    if drift:
        raise RuntimeError("installed bridge packages differ from requirements.txt pins "
                           "(installed, pinned): %s" % drift)
    # Check native imports before making any output, and again from the copied runtime.
    subprocess.run([sys.executable, "-c", "import mediapipe,cv2,numpy"], check=True)
    runtime = destination / "python"
    runtime.mkdir(parents=True)
    for pattern in ("python.exe", "pythonw.exe", "python3.dll", "python310.dll",
                    "vcruntime*.dll"):
        for file in base.glob(pattern):
            shutil.copy2(file, runtime / file.name)
    if not (runtime / "python.exe").is_file() or not (runtime / "python310.dll").is_file():
        raise RuntimeError("base CPython executable/DLL missing")
    if not (runtime / "pythonw.exe").is_file():
        # Some embeddable/base distributions omit pythonw.exe.  The launchers
        # intentionally fall back to python.exe in that case.
        print("warning: pythonw.exe not found; launchers will use python.exe")
    excluded = shutil.ignore_patterns("__pycache__", "*.pyc", "site-packages", "idlelib",
                                     "tkinter", "test", "tests", "ensurepip")
    shutil.copytree(base / "Lib", runtime / "Lib", ignore=excluded)
    shutil.copytree(base / "DLLs", runtime / "DLLs",
                    ignore=shutil.ignore_patterns("*.pdb", "*.lib", "*.exp"))
    shutil.copytree(site, runtime / "site-packages",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "pip", "pip-*",
                                                 "setuptools", "setuptools-*", "*.pth"))
    bridge = destination / "bridge"
    bridge.mkdir()
    for name in ("__init__.py", "bridge.py", "calibration.py", "fake_children.py", "schema.py",
                 "tracking.py", "transport.py", "video_card.py", "multi_card_publisher.py",
                 "game_bridge.py",
                 "replay_owner_probe.py", "operator_camera.py", "operator_client.py",
                 "session_report.py"):
        shutil.copy2(source / name, bridge / name)
    shutil.copytree(source / "multisensor", bridge / "multisensor",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if (source / "launchers").is_dir():
        shutil.copytree(source / "launchers", destination / "launchers")
    copied_cli = destination / "bridge" / "multisensor" / "cli.py"
    if not copied_cli.is_file():
        raise RuntimeError("portable multisensor CLI was not copied")
    # transport.py uses the established external named-pipe client in scripts/test.
    repo = source.parents[1]
    client = destination / "scripts" / "test"
    client.mkdir(parents=True)
    shutil.copy2(repo / "scripts" / "test" / "rt_ipc.py", client / "rt_ipc.py")
    (runtime / "python310._pth").write_text(
        ".\nLib\nDLLs\nsite-packages\n../bridge\n../scripts/test\n",
        encoding="utf-8")
    cli_help = subprocess.run(
        [str(runtime / "python.exe"), "-I", "-m", "multisensor.cli", "--help"],
        cwd=destination, check=True, capture_output=True, text=True)
    if "manager" not in cli_help.stdout:
        raise RuntimeError("packaged multisensor CLI does not expose the manager command")
    models = destination / "models"
    models.mkdir()
    shutil.copy2(model, models / "pose_landmarker.task")
    licences = destination / "licenses"
    licences.mkdir()
    for name in ("LICENSE.txt", "LICENSE"):
        if (base / name).is_file():
            shutil.copy2(base / name, licences / "CPython-LICENSE.txt")
    (licences / "MODEL_SOURCE.txt").write_text(
        "MediaPipe Pose Landmarker task model. Source documentation:\n"
        "https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker\n"
        "Model artifact copied verbatim from the supplied local model.\n"
        "Python distributions retain their bundled licenses and .dist-info notices.\n",
        encoding="utf-8")
    subprocess.run([str(runtime / "python.exe"), "-I", "-c",
                    "import mediapipe,cv2,numpy,multisensor,bridge,game_bridge,transport,"
                    "operator_camera,operator_client,multi_card_publisher; "
                    "print('portable bridge imports PASS')"], cwd=destination, check=True)
    manifest = {"python": sys.version.split()[0], "packages": versions,
                "image_storage": "memory_only", "model_sha256": hashlib.sha256(
                    model.read_bytes()).hexdigest()}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.output, args.model)))
