"""External Studio IPC acceptance for the Android release profile contract.

Run this from a separate terminal while RayTrophi Studio is open::

    python scripts/test/rt_android_release_profile_ipc.py --exercise-disposable

The probe creates only throwaway RTP files and exercises failures that must
be detected before any Android packaging process starts.
"""

import argparse
from pathlib import Path
import tempfile
import time

from rt_ipc import RtIpc


REPO = Path(__file__).resolve().parents[2]


def expect_rejected(client, method, **params):
    ok, message = client.try_call(method, **params)
    assert not ok, f"{method} unexpectedly accepted invalid request: {params}"
    assert message, f"{method} rejected without an error message"


def assert_profile(status, expected):
    assert status["profile"] is not None, status
    for key, value in expected.items():
        assert status["profile"].get(key) == value, (key, status, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exercise-disposable", action="store_true", required=True,
        help="allow creation, mutation, save, and reopen of throwaway RTPs")
    parser.parse_args()

    capture = REPO / "docs" / "dev" / ".captures"
    capture.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="android-release-profile-", dir=capture) as temp:
        root = Path(temp).resolve()
        scenes_dir = root / "scenes"
        scenes_dir.mkdir()
        first = root / "main.rtp"
        second = scenes_dir / "level_two.rtp"
        keystore = root / "placeholder.keystore"
        keystore.write_bytes(b"not a real keystore; no packaging is attempted\n")

        profile = {
            "title": "Android Profile IPC Probe",
            "application_id": "com.raytrophi.ipcprobe",
            "version_code": 17,
            "version_name": "1.7.0",
            "format": "both",
            "abi": "arm64",
            "keystore": str(keystore),
            "alias": "androiddebugkey",
            "scenes": ["main.rtp", "scenes/level_two.rtp"],
            "max_texture": 2048,
        }

        studio = RtIpc()
        try:
            studio.call("project.new")
            studio.call("project.save", path=str(second))
            studio.call("project.new")
            studio.call("project.save", path=str(first))

            initial = studio.call("game.android_release", operation="status", config={})
            assert initial["profile"] is None, initial
            assert initial["state"] == "idle", initial

            configured = studio.call(
                "game.android_release", operation="configure", config={"profile": profile})
            assert_profile(configured, profile)
            status = studio.call("game.android_release", operation="status", config={})
            assert_profile(status, profile)
            validated = studio.call(
                "game.android_release", operation="validate", config={"profile": profile})
            assert_profile(validated, profile)
            print("PASS configure/status/validate and normalized profile", flush=True)

            expect_rejected(
                studio, "game.android_release", operation="preflight", config={})
            assert_profile(studio.call("game.android_release"), profile)
            print("PASS unsaved profile cannot start preflight", flush=True)

            before_bad = studio.call("game.android_release", operation="status", config={})
            for bad_profile in (
                {**profile, "format": "zip"},
                {**profile, "scenes": ["../missing.rtp"]},
                {**profile, "scenes": [str(second)]},
                {**profile, "version_code": 2100000001},
                {**profile, "mystery": True},
                {**profile, "keystore_password": "secret"},
                {**profile, "key_password": "secret"},
            ):
                expect_rejected(
                    studio, "game.android_release", operation="configure",
                    config={"profile": bad_profile})
                after_bad = studio.call("game.android_release", operation="status", config={})
                assert after_bad == before_bad, (bad_profile, before_bad, after_bad)
            print("PASS invalid, unknown, password and cross-root requests are atomic", flush=True)

            studio.call("undo")
            undone = studio.call("game.android_release", operation="status", config={})
            assert undone["profile"] is None, undone
            studio.call("redo")
            redone = studio.call("game.android_release", operation="status", config={})
            assert_profile(redone, profile)
            print("PASS configure undo/redo", flush=True)

            bad = {**profile, "scenes": ["missing.rtp"]}
            studio.call("game.android_release", operation="configure", config={"profile": bad})
            studio.call("project.save", path=str(first))
            expect_rejected(studio, "game.android_release", operation="preflight", config={})
            assert studio.call("game.android_release")["state"] == "idle"
            studio.call("game.android_release", operation="configure", config={"profile": profile})
            studio.call("project.save", path=str(first))
            studio.call("project.new")
            studio.call("project.open", path=str(first))
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                reopened = studio.call("game.android_release")
                if reopened["profile"] is not None:
                    break
                time.sleep(0.2)
            assert_profile(reopened, profile)
            print("PASS save/open RTP round trip", flush=True)

            cleared = studio.call(
                "game.android_release", operation="configure", config={"profile": None})
            assert cleared["profile"] is None, cleared
            assert studio.call("game.android_release", operation="status", config={})["profile"] is None
            print("PASS configure null clears profile", flush=True)

        finally:
            studio.try_call("project.new")
            studio.close()


if __name__ == "__main__":
    main()
