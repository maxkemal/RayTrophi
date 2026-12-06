"""Check tone mapping against a running Player on a disposable open project."""

import hashlib
import math
from pathlib import Path

from rt_ipc import PLAYER_PIPE_NAME, RtIpc, RtIpcError


MODES = ("agx", "aces_fitted", "uncharted", "filmic", "linear", "reinhard")


def _assert_close(actual, expected, message):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-6), \
        f"{message}: expected {expected!r}, got {actual!r}"


def _assert_color(color, *, ev, gain, saturation, gamma, scene, saved):
    _assert_close(color["ev_compensation"], ev, "color.ev_compensation")
    _assert_close(color["gain"], gain, "color.gain")
    _assert_close(color["saturation"], saturation, "color.saturation")
    _assert_close(color["gamma"], gamma, "color.gamma")
    for key in ("gain", "saturation", "gamma"):
        _assert_close(color["scene"][key], scene[key], f"color.scene.{key}")
    assert color["saved"] == saved, color


def run(ipc):
    def operator(operation, **config):
        return ipc.call("player.operator", operation=operation, config=config)

    def tone():
        return operator("render.status")["tone_mapping"]

    def render_status():
        return operator("render.status")

    def color():
        return render_status()["color"]

    def set_color(**config):
        return operator("render.color", **config)

    def check_display_exposure(expected_gain, expected_mode):
        exposure = ipc.call("post.get_exposure")
        assert exposure["mode"] == expected_mode, exposure
        applied_ev = exposure["applied_ev"] if expected_mode == "auto_histogram" else 0.0
        _assert_close(exposure["display_exposure"],
                      expected_gain * 2 ** (exposure["ev"] + applied_ev),
                      "display exposure after metering")

    def set_mode(mode):
        return operator("render.tone_mapping", mode=mode)["tone_mapping"]

    project_path = operator("status")["project"]
    assert project_path, "Open a disposable project in Player before running this test"
    project = Path(project_path)
    digest = hashlib.sha256(project.read_bytes()).digest()
    original = tone()
    original_color = color()
    original_post = ipc.call("post.get")
    original_mode = ipc.call("post.get_exposure")["mode"]
    try:
        for mode in MODES:
            status = set_mode(mode)
            assert status == {"mode": mode, "active": mode, "scene": original["scene"]}, status
            assert ipc.call("post.get")["tone_mapping"] == mode

        before_invalid = tone()
        for invalid in (False, "invalid-curve"):
            try:
                set_mode(invalid)
            except RtIpcError as error:
                assert "tone mapping" in str(error), error
            else:
                raise AssertionError(f"accepted invalid tone mapping {invalid!r}")
        assert tone() == before_invalid

        mode = next(mode for mode in MODES if mode != original["scene"])
        set_mode(mode)
        ipc.call("project.open", path=str(project))
        assert tone() == {"mode": mode, "active": mode, "scene": original["scene"]}

        restored = set_mode("scene")
        assert restored == {"mode": "scene", "active": original["scene"], "scene": original["scene"]}
        assert "tone_mapping" not in operator("render.status")["saved"]
        assert ipc.call("post.get")["tone_mapping"] == original["scene"]
        assert hashlib.sha256(project.read_bytes()).digest() == digest

        # Color controls are a Player-local layer over the authored post
        # values.  Keep the authored values as the oracle for the scene side.
        scene = original_color["scene"]
        authored = ipc.call("post.get")
        for key in ("exposure", "gamma", "saturation"):
            _assert_close(authored[key], original_post[key], f"post.get.{key}")
        configured = {"ev_compensation": 1.0, "saturation": 2.0, "gamma": 1.25}
        current = set_color(**configured)["color"]
        assert current == color()
        _assert_color(
            current,
            ev=1.0,
            gain=scene["gain"] * 2.0,
            saturation=2.0,
            gamma=1.25,
            scene=scene,
            saved=configured,
        )
        assert ipc.call("post.get")["exposure"] == original_post["exposure"]
        assert ipc.call("post.get")["gamma"] == original_post["gamma"]
        assert ipc.call("post.get")["saturation"] == original_post["saturation"]
        check_display_exposure(scene["gain"] * 2.0, original_mode)

        # Partial patches merge, and the negative EV branch exercises the
        # reciprocal side of the gain formula.
        negative = set_color(ev_compensation=-1.0)
        _assert_color(
            negative["color"],
            ev=-1.0,
            gain=scene["gain"] * 0.5,
            saturation=2.0,
            gamma=1.25,
            scene=scene,
            saved={"ev_compensation": -1.0, "saturation": 2.0, "gamma": 1.25},
        )
        check_display_exposure(scene["gain"] * 0.5, original_mode)

        before_invalid = render_status()["color"]
        for invalid in (
            {"ev_compensation": 4.01},
            {"saturation": -0.01},
            {"gamma": 0.09},
            {"saturation": 1.0, "gamma": "bad"},
            {"reset": True, "gamma": 1.0},
            {"reset": False},
        ):
            try:
                set_color(**invalid)
            except RtIpcError:
                pass
            else:
                raise AssertionError(f"accepted invalid render.color patch {invalid!r}")
            assert render_status()["color"] == before_invalid

        # The local override survives reopening the same RTP, while the
        # authored scene values and project bytes remain untouched.
        ipc.call("project.open", path=str(project))
        reloaded = render_status()
        _assert_color(
            reloaded["color"],
            ev=-1.0,
            gain=scene["gain"] * 0.5,
            saturation=2.0,
            gamma=1.25,
            scene=scene,
            saved={"ev_compensation": -1.0, "saturation": 2.0, "gamma": 1.25},
        )

        # Reset is exclusive and clears both local layers, including a tone
        # override if one is present at the time of the call.
        set_mode("linear")
        reset_status = set_color(reset=True)
        _assert_color(
            reset_status["color"],
            ev=0.0,
            gain=scene["gain"],
            saturation=scene["saturation"],
            gamma=scene["gamma"],
            scene=scene,
            saved={},
        )
        check_display_exposure(scene["gain"], original_mode)
        assert reset_status["tone_mapping"]["mode"] == "scene"
        assert hashlib.sha256(project.read_bytes()).digest() == digest
        print("PASS: Player tone mapping and color controls, validation, reload, reset, scene defaults")
    finally:
        set_color(reset=True)
        if original_color["saved"]:
            set_color(**original_color["saved"])
        set_mode(original["mode"])
        if ipc.call("post.get")["tone_mapping"] != original["active"]:
            ipc.call("post.set_tone_mapping", tone_mapping=original["active"])


if __name__ == "__main__":
    client = RtIpc(PLAYER_PIPE_NAME)
    try:
        run(client)
    finally:
        client.close()
