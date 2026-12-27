"""Live IPC test for M1 mechanical rig capabilities (mech.*) in an empty scene."""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc, RtIpcError  # noqa: E402


def main() -> int:
    ipc = RtIpc()
    call = ipc.call
    rig_name = "rt_mech_ipc_test_rig"
    body_obj = "rt_mech_body"
    wheel_obj = "rt_mech_wheel_fl"
    door_obj = "rt_mech_door"

    def cleanup() -> None:
        for fn in (
            lambda: call("mech.remove", name=rig_name),
            lambda: call("scene.delete", name=door_obj),
            lambda: call("scene.delete", name=wheel_obj),
            lambda: call("scene.delete", name=body_obj),
        ):
            try:
                fn()
            except RtIpcError:
                pass

    cleanup()
    try:
        call("scene.add_primitive", type="cube", name=body_obj, size=1.0)
        call("scene.add_primitive", type="cylinder", name=wheel_obj, size=0.35)
        call("scene.add_primitive", type="cube", name=door_obj, size=0.5)

        definition = {
            "body": {"object": body_obj, "mass": 1200.0, "center_of_mass": [0.0, 0.45, 0.0]},
            "parts": [
                {
                    "id": "wheel_fl",
                    "object": wheel_obj,
                    "parent": "",
                    "joint": "spin",
                    "pivot": [-0.8, 0.0, 1.2],
                    "axis": [1.0, 0.0, 0.0],
                },
                {
                    "id": "door",
                    "object": door_obj,
                    "parent": "",
                    "joint": "hinge",
                    "channel": "door.main",
                    "min": 0.0,
                    "max": 1.0,
                    "rate": 10.0,
                    "pivot": [1.0, 0.8, 0.0],
                    "axis": [0.0, 1.0, 0.0],
                },
            ],
            "wheels": [{"part": "wheel_fl", "radius": 0.35, "steer": 1.0}],
        }

        call("mech.create", name=rig_name, definition=definition)
        got = call("mech.get", name=rig_name)
        assert len(got.get("parts", [])) == 2, f"unexpected parts: {got}"

        # Drive door hinge channel
        call("mech.set_channel", name=rig_name, channel="door.main", value=0.6)
        time.sleep(0.15)
        ch = call("mech.get_channels", name=rig_name)
        assert abs(ch.get("door.main", 0.0) - 0.6) < 1e-4, f"channel mismatch: {ch}"

        # Move body +10 m along +Z and verify wheel rotation (10 / 0.35 = 28.571 rad mod 2pi)
        call("scene.set_transform", name=body_obj, translation=[0.0, 0.0, 10.0])
        time.sleep(0.15)
        st = call("mech.state", name=rig_name)
        spin = st.get("derived", {}).get("wheel.0.spin", st.get("values", {}).get("wheel_fl", 0.0))
        expected_wrapped = (10.0 / 0.35) % (2.0 * math.pi)
        assert abs(spin - expected_wrapped) < 0.05, (
            f"wheel spin mismatch: got={spin:.4f}, expected={expected_wrapped:.4f}"
        )

        # Save, remove, load round-trip
        fd, tmp_path = tempfile.mkstemp(suffix=".mech.json")
        os.close(fd)
        try:
            call("mech.save", name=rig_name, path=tmp_path)
            call("mech.remove", name=rig_name)
            call("mech.load", name=rig_name, path=tmp_path)
            st2 = call("mech.state", name=rig_name)
            assert st2.get("mode") == "kinematic"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        # Negative validation test
        failed = False
        try:
            call("mech.create", name="", definition=definition)
        except RtIpcError:
            failed = True
        assert failed, "expected RtIpcError on empty rig name"

        print(f"PASS: rt_mech_ipc.py (wheel_spin={spin:.4f} rad, expected={expected_wrapped:.4f})")
        return 0
    finally:
        cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
