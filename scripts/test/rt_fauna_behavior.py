"""Read-only F6 probe checks. Use --live from outside the running Studio process."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHOD = "fauna.behavior.probe"


def offline():
    api = ROOT / "RayTrophiStudio/source/src/Api"
    for file in ("RtIpcFauna.cpp", "RtPlayerIpcPolicy.h", "RtIpcSecurity.cpp"):
        assert METHOD in (api / file).read_text(encoding="utf-8")
    python = (api / "RtPythonFauna.cpp").read_text(encoding="utf-8")
    assert 'def_submodule("behavior")' in python
    assert 'bindCall(behavior, "probe", rtapi::faunaBehaviorProbe)' in python
    overlay = json.loads((ROOT / "scripts/ipc_descriptor_overlay.json").read_text(encoding="utf-8"))
    assert overlay[METHOD]["access"] == "read"
    print("PASS behavior probe routing and read-only metadata")


def live():
    from rt_ipc import RtIpc, RtIpcError
    ipc = RtIpc()

    def probe(**kwargs):
        return ipc.call(METHOD, **kwargs)

    event = dict(kind="threat", at=[6, 0, 0], intensity=1, duration_s=0.2)
    args = dict(seed=17, species="animal.red_deer", steps=30, stimuli=[event])
    result = probe(**args)
    assert result == probe(**args)
    assert any(row["action"] == "flee" for row in result["trace"])
    wall = [[[2, -1, -3], [3, 2, 3]]]
    hidden = probe(**args, obstacles=wall)["trace"]
    assert hidden[0]["blocked_by_los"] and hidden[0]["reason"] == "occluded"
    assert all(row["action"] != "flee" for row in hidden)
    event["kind"] = "sound"
    heard = probe(**args, obstacles=wall)["trace"]
    assert heard[0]["reason"] == "heard"
    assert heard[2]["reason"] == "memory" and heard[2]["memory_age_s"] > 0
    assert heard[-1]["memory_age_s"] == -1
    event["intensity"] = 0.1
    assert probe(**args)["trace"][0]["reason"] == "out_of_range"
    event.update(kind="food", intensity=1)
    assert probe(**args)["trace"][0]["action"] == "walk"
    for invalid in (dict(steps=0), dict(seed=-1), dict(species="animal.invalid"),
                    dict(stimuli=[dict(event, duration_s=-1)]), dict(obstacles=[[1, 2]])):
        try:
            probe(**invalid)
        except RtIpcError:
            continue
        raise AssertionError(invalid)
    print("PASS replay, LOS, hearing, memory, food and validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    offline()
    if parser.parse_args().live:
        live()
