"""Run only in a disposable empty Studio session. Checks P35 without touching user projects."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rt_ipc import RtIpc


def main():
    with TemporaryDirectory(prefix="rt_codex_studio_") as folder:
        ipc = RtIpc()
        call = ipc.call
        assert not call("scene.list_objects") and not call("rig.list_characters"), "empty scene required"
        project = Path(folder) / "P35.rtp"
        name = "StudioCheckHawk"
        catalog = {r["body"] for r in call("rig.list_bodies") if r["rig_found"]}
        assert {"wolf", "crow", "hawk"} <= catalog
        call("rig.create_body", character=name, body="hawk")
        original = [call(m) for m in ("camera.get", "select.list", "rig.get_selection")]
        call("project.save", path=str(project))
        before = json.loads(project.read_text(encoding="utf-8-sig"))
        try:
            call("rig.studio", character=name)
            call("project.save", path=str(project))
            after = json.loads(project.read_text(encoding="utf-8-sig"))
            assert before["cameras"] == after["cameras"]
            assert "__CharacterStudioGround" not in json.dumps(after)
            for key in before:
                if any(word in key for word in ("visibility", "render_settings", "objects")):
                    assert before[key] == after[key], key
        finally:
            call("rig.studio", character="")
        assert original == [call(m) for m in ("camera.get", "select.list", "rig.get_selection")]
        for motion in ("flap", "flap_glide", "glide", "settle", "unfold", "stand"):
            report = call("rig.preview_motion", character=name, motion=motion)
            assert report["seconds"] > 0
        call("project.new")
        ipc.close()
        print("PASS Character Studio isolation, save, restore and bird motions")


if __name__ == "__main__":
    main()
