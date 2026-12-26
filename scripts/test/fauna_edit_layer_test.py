"""External Studio probe. Pass a painted and sculpted add_editable object name.
Creates two additional scene objects. Run only against a disposable test scene.
"""
import argparse
import json


def verify(call, name):
    capture = "fauna.author.capture_edits"
    apply = "fauna.author.apply_edits"
    first = call(capture, object=name)
    edits = json.loads(json.dumps(first["edits"]))
    assert first["max_error_mm"] <= 0.5
    assert any(r["samples"] for r in edits["regions"].values()), "sculpt first"
    assert edits["paint"]["png"], "paint first"
    rebuilt = call(apply, recipe=first["recipe"], edits=edits)
    assert rebuilt["object"] != name and not rebuilt["warnings"], rebuilt["warnings"]
    second = call(capture, object=rebuilt["object"])
    assert second["max_error_mm"] <= 0.5
    assert second["edits"]["paint"] == edits["paint"], "layer metadata or PNG changed"
    assert any(r["samples"] for r in second["edits"]["regions"].values())
    orphan = "missing_horn/root"
    edits["regions"][orphan] = next(r for r in edits["regions"].values() if r["samples"])
    changed = call(apply, recipe=first["recipe"], edits=edits)
    assert any(orphan in warning for warning in changed["warnings"])
    third = call(capture, object=changed["object"])
    assert third["edits"]["regions"][orphan] == edits["regions"][orphan]
    print("PASS", first["max_error_mm"], second["max_error_mm"], "mm, identical paint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object")
    args = parser.parse_args()
    from rt_ipc import RtIpc

    verify(RtIpc().call, args.object)
