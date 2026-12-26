"""Offline recipe fixtures. --live additionally exercises an in-memory Studio draft."""
import argparse
import base64
import json
from pathlib import Path
import struct


def fixtures():
    root = Path(__file__).resolve().parents[2] / "docs/dev/creature_recipes"
    result = {}
    for preset in ("bear", "boar", "hare", "mountain_goat", "squirrel"):
        recipe = json.loads((root / f"{preset}.json").read_text(encoding="utf-8"))
        expected = "goat" if preset == "mountain_goat" else preset
        assert recipe["plan"] == "quadruped" and recipe["preset"] == expected
        assert recipe["id"] == "animal." + preset
        assert type(recipe["seed"]) is int and 0 <= recipe["seed"] < 2**32
        assert recipe["mix"] == {} and recipe["params"] == {}
        result[preset] = recipe
    return result


def live(recipe):
    from rt_ipc import RtIpc, RtIpcError

    call = RtIpc().call
    rows = call("fauna.author.families")["families"]
    assert all(set(row) == {"family", "summary"} for row in rows)
    assert any(row["family"] == "quadruped" for row in rows)
    detail = call("fauna.author.families", family="quadruped")["families"]
    assert len(detail) == 1 and "bear" in detail[0]["presets"]
    draft = call("fauna.author.build", recipe=recipe)["draft"]
    report = call("fauna.author.build", draft=draft, set={"mix": {"boar": 0.25}})
    assert report["draft"] == draft and report["foot_slip_mm"] <= 5.001
    assert len(report["triangles"]) == 3 and min(report["triangles"]) > 0
    assert report["min_limb_estimate_mm"] > 0
    for patch in ({"height": -1}, {"mix": {"boar": 1.1}}):
        try:
            call("fauna.author.build", draft=draft, set=patch)
        except RtIpcError as error:
            assert next(iter(patch)) in str(error)
        else:
            raise AssertionError(patch)
    reply = call("fauna.author.preview", draft=draft)
    png = base64.b64decode(reply["png_base64"], validate=True)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert struct.unpack(">II", png[16:24]) == (512, 512)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    options = parser.parse_args()
    recipes = fixtures()
    print("PASS: five recipe fixtures")
    if options.live:
        live(recipes["bear"])
        print("PASS: Studio draft edits, rejection and PNG sheet")
