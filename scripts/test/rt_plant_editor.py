"""External Studio IPC. Optional --preferences writes and restores personal settings."""
import argparse
from rt_ipc import RtIpc, RtIpcError


def reject(q, method, field, **params):
    try:
        q(method, **params)
    except RtIpcError as exc:
        assert field in str(exc), exc
    else:
        raise AssertionError((method, field))


def paint(q):
    def preview(dabs):
        return q("vegetation.build", species="English Oak", save=False, preview={"yaw": 24},
                 parameters={"seed": 7, "texturePaint": dabs})

    brush = q("vegetation.draft", action="mesh_brush")
    assert set(brush) == {"radius", "rgb", "opacity", "spacing", "falloff"}
    before = preview([])
    assert "texturePaint" not in before["recipe"]
    dab = dict(slot="leaf", u=0.5, v=0.5, rgb=[1, 0, 1], opacity=1, radius=0.12, falloff=0.4)
    for slot in ("bark", "leaf"):
        dabs = [dict(dab, slot=slot, u=x/5, v=y/5) for x in range(6) for y in range(6)]
        after = preview(dabs)
        assert after["recipe"]["texturePaint"] == dabs
        assert after["stats"]["paint_dabs"] == len(dabs)
        assert after["jpeg_hex"] != before["jpeg_hex"]
        assert after["jpeg_hex"] == preview(dabs)["jpeg_hex"]
        for key in ("bounds_min", "bounds_max", "triangles", "leaves", "vertices"):
            assert after["stats"][key] == before["stats"][key]
    for bad in ([dict(dab, slot="other")], [dict(dab, extra=True)], [dict(dab, rgb=[2, 0, 0])],
                [dict(dab, radius=0)], [dict(dab, falloff=-1)], [dab] * 513):
        reject(q, "vegetation.build", "texturePaint", species="English Oak", save=False,
               parameters={"texturePaint": bad})
    assert preview([])["jpeg_hex"] == before["jpeg_hex"]


def preferences(q, exercise):
    method = "vegetation.catalog_preferences"
    old = q(method)
    for field, value in (("height_em", 4), ("height_em", 49), ("grid", 1),
                         ("favorites", ["Silver Birch"] * 2), ("sort", "random")):
        reject(q, method, field, patch={field: value})
        assert q(method) == old
    if exercise:
        try:
            changed = dict(grid=False, category="tree", sort="height_desc", height_em=19.5,
                           favorites_only=True, favorites=["Silver Birch", "English Oak"])
            assert q(method, patch=changed) == changed
            assert q(method) == changed
        finally:
            assert q(method, patch=old) == old


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preferences", action="store_true")
    args = parser.parse_args()
    call = RtIpc().call
    preferences(call, args.preferences)
    paint(call)
    print("PASS plant preferences and atlas paint")
