"""External Studio IPC checks for layered plant surface painting."""

from rt_ipc import RtIpc, RtIpcError


SPECIES = "English Oak"
POINTS = [[x / 20, y / 20] for x in range(21) for y in range(21)]


def reject(call, field, **params):
    try:
        call("vegetation.build", **params)
    except RtIpcError as exc:
        assert field in str(exc), (field, exc)
    else:
        raise AssertionError(("accepted invalid", field, params))


def build(call, texture_paint=None, points=POINTS, **view):
    parameters = {"seed": 7}
    if texture_paint is not None:
        parameters["texturePaint"] = texture_paint
    return call("vegetation.build", species=SPECIES, save=False,
                preview={"yaw": 24, "surface": points, **view}, parameters=parameters)


def assert_surface_hits(result, count):
    hits = result.get("surface_hits")
    assert isinstance(hits, list) and len(hits) == count, hits
    for hit in hits:
        if hit is None:
            continue
        assert set(hit) == {"slot", "u", "v"}, hit
        assert hit["slot"] in ("bark", "leaf"), hit
        assert 0 <= hit["u"] <= 1 and 0 <= hit["v"] <= 1, hit


def main(call):
    base = build(call)
    assert_surface_hits(base, len(POINTS))
    assert base["stats"].get("paint_dabs", 0) == 0
    assert base["stats"].get("paint_layers", 0) == 0

    assert None in base["surface_hits"]
    hits = [p for p in base["surface_hits"] if p]
    assert hits, "No visible surface was captured"
    perspective = build(call, perspective=True, pitch=15)
    assert_surface_hits(perspective, len(POINTS))
    assert any(perspective["surface_hits"])
    assert perspective["surface_hits"] != base["surface_hits"]
    dab = {**hits[0], "rgb": [1, 0, 1],
           "opacity": 1, "radius": 0.12, "falloff": 0.4}
    hidden_layers = {"layers": [{"name": "hidden test", "visible": False,
                                  "opacity": 1, "blend": "normal", "dabs": [dab]}]}
    hidden = build(call, hidden_layers)
    assert hidden["recipe"]["texturePaint"] == hidden_layers
    assert hidden["stats"]["paint_dabs"] == 1
    assert hidden["stats"]["paint_layers"] == 1
    assert hidden["jpeg_hex"] == base["jpeg_hex"], "hidden paint changed preview"
    assert hidden["surface_hits"] == base["surface_hits"]
    for key in ("bounds_min", "bounds_max", "triangles", "leaves", "vertices"):
        assert hidden["stats"][key] == base["stats"][key]

    stamps = [{**dab, **hit} for hit in hits[:32]]
    visible_layers = {"layers": [{"name": "surface", "visible": True,
                                   "opacity": 0.8, "blend": "screen", "dabs": stamps}]}
    visible = build(call, visible_layers)
    assert visible["recipe"]["texturePaint"] == visible_layers
    assert visible["stats"]["paint_dabs"] == len(stamps)
    assert visible["stats"]["paint_layers"] == 1
    assert visible["jpeg_hex"] != base["jpeg_hex"]
    assert_surface_hits(visible, len(POINTS))
    assert visible["surface_hits"] == base["surface_hits"]
    lower = visible_layers["layers"][0]
    upper = dict(lower, name="Multiply", blend="multiply",
                 dabs=[dict(d, rgb=[0, 1, 0]) for d in stamps])
    pair = build(call, {"layers": [lower, upper]})
    reverse = build(call, {"layers": [upper, lower]})
    assert pair["stats"]["paint_layers"] == 2
    assert pair["jpeg_hex"] != reverse["jpeg_hex"]
    muted = build(call, {"layers": [lower, dict(upper, opacity=0)]})
    assert muted["jpeg_hex"] == visible["jpeg_hex"]
    reject(call, "surface", species=SPECIES, save=False,
           preview={"surface": POINTS, "impostor": True})

    for invalid in (
        {"layers": []},
        {"layers": [dict(lower, name="")]},
        {"layers": [dict(lower, visible=1)]},
        {"layers": [dict(lower, opacity=1.1)]},
        {"layers": [dict(lower, dabs=[dab] * 257)] * 2},
        {"layers": [{"name": "x", "visible": True, "opacity": 1,
                     "blend": "bad", "dabs": []}]},
        {"layers": [{"name": "x", "visible": True, "opacity": 1,
                     "blend": "normal", "dabs": [], "extra": 1}]},
        {"layers": [{"name": "x", "visible": True, "opacity": 1,
                     "blend": "normal"}]},
    ):
        reject(call, "texturePaint", species=SPECIES, save=False,
               preview={"surface": POINTS}, parameters={"texturePaint": invalid})

    too_many_layers = {"layers": [
        {"name": str(i), "visible": True, "opacity": 1, "blend": "normal", "dabs": []}
        for i in range(9)
    ]}
    reject(call, "texturePaint", species=SPECIES, save=False,
           preview={"surface": POINTS}, parameters={"texturePaint": too_many_layers})
    too_many_dabs = {"layers": [{"name": "full", "visible": True, "opacity": 1,
                                  "blend": "normal", "dabs": [dab] * 513}]}
    reject(call, "texturePaint", species=SPECIES, save=False,
           preview={"surface": POINTS}, parameters={"texturePaint": too_many_dabs})

    reject(call, "surface", species=SPECIES, save=False,
           preview={"surface": [[-0.1, 0.5]]}, parameters={"seed": 7})
    reject(call, "surface", species=SPECIES, save=False,
           preview={"surface": [[0.5, 0.5, 0.5]]}, parameters={"seed": 7})
    reject(call, "surface", species=SPECIES, save=False,
           preview={"surface": [[0, 0]] * 513}, parameters={"seed": 7})


if __name__ == "__main__":
    client = RtIpc()
    try:
        main(client.call)
    finally:
        client.close()
    print("PASS vegetation layered surface paint")
