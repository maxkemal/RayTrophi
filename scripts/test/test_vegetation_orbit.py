"""IPC contract checks for vegetation preview orbit and impostor cameras.

Run from a separate terminal while RayTrophi Studio is open.  All requests use
``save=False`` and only inspect the returned preview JPEG; no assets or scene
objects are written.
"""

import copy
import struct
import sys

from rt_ipc import RtIpc, RtIpcError


BASE = {
    "species": "English Oak",
    "parameters": {"seed": 42},
    "save": False,
}


def build(ipc, preview=None):
    request = dict(BASE)
    if preview is not None:
        request["preview"] = preview
    return ipc.call("vegetation.build", **request)


def assert_jpeg(result):
    assert isinstance(result, dict)
    jpeg = result.get("jpeg_hex", "")
    assert jpeg.startswith("ffd8") and jpeg.endswith("ffd9")
    assert result["stats"]["triangles"] > 0
    assert result["stats"]["leaves"] > 0


def expect_rejected(ipc, preview, field):
    try:
        build(ipc, preview)
    except RtIpcError as error:
        assert field in str(error), (field, error)
    else:
        raise AssertionError("accepted invalid preview: %r" % preview)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")
    ipc = RtIpc()
    try:
        # Omitted preview settings are the orthographic, 32-degree default.
        defaults = build(ipc, {})
        explicit_defaults = build(
            ipc, {"yaw": 32, "pitch": 0, "zoom": 1,
                  "perspective": False, "impostor": False}
        )
        assert_jpeg(defaults)
        assert_jpeg(explicit_defaults)
        assert defaults["jpeg_hex"] == explicit_defaults["jpeg_hex"]

        # Yaw selects the nearest of eight 45-degree billboard views.  Angles
        # within the same bucket are identical, while crossing a bucket is not.
        yaw_10 = build(ipc, {"impostor": True, "yaw": 10})
        yaw_20 = build(ipc, {"impostor": True, "yaw": 20})
        yaw_30 = build(ipc, {"impostor": True, "yaw": 30})
        yaw_wrap = build(ipc, {"impostor": True, "yaw": 360})
        assert yaw_10["jpeg_hex"] == yaw_20["jpeg_hex"]
        assert yaw_30["jpeg_hex"] != yaw_10["jpeg_hex"]
        assert yaw_wrap["jpeg_hex"] == yaw_10["jpeg_hex"]
        tile = yaw_10["impostor"]
        assert tile["index"] == 0 and tile["views"] == 8 and tile["span_m"] > 0
        assert tile["png_hex"].startswith("89504e470d0a1a0a")
        assert tile["png_hex"] == yaw_wrap["impostor"]["png_hex"]
        sheet = build(ipc, {"impostor": True, "atlas": True, "yaw": 30})
        assert_jpeg(sheet)
        assert sheet["impostor"]["png_hex"] == yaw_30["impostor"]["png_hex"]
        atlas = sheet["impostor"]["atlas"]
        assert (atlas["columns"], atlas["rows"], atlas["yaw_step"]) == (4, 2, 45)
        assert len(atlas["center_m"]) == 3
        blob = bytes.fromhex(atlas["png_hex"])
        assert blob[:8] == bytes.fromhex("89504e470d0a1a0a")
        assert struct.unpack_from(">II", blob, 16) == (4 * atlas["tile_px"], 2 * atlas["tile_px"])
        assert blob[25] == 6  # RGBA
        assert "atlas" not in tile
        small = build(ipc, {"impostor": True, "atlas": True, "mip": 3, "yaw": 30})["impostor"]
        assert small["index"] == sheet["impostor"]["index"]
        assert small["span_m"] == sheet["impostor"]["span_m"]
        assert small["mip"] == 3 and small["tile_px"] == small["atlas"]["tile_px"] == 20
        assert struct.unpack_from(">II", bytes.fromhex(small["png_hex"]), 16) == (20, 20)
        assert struct.unpack_from(">II", bytes.fromhex(small["atlas"]["png_hex"]), 16) == (80, 40)
        expect_rejected(ipc, {"mip": 0}, "preview.mip")
        for bad in (-1, 6, 1.5, True, "2", 2**32):
            expect_rejected(ipc, {"impostor": True, "mip": bad}, "preview.mip")
        expect_rejected(ipc, {"atlas": True}, "preview.atlas")
        expect_rejected(ipc, {"impostor": True, "atlas": 1}, "preview.atlas")

        # Perspective and impostor are real camera modes and produce a stable
        # JPEG on repetition.  Pitch is expressed in degrees.
        perspective = build(ipc, {"perspective": True})
        perspective_again = build(ipc, {"perspective": True})
        pitched = build(ipc, {"pitch": 35})
        impostor = build(ipc, {"impostor": True})
        assert_jpeg(perspective)
        assert_jpeg(pitched)
        assert_jpeg(impostor)
        assert perspective["jpeg_hex"] == perspective_again["jpeg_hex"]
        assert perspective["jpeg_hex"] != defaults["jpeg_hex"]
        assert pitched["jpeg_hex"] != defaults["jpeg_hex"]
        assert impostor["jpeg_hex"] != defaults["jpeg_hex"]

        # A/B previews use the same camera contract and return JPEGs in both
        # the main result and its reference result.
        paired = copy.deepcopy(BASE)
        paired["preview"] = {
            "yaw": 90,
            "pitch": -20,
            "zoom": 1.15,
            "perspective": True,
            "reference": {"species": "English Oak", "parameters": {"seed": 7}},
        }
        result = ipc.call("vegetation.build", **paired)
        assert_jpeg(result)
        assert_jpeg(result["reference"])
        assert result["jpeg_hex"] != result["reference"]["jpeg_hex"]

        # Pitch is inclusive at both ends, but values outside it are rejected.
        expect_rejected(ipc, {"impostor": 1}, "preview.impostor")
        expect_rejected(ipc, {"perspective": "yes"}, "preview.perspective")
        assert_jpeg(build(ipc, {"pitch": -90}))
        assert_jpeg(build(ipc, {"pitch": 90}))
        expect_rejected(ipc, {"pitch": -90.01}, "preview.pitch")
        expect_rejected(ipc, {"pitch": 90.01}, "preview.pitch")

        # Impostor mode is only valid for its canonical front-facing unit
        # camera and cannot be combined with perspective or an A/B reference.
        expect_rejected(ipc, {"impostor": True, "perspective": True},
                        "preview.impostor")
        expect_rejected(ipc, {"impostor": True, "pitch": 1},
                        "preview.impostor")
        expect_rejected(ipc, {"impostor": True, "zoom": 1.01},
                        "preview.impostor")
        expect_rejected(
            ipc,
            {"impostor": True,
             "reference": {"species": "English Oak", "parameters": {"seed": 7}}},
            "preview.impostor",
        )
    finally:
        ipc.close()
    print("VEGETATION ORBIT PREVIEW PASSED")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Usage: test_vegetation_orbit.py")
    main()
