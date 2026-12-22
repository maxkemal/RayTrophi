"""Read-only IPC checks for paired vegetation previews (B and A/reference)."""

import sys

from rt_ipc import RtIpc, RtIpcError


REQUEST = {
    "species": "English Oak",
    "parameters": {"seed": 42},
    "save": False,
    "preview": {
        "yaw": 32,
        "zoom": 1,
        "reference": {
            "species": "English Oak",
            "parameters": {"seed": 7},
        },
        "true_scale": True,
    },
}


def assert_preview(result):
    assert isinstance(result, dict)
    assert result.get("jpeg_hex", "").startswith("ffd8")
    assert result["jpeg_hex"].endswith("ffd9")
    assert result["stats"]["triangles"] > 0
    assert result["stats"]["leaves"] > 0
    assert result["stats"]["build_ms"] >= 0 and result["preview_ms"] >= 0
    assert result["stats"]["cache_hit"] is False
    assert result["preview_format"] == "jpeg"
    assert result["preview_bytes"] * 2 == len(result["jpeg_hex"])
    assert result["hex_ms"] >= 0
    assert "asset" not in result
    assert isinstance(result.get("recipe"), dict)


def expect_field(client, expected, **params):
    try:
        client.call("vegetation.build", **params)
    except RtIpcError as error:
        assert expected in str(error), (expected, error)
    else:
        raise AssertionError("accepted invalid vegetation.build request: " + expected)


def main():
    client = RtIpc()
    try:
        first = client.call("vegetation.build", **REQUEST)
        repeat = client.call("vegetation.build", **REQUEST)
        assert_preview(first)
        assert_preview(repeat)
        assert_preview(first["reference"])
        assert first["pair_ms"] >= first["preview_ms"] + first["reference"]["preview_ms"]
        assert_preview(repeat["reference"])

        # The same A/B recipe and camera must be byte-identical on repetition.
        assert first["jpeg_hex"] == repeat["jpeg_hex"]
        assert first["reference"]["jpeg_hex"] == repeat["reference"]["jpeg_hex"]
        assert first["stats"]["triangles"] == repeat["stats"]["triangles"]
        assert first["reference"]["stats"]["triangles"] == repeat["reference"]["stats"]["triangles"]
        assert first["recipe"]["seed"] == 42 and first["reference"]["recipe"]["seed"] == 7

        # With matching recipes the two views use the same light, scale and camera.
        same = dict(REQUEST, parameters={"seed": 7})
        pair = client.call("vegetation.build", **same)
        assert pair["jpeg_hex"] == pair["reference"]["jpeg_hex"]

        tall = dict(REQUEST, parameters={"seed": 7, "height": 24})
        shared = client.call("vegetation.build", **tall)
        tall["preview"] = dict(REQUEST["preview"], true_scale=False)
        fitted = client.call("vegetation.build", **tall)
        assert fitted["reference"]["jpeg_hex"] == pair["reference"]["jpeg_hex"]
        assert shared["reference"]["jpeg_hex"] != fitted["reference"]["jpeg_hex"]
        assert shared["reference"]["recipe"] == fitted["reference"]["recipe"]

        distinct = dict(REQUEST)
        distinct["parameters"] = {"seed": 43}
        distinct["preview"] = dict(REQUEST["preview"])
        distinct["preview"]["reference"] = dict(REQUEST["preview"]["reference"])
        distinct["preview"]["reference"]["parameters"] = {"seed": 8}
        other = client.call("vegetation.build", **distinct)
        assert_preview(other)
        assert_preview(other["reference"])
        assert first["jpeg_hex"] != other["jpeg_hex"]
        assert first["reference"]["jpeg_hex"] != other["reference"]["jpeg_hex"]

        expect_field(
            client,
            "preview.true_scale",
            species="English Oak",
            parameters={"seed": 42},
            save=False,
            preview={"yaw": 32, "zoom": 1, "true_scale": True},
        )
        expect_field(
            client,
            "preview.reference.parameters",
            species="English Oak",
            parameters={"seed": 42},
            save=False,
            preview={
                "yaw": 32,
                "zoom": 1,
                "reference": {
                    "species": "English Oak",
                    "parameters": "not an object",
                },
                "true_scale": True,
            },
        )
    finally:
        client.close()
    print("VEGETATION A/B PREVIEW PASSED")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Usage: test_vegetation_compare.py")
    main()
