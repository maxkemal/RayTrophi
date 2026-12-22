"""Offline Q1 contracts. --disposable also saves and reopens a NEW empty Studio scene."""
import argparse
import json
import math
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def offline():
    src = ROOT / "RayTrophiStudio/source"
    scene = (src / "src/Vegetation/VegetationScene.cpp").read_text(encoding="utf8")
    shader = src / "shaders"
    rt = (shader / "closesthit.rchit").read_text(encoding="utf8")
    rf = (shader / "material_preview_frag.frag").read_text(encoding="utf8")
    scatter = (shader / "bsdf_scatter.glsl").read_text(encoding="utf8")
    assert "mat->translucent = leafShare(source)" in scene
    assert "std::bit_cast<uint32_t>(share)" in scene
    assert "gain / (3.0f + gain)" in scene
    assert "backLight ? -signedCos : signedCos" in rt
    assert "dot(geomNormal, wi) < 0.0 ? -geomNormal : geomNormal" in rt
    assert "1.0 / max(pTrans," not in scatter
    assert "if (r < pTrans)" in scatter
    assert "receiver, shadowN, L" in rf and "(-rawNdotL * translucency)" in rf
    assert "worldDirToUV(-N)" in rf
    coverage = (src / "src/Viewport/MaterialPreviewCoverage.cpp").read_text(encoding="utf8")
    assert "!(m.translucent <= 0.0f) && (m.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) == 0u" in coverage
    assert "RT_SPEC_EXT_LOBES ? clamp(mat.translucent" not in rf
    assert "RT_SPEC_THIN_DIFFUSE ? clamp(mat.translucent" in rf
    assert "constant_id = 14) const bool RT_SPEC_THIN_DIFFUSE = true" in rf
    assert "out.entries[14].constantID = 14u" in coverage
    assert "materialNeedsThinDiffuse(i)" in coverage and "materialNeedsThinDiffuse(id)" in coverage
    assert coverage.count("kMpSpecClearcoatIrid | kMpSpecThinDiffuse") == 2
    header = (src / "include/Backend/VulkanViewportBackend.h").read_text(encoding="utf8")
    assert "kMpSpecClearcoatIrid | kMpSpecThinDiffuse" in header
    backend = (src / "src/Backend/VulkanBackend.cpp").read_text(encoding="utf8")
    viewer = (src / "src/Core/RuntimeSceneViewer.cpp").read_text(encoding="utf8")
    hud = (src / "include/UI/PlayerRenderHud.h").read_text(encoding="utf8")
    assert "pollRTPipelineBuild(/*block=*/tex == nullptr && !directPlayer)" in backend
    wait = viewer.index("getRTPipelineStatus().state == Backend::RTPipelineStatus::State::Compiling")
    assert wait < viewer.index("refresh_requested_ = true", wait) < viewer.index("++direct_rt_unpublished_attempts_")
    assert hud.index('build.state == "compiling"') < hud.index("if (!hasFrame)")
    assert "bool backlit = sssAmount > 0.0 || translucency > 0.0" in rf
    assert "NdotL - rawNdotL * translucency" in rf
    for text in (rt, rf):
        assert "sqrt(a + (1.0 - a) * 0.42 * grazing * grazing)" in text
    for x in (-1, -0.5, 0, 0.5, 1):
        for t in (0, 0.295775, 0.5, 1):
            assert math.isclose(max(x, 0) - x*t, max(x, 0)*(1-t) + max(-x, 0)*t)
    for rough in (0.04, 0.35, 0.57, 1):
        for g in (0, 0.5, 1):
            filtered = math.sqrt(rough**2 + (1-rough**2)*0.42*g*g)
            assert rough <= filtered <= 1 and (g or filtered == rough)
    for gain in (0, 0.001, 0.51, 1, 1.26, 3):
        share = gain / (3 + gain)
        assert 0 <= share <= 0.5
        for angle in (0, 45, 85):
            cosine = math.cos(math.radians(angle))
            # One light sample, no transmitted GGX. Hold total diffuse energy fixed.
            factor = (1 - 0.04) * 20 / (21 * math.pi)
            sides = [factor * max(0, c) * (1 - share) + factor * max(0, -c) * share
                     for c in (cosine, -cosine)]
            assert math.isclose(sum(sides), factor * cosine)
            assert (sides[1] > 0) == (gain > 0)
    # The independent reference excludes Fresnel. Validate side selection
    # using a face-forward normal so reversing vertex winding preserves the result.
    reference = ROOT / "docs/dev/VEG_AG_Q63_66/63_q1_analytic.json"
    if reference.is_file():
        rows = json.loads(reference.read_text(encoding="utf8"))["rows"]
        assert len(rows) == 48
        for row in rows:
            n = -1 if row["normalFlipped"] else 1
            oriented = -n if n < 0 else n
            light = math.cos(math.radians(row["angleDeg"]))
            if row["side"] == "back":
                light = -light
            cosine = oriented * light
            weight = row["T"] if cosine < 0 else 1 - row["T"]
            expected = row["transmittedDiffuse" if cosine < 0 else "reflectedDiffuse"]
            assert math.isclose(row["albedo"] * abs(cosine) * weight / math.pi,
                                expected, abs_tol=1e-6)
        print("PASS 48 analytical front/back cases")
    print("PASS Q1 source contracts and analytic split")


def live(q, folder):
    from vegetation_session_guard import require_clean_draft
    require_clean_draft(q)
    if (q("project.path") or q("scatter.list_groups") or
            q("scene.list_objects") not in ([], ["Default_Cube"])):
        raise RuntimeError("Use a fresh disposable Studio session.")
    folder.mkdir(parents=True, exist_ok=False)
    params = dict(seed=7, meshQuality="scatter")

    def make(index, gain):
        return q("vegetation.scene_apply", species="English Oak", name=f"Q1_{index}",
                 position=[index * 12, 0, 0], parameters=dict(params, transmission=gain))

    def slot(plant, kind):
        return next(n for n in plant["materials"] if n.startswith("Plant_" + kind + "_"))

    a, b, repeat = make(0, 0), make(1, 1.26), make(2, 1.26)
    assert slot(a, "Leaf") != slot(b, "Leaf")
    assert slot(a, "Bark") == slot(b, "Bark")
    assert b["materials"] == repeat["materials"]
    edit = {k: b[k] for k in ("species", "object", "revision", "source_id")}
    changed = q("vegetation.scene_apply", **edit, parameters=dict(params, transmission=3))
    assert slot(changed, "Leaf") != slot(b, "Leaf")
    for operation, expected in (("undo", b), ("redo", changed)):
        q(operation)
        assert q("vegetation.scene_get", object=b["object"])["materials"] == expected["materials"]
        assert q("vegetation.scene_get", object=repeat["object"])["materials"] == repeat["materials"]
    grass = q("vegetation.scene_apply", species="Short Meadow", name="Q1_grass",
              position=[0, 0, 5], parameters=params)
    cases = [(a, 0), (repeat, 1.26 / 4.26), (changed, 0.5), (grass, 0.25)]
    for index in range(2):
        path = folder / f"Q1_{index}.rtp"
        q("project.save", path=str(path))
        shared = json.loads(Path(str(path) + ".shared").read_text(encoding="utf8"))
        rows = {m["name"]: m for m in shared["materials"]["materials"]}
        for plant, share in cases:
            row = rows[slot(plant, "Leaf")]
            assert math.isclose(row["translucent"], share, abs_tol=1e-6), row["name"]
            assert row["transmission"] == 0
            if plant is not grass:
                assert rows[slot(plant, "Bark")]["translucent"] == 0
        if index == 0:
            q("project.open", path=str(path))
            for plant, _ in cases:
                restored = q("vegetation.scene_get", object=plant["object"])
                assert restored["materials"] == plant["materials"]
    print("PASS Q1 material reuse, undo/redo and RTP round trip", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disposable", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    offline()
    if args.disposable:
        from rt_ipc import RtIpc
        client = RtIpc()
        try:
            live(client.call, ROOT / "docs/dev/.captures" / ("veg-q1-" + uuid4().hex))
        finally:
            client.close()
