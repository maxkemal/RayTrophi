"""Read-only IPC smoke checks for the built-in vegetation species catalog.

This test deliberately uses ``save=False`` throughout: it is safe to run against
an open Studio and does not create or mutate project/asset files.
"""

import json
import sys
from pathlib import Path

from rt_ipc import RtIpc, RtIpcError


SPECIES = ("English Oak", "Scots Pine", "Weeping Willow")
STANDALONE_FORMS = ("shrub", "grass", "flower", "fern", "landscape")
FIXTURE_NAMES = {
    "English Oak": "oak_seed1.summary.json",
    "Scots Pine": "pine_seed1.summary.json",
    "Weeping Willow": "willow_seed1.summary.json",
}

NEW_TREE_ORDER = (
    "West Himalayan Spruce", "Red Spruce", "Engelmann Spruce", "Serbian Spruce",
    "Oriental Spruce", "Myracrodruon urundeuva", "Tonka Bean Tree", "African Mahogany",
    "Bigleaf Mahogany", "Andean Cedar", "Longan", "Spanish Cedar", "South American Cedar",
    "Loxopterygium huasango",
)
AG29_ORDER = (
    "American Elm", "Andean Podocarp", "Andean Walnut", "Baru Tree",
    "Basket Willow", "Black Walnut", "Black Willow", "Blackwood",
    "Blue Oak", "Brazilian Rosewood", "Crack Willow", "Gambel Oak",
    "Garry Oak", "Kiaat", "Konara Oak", "Msasa",
    "Overcup Oak", "Scarlet Oak", "Sessile Oak", "Shumard Oak",
    "Slippery Elm", "Sugar Apple", "Willow Oak", "Mountain Pine",
)
AG31_ORDER = (
    "Arjun Tree", "Black Ash", "Boxelder",
    "Chilean Laurel", "Narrow-leaved Ash", "Sausage Tree",
)


def _load_ag30_order():
    path = Path(__file__).resolve().parents[2] / "scripts" / "vegetation" / "bark30.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = payload.get("species", payload) if isinstance(payload, dict) else payload
    if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
        raise AssertionError("bark30.json must contain a species list")
    if len(names) != len(set(names)):
        raise AssertionError("bark30.json contains duplicate species")
    return tuple(names)


AG30_ORDER = _load_ag30_order()
CONFIG = Path(__file__).resolve().parents[1] / "vegetation"
AG44_ORDER = tuple(json.loads((CONFIG / "trees44.json").read_text(encoding="utf8")))
AG48_ORDER = tuple(json.loads((CONFIG / "trees48.json").read_text(encoding="utf8")))
CATALOG_TREE_COUNT = 135 + len(AG30_ORDER) + len(AG44_ORDER) + len(AG48_ORDER)
PLATE_ORDER = ("Cashew", "Durian", "Mexican White Oak", "Ombu", "Roble Beech", "Sandpaper Tree")
PINE_MIX_ORDER = ("Chir Pine", "Rocky Mountain Bristlecone Pine")
BUTTRESS_ORDER = ("Giant Yellow Fig", "Wild Fig", "Cariniana legalis")
NATIVE_PLANT_COUNT = 14 + len(json.loads((CONFIG / "approx_ids.json").read_text(encoding="utf8")))
NATIVE_PLANT_COUNT += len(json.loads((CONFIG / "garden_presets.json").read_text(encoding="utf8")))
NATIVE_PLANT_COUNT += 5  # Ivy, three hedges and Mixed Border
BIRCH_ORDER = (
    "Silver Birch", "Paper Birch", "Downy Birch", "River Birch", "Gray Birch",
    "Erman’s Birch", "Heart-leaved Paper Birch",
)
OVAL_WAVE3_ORDER = (
    "Breadfruit", "Grey Alder", "Japanese Blue Oak", "Japanese Hornbeam",
    "Karaka", "Oriental Hackberry", "South American Sapote", "White Alder",
    "White Beam", "White Stinkwood",
)
OVAL_WAVE4_ORDER = (
    "Camphor Tree", "Chinese Tallow Tree", "Fremont Cottonwood", "Grey Willow",
    "Japanese Elm", "Japanese Linden", "Large-leaved Lime", "Lombardy", "Sal",
    "Silver Lime", "Water Tupelo",
)


def _fixture_stats(species):
    path = Path(__file__).resolve().parents[2] / "tests" / "vegetation_fixtures" / FIXTURE_NAMES[species]
    summary = json.loads(path.read_text(encoding="utf-8"))
    geometry = summary["geometry"]
    triangles = geometry["bark"]["triangles"] + geometry["leaf"]["triangles"]
    return triangles, summary["leaves"]


def _assert_preview(result, species, seed):
    assert isinstance(result, dict)
    assert result.get("jpeg_hex", "").startswith("ffd8")
    assert result["jpeg_hex"].endswith("ffd9")
    assert result["recipe"]["species"] == species
    assert result["recipe"]["seed"] == seed
    assert result["stats"]["triangles"] == _fixture_stats(species)[0]
    assert result["stats"]["leaves"] == _fixture_stats(species)[1]
    assert result["preview_ms"] >= 0
    assert "asset" not in result


def _expect_invalid(client, **params):
    try:
        client.call("vegetation.build", **params)
    except RtIpcError as error:
        assert "species" in str(error).lower(), error
    else:
        raise AssertionError("accepted invalid vegetation species")


def _assert_tree_parity(client, catalog, focused=False, batch_id=None, selected=None):
    mismatches = []
    root = Path(__file__).resolve().parents[2] / "tests" / "vegetation_fixtures"
    pack = json.loads((root / "pine_plate_parity_pack.json").read_text(encoding="utf-8"))
    manifest = root / "broadleaf_candidates" / "manifest.json"
    trees = [(row["name"], row["slug"], "conifer", "pine_candidates")
             for row in pack["species"]]
    for row in json.loads(manifest.read_text(encoding="utf-8"))["candidates"]:
        trees.append((row["species"], row["slug"], "spreading", "broadleaf_candidates"))
    for family, names in (
        ("remaining_candidates", ("Gray Pine", "Two-needle Pinyon", "Chestnut Oak",
                                  "Kermes Oak", "Portuguese Oak", "Southern Live Oak",
                                  "Sitka Spruce", "White Spruce")),
        ("compound_candidates", ("Carob", "Neem", "African Blackwood", "Chinese Pistache")),
        ("compound_wave2", ("Mopane", "Sweet Thorn", "Indian Rosewood", "Wild Plum")),
        ("compound_wave3", ("Honey Locust", "Magonia pubescens", "Crabwood", "Tamarind",
                            "Schinopsis brasiliensis", "Mockernut Hickory")),
        ("oval_candidates", ("American Basswood", "Siberian Elm", "Japanese Beech",
                             "American Beech")),
        ("oval_wave2", ("Sawtooth Oak", "Fiddle-leaf Fig", "Balsam Poplar", "Wych Elm",
                        "English Holly", "Red Alder", "American Hornbeam", "Sacred Fig")),
        ("spruce_wave2", NEW_TREE_ORDER[:5]),
        ("compound_wave4", NEW_TREE_ORDER[5:11]),
        ("compound_wave5", NEW_TREE_ORDER[11:]),
    ):
        for name in names:
            slug = name.lower().replace(" ", "_").replace("-", "_")
            is_conifer = name.endswith(" Spruce") or name in ("Gray Pine", "Two-needle Pinyon")
            form = "conifer" if is_conifer else "spreading"
            trees.append((name, slug, form, family))
    birches = json.loads((root / "birch_wave1" / "manifest.json").read_text(encoding="utf-8"))
    assert tuple(row["species"] for row in birches["species"]) == BIRCH_ORDER
    trees.extend((row["species"], row["slug"], "spreading", "birch_wave1")
                 for row in birches["species"])
    for family, order in (("oval_wave3", OVAL_WAVE3_ORDER), ("oval_wave4", OVAL_WAVE4_ORDER),
                          ("oval_buttress", BUTTRESS_ORDER)):
        batch = json.loads((root / family / "manifest.json").read_text(encoding="utf-8"))
        assert tuple(row["species"] for row in batch["exportedSpecies"]) == order
        trees.extend((row["species"], row["slug"], "spreading", family)
                     for row in batch["exportedSpecies"])
    for family, order, form in (("oval_plate_block", PLATE_ORDER, "spreading"),
                                ("pine_mix", PINE_MIX_ORDER, "conifer")):
        batch = json.loads((root / family / "manifest.json").read_text(encoding="utf-8"))
        ready = [row for row in batch["exportedSpecies"] if row["ready"]]
        assert tuple(row["species"] for row in ready) == order
        trees.extend((row["species"], row["slug"], form, family) for row in ready)
    for family, order in (("ready35", AG29_ORDER), ("arrangement", AG31_ORDER)):
        batch = json.loads((root / family / "manifest.json").read_text(encoding="utf-8"))
        rows = {row["species"]: row for row in batch["exportedSpecies"]}
        for name in order:
            form = "conifer" if name == "Mountain Pine" else "spreading"
            trees.append((name, rows[name]["slug"], form, family))
    if AG30_ORDER:
        batch = json.loads((root / "bark_only" / "manifest.json").read_text(encoding="utf-8"))
        rows = {row["species"]: row for row in batch["exportedSpecies"]}
        for name in AG30_ORDER:
            row = rows[name]
            form = "conifer" if row["family"].startswith("pine/") else "spreading"
            trees.append((name, row["slug"], form, "bark_only"))
    if focused:
        trees = [row for row in trees if row[0] == "Blackwood" or row[3] == "bark_only"]
        assert [row[0] for row in trees] == ["Blackwood", *AG30_ORDER]
    else:
        if batch_id:
            trees.clear()
        for number, order, file in (
            (44, AG44_ORDER, "ag34_45/44/entries.jsonl"),
            (48, AG48_ORDER, "ag46_48/48/remaining_477.jsonl"),
        ):
            if batch_id and batch_id != number:
                continue
            items = [json.loads(line) for line in (root / file).read_text(encoding="utf8").splitlines()]
            by_name = {row["displayName"]: row for row in items}
            for name in order:
                row = by_name[name]
                folder = Path(row["existingFixturePath"])
                form = "conifer" if row["family"].startswith("pine/") else "spreading"
                trees.append((name, folder.name, form, folder.parent.name))
    if selected is not None:
        trees = [row for row in trees if row[0] in selected]
        assert {row[0] for row in trees} == selected
    for name, slug, form, family in trees:
        assert name in catalog["species"], name
        assert catalog["growth_forms"][name] == form, name
        if family == "birch_wave1":
            schema = client.call("vegetation.parameters", species=name)
            assert schema["species"] == name and schema["growth_form"] == form
            fields = {field["name"] for field in schema["parameters"]}
            assert {"height", "droop", "peelAmount", "peelLift"} <= fields
        if name.endswith(" Spruce"):
            schema = client.call("vegetation.parameters", species=name)
            assert schema["growth_form"] == "conifer", (name, schema)
            fields = {field["name"]: field for field in schema["parameters"]}
            for key in ("leafPairs", "needleBundle", "needleRise"):
                assert "available" not in fields[key], (name, fields[key])
            assert "available" in fields["pinnae"]
        if family.startswith("compound_"):
            schema = client.call("vegetation.parameters", species=name)
            assert schema["growth_form"] == "spreading", (name, schema)
            fields = {field["name"]: field for field in schema["parameters"]}
            for key in ("leafPairs", "pinnae", "terminalLeaf"):
                assert "available" not in fields[key], (name, fields[key])
            assert "available" in fields["needleBundle"]
        folder = root if slug == "aleppo_pine" else root / family / slug
        for seed in (1, 7, 42):
            path = folder / f"{slug}_seed{seed}.summary.json"
            ref = json.loads(path.read_text(encoding="utf-8"))
            result = client.call("vegetation.build", species=name,
                                 parameters={"seed": seed}, save=False)
            assert "asset" not in result and result["recipe"]["species"] == name
            assert result["recipe"]["seed"] == seed
            if family in (
                "compound_wave3", "birch_wave1", "oval_wave3", "oval_wave4", "oval_buttress",
                "oval_plate_block", "pine_mix", "ready35", "arrangement", "bark_only"
            ) or name in NEW_TREE_ORDER or name in AG44_ORDER or name in AG48_ORDER:
                recipe_path = folder / f"{slug}_seed{seed}.recipe.json"
                preset = json.loads(recipe_path.read_text(encoding="utf-8"))
                for field in ("shape", "barkType", "flare", "leafSize", "leafPairs", "terminalLeaf",
                              "height", "droop", "peelAmount", "peelLift"):
                    assert result["recipe"][field] == preset[field], (name, seed, field)
            stats = result["stats"]
            parts = list(ref["geometry"].values())
            differences = {}
            if seed == 1 and (name == "Blackwood" or family == "bark_only" or name in AG48_ORDER):
                sample_path = folder / f"{slug}_bark_sample.json"
                sample = json.loads(sample_path.read_text(encoding="utf-8"))
                actual = stats["bark_samples"]
                for channel in ("albedo", "normal", "orm"):
                    reference = sample[f"bark{channel.title()}Stats"]
                    assert actual["size"] == reference["width"] == reference["height"]
                    for point, rgba in reference["samples"].items():
                        value = actual[channel][point]
                        if value != rgba:
                            differences[f"{channel}.{point}"] = (value, rgba)
            if stats["leaves"] != ref["leaves"]:
                differences["leaves"] = (stats["leaves"], ref["leaves"])
            for field in ("triangles", "vertices"):
                expected = sum(p[field] for p in parts)
                if stats[field] != expected:
                    differences[field] = (stats[field], expected)
            for side, select in (("min", min), ("max", max)):
                measured = stats["bounds_" + side]
                for axis in range(3):
                    expected = select(p[side][axis] for p in parts)
                    if not abs(measured[axis] - expected) <= 1e-4:
                        differences[f"{side}[{axis}]"] = (measured[axis], expected)
            if differences:
                print(name, seed, "Studio / reference", differences)
                mismatches.append((name, seed))
    return mismatches


def _assert_standalone_schema(client, catalog):
    """Check native recipes, both detail levels and explicit capability rejection."""
    forms = catalog.get("growth_forms")
    assert isinstance(forms, dict), catalog
    assert set(catalog["species"]) == set(forms), catalog
    for form in STANDALONE_FORMS:
        names = [name for name, value in forms.items() if value == form]
        assert len(names) >= {"shrub": 4, "grass": 3, "flower": 4, "fern": 3, "landscape": 5}[form]
        for species in names:
            schema = client.call("vegetation.parameters", species=species)
            assert schema["species"] == species
            assert schema["growth_form"] == form
            assert "branch_edits" not in schema
            assert "branch_splines" not in schema
            fields = schema.get("parameters")
            assert isinstance(fields, list) and fields, schema
            for field in fields:
                assert isinstance(field, dict), field
                assert isinstance(field.get("name"), str) and field["name"], field
                assert field.get("type") in {
                    "number", "optional_number", "choice", "colour", "path"
                }, field
                assert isinstance(field.get("group"), str), field
                assert "default" in field and "inspector" in field, field
                assert field["inspector"] in {"shape", "material"}, field
            quality = next((field for field in fields if field["name"] == "meshQuality"), None)
            assert quality is not None, (species, schema)
            assert quality["choices"] == ["reference", "scatter"], quality
            assert quality.get("available", quality["choices"]) == quality["choices"]
            assert schema["generator"] == catalog["generators"][species]
            colour = next(f["name"] for f in fields if f["type"] == "colour")
            params = {"seed": 42, colour: "#25a451"}
            full = client.call("vegetation.build", species=species, parameters=params,
                               save=False, preview={})
            assert full["jpeg_hex"].startswith("ffd8") and full["jpeg_hex"].endswith("ffd9")
            assert full["recipe"][colour] == params[colour]
            assert full["stats"]["limbs"] == 0
            restored = client.call("vegetation.build", species=species,
                                   parameters=full["recipe"], save=False)
            assert restored["recipe"] == full["recipe"]
            for key in ("triangles", "vertices", "bounds_min", "bounds_max"):
                assert restored["stats"][key] == full["stats"][key]
            low = client.call("vegetation.build", species=species, save=False,
                              parameters=dict(params, meshQuality="scatter"),
                              preview={"impostor": True, "yaw": 90})
            assert 0 < low["stats"]["triangles"] < full["stats"]["triangles"]
            assert 0 < low["stats"]["mesh_bytes"] < full["stats"]["mesh_bytes"]
            assert low["impostor"]["index"] == 2
            assert low["impostor"]["png_hex"].startswith("89504e470d0a1a0a")
            print(species, "reference/scatter", [
                (r["stats"]["triangles"], r["stats"]["mesh_bytes"], r["stats"]["build_ms"])
                for r in (full, low)
            ])
            for key, value in (("branchSplines", []), ("meshQuality", "game"),
                               (colour, "invalid"), ("seed", True)):
                try:
                    client.call("vegetation.build", species=species,
                                parameters={key: value}, save=False)
                except RtIpcError as error:
                    assert key in str(error), error
                else:
                    raise AssertionError((species, key, value))


def check_search(client, catalog):
    def query(**params):
        result = client.call("vegetation.species", **params)
        for field in ("details", "growth_forms", "generators"):
            assert set(result[field]) == set(result["species"])
        return result["species"]

    details = catalog["details"]
    assert details["Silver Birch"]["botanical_name"] == "Betula pendula"
    assert query(search="PENDULA white bark Europe", category="tree") == ["Silver Birch"]
    assert query(search="Ficus rainforest", sort="name") == [
        "Fiddle-leaf Fig", "Giant Yellow Fig", "Wild Fig"
    ]
    assert query(search="Ficus", category="grass") == []
    grass = query(category="grass", sort="name")
    assert len(grass) == 23
    assert [x for x in grass if not x.endswith(" (Approx)")] == [
        "Flat Lawn", "Short Meadow", "Sparse Tall"]
    for order in ("height_asc", "height_desc"):
        names = query(sort=order)
        heights = [details[n]["height_m"] for n in names]
        assert heights[CATALOG_TREE_COUNT:] == [None] * NATIVE_PLANT_COUNT
        known = heights[:CATALOG_TREE_COUNT]
        assert known == sorted(known, reverse=order == "height_desc")
    for field, value in (("search", 42), ("category", "unknown"), ("sort", "bad")):
        try:
            query(**{field: value})
        except RtIpcError as error:
            assert field in str(error)
        else:
            raise AssertionError(field)
    assert query() == catalog["species"]




def check_peeling(client):
    """Isolate detached strips from the underlying trunk, branches and leaf geometry."""
    failures = []
    for species, bark, rows, cols, scale in (
        ("Silver Birch", "paper", 10, 5, 54),
        ("Broad-leaved Paperbark", "scroll", 10, 5, 54),
        ("American Hophornbeam", "shaggy", 7, 3, 34),
        ("Cherimoya", "fibrous", 7, 1, 112),
    ):
        def build(amount):
            return client.call("vegetation.build", species=species, save=False,
                               parameters={"seed": 7, "peelAmount": amount, "peelLift": 0.65})

        off, on = build(0), build(0.5)
        recipe = on["recipe"]
        assert recipe["barkType"] == bark, (species, recipe["barkType"])
        count = int(0.5 * scale * (1 if recipe["detail"] == "closeup" else 0.57) + 0.5)
        actual = tuple(on["stats"][k] - off["stats"][k] for k in ("vertices", "triangles", "leaves"))
        expected = (count * (rows + 1) * (cols + 1), count * rows * cols * 2, 0)
        print(species, actual, "expected", expected)
        if actual != expected:
            failures.append(species)
    assert not failures, ("Bark strip differences", failures)


def main():
    focused = "--blackwood-bark30" in sys.argv[1:]
    if sys.argv[1:] not in ([], ["--blackwood-bark30"], ["--ag44"], ["--ag48"], ["--peeling"]):
        raise SystemExit("Usage: test_vegetation_catalog.py [--blackwood-bark30 | --ag44 | --ag48 | --peeling]")
    client = RtIpc()
    try:
        # Catalog discovery must expose the canonical English display names and
        # return the same parameter shape used by vegetation.build.
        catalog = client.call("vegetation.species")
        if "--peeling" in sys.argv:
            check_peeling(client)
            return
        if "--ag44" in sys.argv or "--ag48" in sys.argv:
            number = 44 if "--ag44" in sys.argv else 48
            order = AG44_ORDER if number == 44 else AG48_ORDER
            start = 135 + len(AG30_ORDER) + (0 if number == 44 else len(AG44_ORDER))
            assert tuple(catalog["species"][start:start + len(order)]) == order
            errors = _assert_tree_parity(client, catalog, batch_id=number)
            assert not errors, (f"AG{number} differences", errors)
            print(f"AG{number} IPC PASSED {3 * len(order)} builds")
            return
        if focused:
            assert len(catalog["species"]) == CATALOG_TREE_COUNT + NATIVE_PLANT_COUNT
            assert tuple(catalog["species"][135:135 + len(AG30_ORDER)]) == AG30_ORDER
            errors = _assert_tree_parity(client, catalog, focused=True)
            assert not errors, ("Blackwood / bark30 differences", errors)
            print(f"BARK30 IPC PASSED {3 * (1 + len(AG30_ORDER))} builds")
            return
        check_search(client, catalog)
        names = catalog["species"]
        assert names[0] == SPECIES[0] and len(names) == len(set(names)), catalog
        assert len(names) == CATALOG_TREE_COUNT + NATIVE_PLANT_COUNT, catalog
        trees = names[:CATALOG_TREE_COUNT]
        tail = (OVAL_WAVE3_ORDER + OVAL_WAVE4_ORDER + BUTTRESS_ORDER + PLATE_ORDER +
                PINE_MIX_ORDER + AG29_ORDER + AG31_ORDER + AG30_ORDER + AG44_ORDER + AG48_ORDER)
        old_tree_count = CATALOG_TREE_COUNT - len(BIRCH_ORDER) - len(tail)
        assert tuple(trees[:old_tree_count][-len(NEW_TREE_ORDER):]) == NEW_TREE_ORDER, catalog
        assert tuple(trees[old_tree_count:old_tree_count + len(BIRCH_ORDER)]) == BIRCH_ORDER, catalog
        assert tuple(trees[old_tree_count + len(BIRCH_ORDER):]) == tail, catalog
        assert set(SPECIES).issubset(names), catalog
        for name in names:
            card = client.call("vegetation.build", species=name, save=False,
                               preview={"yaw": 30.0})
            assert card["recipe"]["species"] == name
            assert card["jpeg_hex"].startswith("ffd8") and card["jpeg_hex"].endswith("ffd9")
            assert "asset" not in card
        _assert_standalone_schema(client, catalog)
        mismatches = _assert_tree_parity(client, catalog)
        previews = []
        for variation in (0.0, 1.0):
            result = client.call("vegetation.build", species="English Oak",
                                 parameters={"seed": 1, "variation": variation},
                                 save=False, preview={})
            _assert_preview(result, "English Oak", 1)
            assert result["recipe"]["variation"] == variation
            previews.append(result["jpeg_hex"])
        assert previews[0] != previews[1], "Leaf variation should change the preview"
        for species in SPECIES:
            params = client.call("vegetation.parameters", species=species)
            assert isinstance(params, dict)
            assert params["species"] == species
            defaults = {f["name"]: f["default"] for f in params["parameters"]}
            assert defaults["height"] == dict(zip(SPECIES, (10, 15, 11)))[species]

        results = {}
        for species in SPECIES:
            result = client.call(
                "vegetation.build",
                species=species,
                parameters={"seed": 1},
                save=False,
                preview={},
            )
            _assert_preview(result, species, 1)
            results[species] = result

        # A/B accepts a different catalog species and keeps both recipes and
        # stats independent; this catches accidental hard-coded Oak previews.
        pair = client.call(
            "vegetation.build",
            species="English Oak",
            parameters={"seed": 1},
            save=False,
            preview={
                "reference": {
                    "species": "Scots Pine",
                    "parameters": {"seed": 1},
                }
            },
        )
        _assert_preview(pair, "English Oak", 1)
        _assert_preview(pair["reference"], "Scots Pine", 1)
        assert pair["jpeg_hex"] == results["English Oak"]["jpeg_hex"]
        assert pair["reference"]["jpeg_hex"] == results["Scots Pine"]["jpeg_hex"]
        assert pair["stats"]["triangles"] != pair["reference"]["stats"]["triangles"]
        assert pair["stats"]["leaves"] != pair["reference"]["stats"]["leaves"]

        _expect_invalid(
            client,
            species="Not A Catalog Tree",
            parameters={"seed": 1},
            save=False,
        )
    finally:
        client.close()
    assert not mismatches, ("Tree geometry mismatches", mismatches)
    print("VEGETATION CATALOG IPC PASSED")


if __name__ == "__main__":
    main()
