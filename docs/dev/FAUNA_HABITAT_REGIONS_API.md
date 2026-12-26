# Fauna habitat regions and biome presets

Studio Python and Studio/Player IPC use the same registry. The project saves it
in `fauna.habitats`. Use `fauna.habitat_regions.get` with no parameters and
`fauna.habitat_regions.set` with a single `regions` object. Both return
`regions`, `revision` and `last_error`. Set replaces the entire table. An empty
object clears all rules. Validation failures leave the table intact and return
a call error. Runtime lookup failures such as a missing mask appear in
`last_error` and deny the affected spawn.

```python
import rt

habitat = rt.fauna.habitat_regions
rules = habitat.get()["regions"]
rules["animal.wolf"] = {
    "kind": "polygon",
    "polygon": [[-80, -80], [80, -80], [0, 80]],
}
rules["bird.crow"] = {"kind": "scatter_group", "scatter_group": "Pines",
                      "scatter_radius_m": 20}
rules["fish.trout"] = {"kind": "terrain_mask", "terrain_mask": "lake"}
habitat.set(regions=rules)
```

Use catalog IDs. Coordinates are world XZ in metres. A polygon requires at
least three finite points. Scatter accepts a group name or ID and defaults to
12 metres. A rule with `kind` equal to `everywhere` allows all locations.
Rules apply on spawn and on the next simulation advance after a revision.
They do not constrain every movement step. Flocks keep their home if no new
candidate qualifies. Scatter placement refresh can take up to a second.

## Biomes

`fauna.species` returns `presets`. Pass the selected row's `patch` to
`fauna.set` for insects or `fauna.animals.set`, `fauna.birds.set`,
`fauna.fish.set` for the corresponding group. Living World Quick presets
uses the same operations. A preset explicitly switches off unlisted species.
Supplying a species map rebuilds the selected animal, bird or fish population.
Flags persist in the project catalog. A partial map changes only named flags.
Unknown IDs and nonboolean flags fail before replacing the population.

## Verification

Run `scripts\test\build_fauna_habitat_test.bat` from the repository root
with the x64 Visual Studio toolchain. Run `python scripts/test/rt_living_panel.py`
for asset and routing checks. Use `--live` only with a disposable project
open in Studio. The live test changes population state while checking settings.
For a scatter smoke test disable insects, assign crows to an existing tree group,
then remove the group. Check that the flock disappears after refresh and returns
after clearing the rule. Save and reopen to verify catalog flags and regions.
