# Living World · Studio

Open the paw icon beside World & Sky, or select **Open Living World** at the
top of World. The section selector stays above the scrolling content.
Home shows four live groups and their active counts. Wildlife counts include
light and full simulation. Dormant records appear under Performance.

- **Insects, Wildlife, Birds, Fish** control simulation settings. Wildlife
  lists up to eight animals within 120 m. Insects reports habitat limitations.
- **Habitats** uses the selected scatter layer. Pick a point to compare
  plants, insects and animals. Apply changes the next fill target.
- **Population, Sounds & tracks, Calendar & seasons, Night sky** manage
  regional forage, animal playback and footprints, regrowth, time and light.
- **Models & fur** filters by group or species ID. Expand a model for LOD,
  memory, cache and errors. Open its group or enable an insect directly.
  Fur is a count of nearby animals. **Performance** shows the most recent
  simulation, raster and RT samples.
- **World memory** and **Inventory** keep their existing services.

## Presets

Select a thumbnail or its title, inspect the fields, then Apply or Cancel.
Flower meadow and Firefly dusk enable named insects while preserving other
species. Woodland wildlife enables sound, automatic tracks and adaptive
budget. Open sky configures birds. Stream schools requires suitable water.
The illustrations are symbolic. Presets leave lighting, clock and terrain alone.

Restore previous settings reverts the last preset's fields in this scene.
Conflicting edits prevent restore. Changing density may reset simulation
history. Restoring settings cannot recover the previous individual animals.

## Python and IPC

The existing read operation `fauna.species` returns an additional `presets`
array. Each row contains `id`, `name`, `group` and `patch`. Apply one patch
through the group's existing setter. Validation, permissions and error
responses are identical to manual edits. No implicit save occurs.

```python
row = next(p for p in rt.fauna.species()["presets"] if p["id"] == "meadow")
rt.fauna.set(**row["patch"])
```

| Group | IPC | Python |
|---|---|---|
| insects | fauna.set | rt.fauna.set |
| animals | fauna.animals.set | rt.fauna.animals.set |
| birds | fauna.birds.set | rt.fauna.birds.set |
| fish | fauna.fish.set | rt.fauna.fish.set |

## Acceptance checks

1. Run `python -B scripts/test/rt_living_panel.py` for offline routing checks.
2. Build Studio x64 Release incrementally. Player needs the shared API change
   only for the extended catalog. No shader changes.
3. Use a disposable blank scene. Check the rail and World shortcut, 240 and
   640 px widths, 100% and 150% UI scale, light and dark themes. Check Tab,
   arrows, Enter, Space, pointer and precise numeric entry. Verify the header
   remains visible and the old World footer is gone.
4. Preview and cancel each recipe. Apply each, restore, then change an affected
   field and verify restore refuses the conflict. Switch scenes and check
   that no previous preview or restore survives.
5. Filter models by bee, enable it, open Insects and check the species flag.
   Check empty water, missing scatter, a selected layer, performance samples
   and invalid range messages. Verify the calendar regrowth setting persists.
6. With a disposable Studio scene open, run the external client
   `python -B scripts/test/rt_living_panel.py --live` to exercise the five
   patches and restore settings. This can reset simulated populations.
   Run the P4 and U2 harnesses in mock and real UI modes when building.
