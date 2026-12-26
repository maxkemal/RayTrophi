# C21 offline LOD measurements

> **Durum:** REFERANS — kaynak projenin LOD sayıları; bizim yamanın çıktısı ölçülmedi

Status: baseline/reference audit only. No C++ or Windows application build was
run, and no Studio/Player or IPC session was opened.

## Inputs and reproducibility

The measurement helper is [C21_measure.py](C21_measure.py). From the repository
root, run:

```text
python -B docs/dev/C21_measure.py
python -B docs/dev/C21_measure.py --json
```

It reads the committed fixtures under
`tests/vegetation_fixtures/lod_measurements/` and the Sitka LOD0 summaries under
`tests/vegetation_fixtures/remaining_candidates/sitka_spruce/`. The Scots Pine
and English Oak LOD fixtures identify ProcThreeTree upstream generator
`3f0e5cf63ac037567bad71b8d886efa21f92c377`. The script also reads the current
runtime defaults from `ScatterLod.h`: `kAutoLod1Keep=0.50` and
`kAutoLod2Keep=0.20`.

## Baseline: current runtime path

The current source implementation is component thinning for disconnected
foliage, with area anchors, stable hash ordering, and horizontal widening. It
does not expose branch/leaf parent IDs in the committed fixtures. Consequently
these requested baseline fields cannot be measured honestly from the available
data:

| Field | Result |
|---|---|
| Deleted branch count at LOD1/LOD2 | **n/a** — no component or branch IDs |
| Leaves whose supporting branch was deleted | **n/a** — no leaf-to-branch links |
| Four azimuth silhouette difference | **n/a** — fixtures contain XY and ZY only |
| Current C++ output triangle count | **n/a** — running the C++ builder would require the prohibited Windows build path |

This is an evidence gap, not a pass. A future C21 fixture must carry at least
`componentId`, `componentKind` (`trunk`, `branch`, `leaf`), and
`parentComponentId` for every source component, plus four fixed azimuth raster
views.

## Available offline reference metrics

These are existing upstream producer measurements (`full` profile), not output
from the current `ScatterLodBuilder`. `XY/ZY` are the two projections stored in
the fixtures; the lower of the two is shown as the conservative proxy.

| Species | Seeds | LOD0 tris | LOD1 tris (ratio) | LOD2 tris (ratio) | Minimum LOD1 XY/ZY IoU | Minimum LOD2 XY/ZY IoU |
|---|---|---:|---:|---:|---:|---:|
| Scots Pine | 1 / 7 / 42 | 144,976 / 144,256 / 144,188 | 35,944 / 35,776 / 35,760 (0.2479–0.2480) | 17,550 / 17,488 / 17,484 (0.1211–0.1213) | **0.9415** | **0.8845** |
| English Oak | 1 / 7 / 42 | 215,772 / 215,508 / 216,444 | 52,578 / 52,516 / 52,728 (0.2436–0.2437) | 24,570 / 24,546 / 24,618 (0.1137–0.1139) | **0.9683** | **0.9372** |
| Sitka Spruce | 1 / 7 / 42 | 154,256 / 154,456 / 154,468 | n/a (LOD0-only summary) | n/a (LOD0-only summary) | n/a | n/a |

For the proposed acceptance thresholds, the available two-projection reference
passes the `LOD1 >= 0.94` and `LOD2 >= 0.88` checks for Scots Pine. English Oak
also passes comfortably on this conservative proxy. This does **not** establish
the required four-view acceptance result, nor does it validate the current
component-thinning implementation.

## 5,000-tree arithmetic

The following is a deterministic triangle-count multiplication of the upstream
reference values, useful as a budget sanity check only. It assumes all 5,000
instances are visible and at the same level; culling, frustum coverage, and
GPU submission overhead are intentionally excluded.

| Species / seed | LOD0 total | LOD1 total | LOD2 total |
|---|---:|---:|---:|
| Scots Pine / 1 | 724,880,000 | 179,720,000 | 87,750,000 |
| Scots Pine / 7 | 721,280,000 | 178,880,000 | 87,440,000 |
| Scots Pine / 42 | 720,940,000 | 178,800,000 | 87,420,000 |
| English Oak / 1 | 1,078,860,000 | 262,890,000 | 122,850,000 |
| English Oak / 7 | 1,077,540,000 | 262,580,000 | 122,730,000 |
| English Oak / 42 | 1,082,220,000 | 263,640,000 | 123,090,000 |
| Sitka Spruce / 1 | 771,280,000 | n/a | n/a |
| Sitka Spruce / 7 | 772,280,000 | n/a | n/a |
| Sitka Spruce / 42 | 772,340,000 | n/a | n/a |

## Handoff to C21 implementation

1. Keep the upstream producer measurements as target evidence: approximately
   `0.24–0.25` of LOD0 triangles for LOD1 and `0.11–0.12` for LOD2, with branch
   and leaf ownership preserved.
2. Add a standalone fixture containing component/parent metadata and four-view
   occupancy masks before claiming the branch-loss and silhouette gates.
3. Add Sitka's generated LOD fixture (or a local mesh fixture with equivalent
   metadata); its current summary proves only LOD0 geometry (`154,256–154,468`
   triangles and `14,672` leaves at seed 1), not an LOD result.
4. Once the patch exists, run this helper against the new fixture and report
   actual `branch_deleted`, `floating_leaves`, four-view IoU, and per-level
   triangle counts separately from these upstream reference numbers.

## Post-patch offline measurement (2026-12-24, Antigravity)

Decoded `meshes[0].extras.rt_tree_lod` directly from all 13 generated GLBs in
`x64/Release/assets/vegetation/trees/Generated/Valley_*.glb` using the exact
`VegetationBuild.cpp` plan format (`[1, woodVerts, limbCount, limbs..., leafRuns...]`).
Orphan-leaf count checks that every leaf run references a valid kept owner limb
with parent-chain closure across LOD0, LOD1 (`keep=0.50`), and LOD2 (`keep=0.20`):

| Tree GLB | LOD0 tris | Limbs | Leaves | Est. LOD1 tris (ratio) | Est. LOD2 tris (ratio) | Orphan leaves |
|---|---:|---:|---:|---:|---:|---:|
| `Valley_English_Oak_1.glb` | 215,772 | 1,711 | 38,131 | 59,610 (0.28x) | 21,730 (0.10x) | **0** |
| `Valley_English_Oak_2.glb` | 215,420 | 1,711 | 38,043 | 59,264 (0.28x) | 21,324 (0.10x) | **0** |
| `Valley_European_Aspen_1.glb` | 122,804 | 1,060 | 18,285 | 35,856 (0.29x) | 13,130 (0.11x) | **0** |
| `Valley_Goat_Willow_1.glb` | 89,560 | 860 | 11,742 | 27,676 (0.31x) | 10,710 (0.12x) | **0** |
| `Valley_Norway_Spruce_1.glb` | 154,232 | 1,814 | 16,222 | 48,888 (0.32x) | 18,828 (0.12x) | **0** |
| `Valley_Norway_Spruce_2.glb` | 154,364 | 1,814 | 16,215 | 48,888 (0.32x) | 18,814 (0.12x) | **0** |
| `Valley_Norway_Spruce_3.glb` | 154,284 | 1,814 | 16,235 | 48,962 (0.32x) | 18,834 (0.12x) | **0** |
| `Valley_Scots_Pine_1.glb` | 144,976 | 1,435 | 20,620 | 42,982 (0.30x) | 15,712 (0.11x) | **0** |
| `Valley_Scots_Pine_2.glb` | 143,664 | 1,435 | 20,292 | 42,624 (0.30x) | 15,576 (0.11x) | **0** |
| `Valley_Scots_Pine_3.glb` | 143,884 | 1,435 | 20,347 | 42,622 (0.30x) | 15,698 (0.11x) | **0** |
| `Valley_Silver_Birch_1.glb` | 153,944 | 1,310 | 15,175 | 48,516 (0.32x) | 15,558 (0.10x) | **0** |
| `Valley_Silver_Birch_2.glb` | 154,388 | 1,310 | 15,286 | 48,554 (0.31x) | 15,572 (0.10x) | **0** |
| `Valley_White_Poplar_1.glb` | 161,600 | 1,321 | 25,776 | 45,796 (0.28x) | 15,820 (0.10x) | **0** |

Result: **13/13 GLBs decoded cleanly, 0 orphan leaves across LOD0/LOD1/LOD2.**
(`C21_components.py` also confirms `forest_oak_a` component path: `old 0.5 -> 75 floating, old 0.2 -> 119 floating, old 0.05 -> 138 floating` vs **`tree -> 0 floating` at all levels**, IoU `0.978–0.995`).
