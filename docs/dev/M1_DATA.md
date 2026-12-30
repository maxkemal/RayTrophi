# M-1 · Versioned cinematic anatomy data (RTANAT01)

> **SİN-1B canonical update (2026-12-30):** The original M-1 counts/hash below are historical. The runtime still reads one RTANAT01 horse file. Its skin now has 116,529 vertices / 190,144 faces, 21,455 UV seam duplicates, original 570,432 face corners in order. Source and Release are 84,445,529 bytes, SHA256 `5caf201267a2e086fc38c5475af011af47d84c065afbfe0e82b1ce269bd4bbd3`. Joint header, fascia, muscle, bone and eye blocks are byte-identical to M-1. All nine nonappearance skin attributes are bit-identical via the native source-vertex map.
> Rebuilding requires both offline authoring inputs in addition to the original anatomy data: `docs/dev/.captures/sin1/horse_skin_uv_split.npz` and `docs/dev/.captures/sin1/textures/horse_bay_vertex_fur.npz`. No old runtime or planar fallback is used. Missing or stale input fails the bake without replacing the previous asset. Independent offline verification, native reader and bit-equal rebake: `docs/dev/.captures/sin1b/sin1b_asset_verification.json`.

**Data item PASS** (not whole M-1 runtime acceptance). One replaceable local asset for horse: `RayTrophiStudio/assets/characters/cinematic/horse.rtanat`, exact current ÖNB-1B/KAS-2 candidate, no cosmetic acceptance claim. Other species do not have a cinematic bake yet: the exporter and reader fail explicitly rather than silently substitute horse anatomy. Source geometry stays in Python/anatomy assets; no muscle solver added to Studio.

## Rebuild

From repository root:

```powershell
python -B scripts/character/bake_cinematic_anatomy.py --species horse
```

Optional `--skin PATH` (default `docs/dev/.captures/onb1b_review/kas2_viewer.npz`) and `--out PATH`; default asset folder above. The exporter validates shape/weights/finite arrays and writes a same-directory temporary file, then atomically replaces the asset only after success. Do not rebake from old ONB1 or prior eye source unless intentionally choosing that older candidate. KAS-2 E0/E1 skin and fascia support from current NPZ; exact frozen KAT-2 `layer_geometry.npz` outer muscle surface + `base_fixed.npz` barycentric rig weights; original osteology `horse_body.json` + `horse.json` including axial bones; current horse body eye sphere. Same source and coordinate convention as `horse_live_viewer.py`. Bone mesh retains all 799,044 live-viewer source triangles, no decimation. Existing `anatomy_mesh.build` emits bilateral:false central specs in two reflected instances: forensic check found mirrored vertex mismatch 0.053–5.65mm in 9 of 10 central bones; the remaining thoracic-withers point set coincides but reflected faces have different diagonals (0/6,592 identical canonical triangles). No exact duplicate triangle surface safely removed; this inherited source limitation is documented, not corrected by the transport. Muscle retains the same actual outer KAT-2 triangles rendered in the live page: unused inner vertices/faces are not exported, not remeshed. The full closed muscle source remains on disk. Skin/fascia topology and exact source endpoints are not changed by the bake. `p0/p1` stored as float32 (NPZ source is already float32), float32 normalized top4 rig lanes (no u8 quantization); max sum rounding 1.19e-7. Bones/eyes rigid one-joint weights. Effort region shares and `soft_swing.flesh`/`abdominal_basis` match live reference, with only flesh amount numerical negative epsilon (~2.7e-17) clamped to its physical [0,1] interval. `uv` is deterministic normalized z/y planar fallback for engine mesh ABI because dense source has no authored texture unwrap; this is **not** a new skin texture bake. RGB is the viewer base material tint, not a material override or texture.

## Version 1 wire format

Little-endian, no padding, all scalar count/indices uint32, parents int32, floats IEEE754 float32. Strings are u32 byte count followed by that many ASCII/UTF-8-compatible role/part/species bytes (1–128). File:

1. Eight ASCII bytes `RTANAT01`; u32 version `1`; species string; u32 joint count; u32 part count.
2. Joint table in exact `RigMotion::Rig` order: name string, i32 parent index (`-1` root), 3f32 XYZ absolute rest joint locations, reference-size metres; rest transforms have identity rotations (same as reference solver). Reader requires expected species, names/order/parents, rest location within 1 μm against authoritative species rig; scene binding separately maps skeleton roles and must not confuse file index with global/scene bone ID.
3. For each part in `skin`, `fascia`, `muscle`, `bone`, `eye` order: name string; u32 vertex count; u32 triangle index count (multiple of three); u32 dynamic flag (`1` skin/fascia/muscle, `0` bone/eye); triangle list in index triples; then per-vertex attribute arrays. Each field is **component-major flat SoA**: `attribute[lane*vertexCount + vertex]`, e.g. position `[all x][all y][all z]`; indices zero-based. Entire part contiguous.

| Attribute order | Lanes | Type |
|---|---:|---|
| `joints` | 4 | u32 |
| `weights` | 4 | f32 |
| `p0` | 3 | f32 metres |
| `p1` (dynamic only) | 3 | f32 metres |
| `n0` | 3 | f32 unit normal |
| `n1` (dynamic only) | 3 | f32 unit normal |
| `uv` | 2 | f32 normalized |
| `effort` (dynamic only) | 4 | f32 LF,RF,LH,RH |
| `flesh` (dynamic only) | 4 | f32 gradient xyz, tissue amount |
| `abdominal` (dynamic only) | 12 | f32 4 vector bases: Y, Z, breath, chest, XYZ each |
| `color` | 3 | f32 linear RGB |

Static bone and eye omit duplicate `p1`, `n1` and zero effort/flesh/abdominal fields, not mesh data. Reader public `Part` arrays for these omitted fields are empty: use `p0/n0`, no dynamic coefficient application. This makes dynamic data 45 × 4 = 180 bytes/vertex, static only 19 × 4 = 76 bytes/vertex, both plus 12 bytes/triangle. Static optimization applies before first release; version remains 1. No extra files, no compression, no geometry precision loss. Private reader `RayTrophiStudio/source/src/Animation/CinematicAnatomyData.h`, `CinematicAnatomy::read(path, expectedSpecies, expectedRig, Asset&, error)` with `lane` helper and `part()` lookup. Bounded 512 MiB input, count limits, expected rig, index/weight/finite validation, part identities, duplicate and trailing bytes rejection; failed reads do not replace output asset. Missing/mismatched files explicit error; there is no implicit game-mesh fallback while cinematic requested. Scene runtime and packaging handled by other M-1 items.

## Actual byte costs and tests

| Part | Vertices | Triangles | Bytes | Dynamic |
|---|---:|---:|---:|---|
| Skin | 95,074 | 190,144 | 19,395,068 | yes |
| Fascia | 95,074 | 190,144 | 19,395,070 | yes |
| Muscle | 8,995 | 15,446 | 1,804,474 | yes |
| Bone | 399,400 | 799,044 | 39,942,948 | no |
| Eye | 444 | 880 | 44,323 | no |

Total **80,583,629 bytes (76.85 MiB)**, SHA256 `446fe79ea80d4b6ac17799ba4eeb8cbcac9fe8ed63ab0fb4a7950ced4b64bdd4`. Before static optimization 122,167,405 bytes; saved 41,583,776 bytes (34.0%) without changing geometry. CPU decoded data arrays same ~76.85 MiB, plus tiny vector/string allocations; scene mesh copies, GPU buffers, BVHs etc. additional (must be measured by live engine checks, especially 799k bone triangles). No GitHub large-file workaround, binary below 100 MB. GPU projection/RT parity not claimed by this data item.

- Bake 5.75 s PASS; independent second bake into a temporary file 4.93 s, exact same SHA256 then removed temporary file. 55 joint identities, all 5 real mesh parts.
- Standalone MSVC C++ `scripts/test/test_cinematic_anatomy_reader.cpp` `/std:c++20 /EHsc /O2` (only test executable, no Studio rebuild), PASS 0.097 s: current real file / counts / empty static channels; 6 rejection cases (bad/missing species, rig identity/rest, missing path, bad version, truncation) and prior valid asset retained after failure. Expected rig TSV generated from authoritative `rigs/horse.json` via reference `Rig` (not read from same binary), `docs/dev/.captures/m1_review/expected_horse_rig.tsv`; invoke test executable with asset path, expected TSV, explicit temporary malformed fixture path.
- Runtime transport precision/pose, IPC, views, GPU time/memory tests owned by separate M-1 items. No scene/API/UI/project files changed by this data item. Existing ONB1B residual skin fit still candidate; a successful bake is not an anatomical acceptance pass.
