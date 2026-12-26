# TreeGen Studio Contribution Package — Close-up Leaf Realism (A36)

> **Status:** DRAFT ONLY — do **not** open a PR, issue, comment, or push without explicit user approval.
> **Asset hygiene:** No Megascans / `tree_pack` / `3dplant` textures, 3D models, or cropped images are included in this package. All parameters are clean mathematical constants derived from aggregate summary statistics.

## 1. Upstream Baseline Audit

- **Repository:** `SamG-Coder/ProcThreeTree` (MIT)
- **Checked HEAD:** `39400a2620d0b6c8db4d5d06a0174115b97958e3` (`Release v2.26.0`, fetched 2026-12-25)
- **Already present in upstream `v2.26.0`:**
  - `src/grow.js`: `bladeRows` is already parameterized (`2` in `balanced`, `3` in `closeup`, higher for `paddle` / `frond`), so `closeup` leaves already evaluate `sin(PI * y)` at `y = 0.5`.
  - `src/tree.js`: `applyLeafLighting()` already implements `leafTransmission` back-lighting and `undersideMix` / `underColour` backface color mixing on `!gl_FrontFacing`.
- **Still missing / improvable in upstream `v2.26.0`:**
  1. **Orientation-independent midrib V-fold & margin edge wave (`src/grow.js`):** Broadleaf midrib folding (`pt.y += size * Math.abs(x) * w * (0.21 + 0.1 * y)`) is applied in world `+Y` rather than along the leaf's local normal `n`, causing vertical leaves to flatten and horizontal leaves to over-fold uniformly; margins have no subtle out-of-plane wave (`0.000` RMS/width).
  2. **Per-leaf and per-atlas-tile hue variation (`src/maps.js`, `src/grow.js`):** Leaf vertex color interpolates along a 1D line from `leaf` to `tips`, and the 4 atlas quadrants share nearly identical hue, making close-up clusters look uniform.

## 2. Small, Independent JavaScript Patches

Both patches target `39400a2620d0b6c8db4d5d06a0174115b97958e3`, consume **zero extra RNG draws** (same seed produces the exact same tree topology and leaf count), add **zero extra triangles**, and add **zero texture memory**:

1. **`leaf_realism_01_geometry.patch`** (`src/grow.js`, `test/leaf-realism-geometry.test.js`)
   - Moves broadleaf midrib V-fold onto local leaf normal `n` with deterministic per-leaf variation derived from existing `roll` and `leaves` index (`~18°` mean, `~7.5°` std instead of rigid world-Y `~31°`).
   - Adds subtle margin edge wave along `n` (`0.046 * x * sin(PI * (y * 1.5) + roll * 2 * PI)` when `bladeRows > 2` in `closeup`; `0.030 * x * (y - 0.5) * waveSign` when `bladeRows === 2` in `balanced`).
   - Preserves `twig`, `blossom`, and `paddle` paths unchanged.
2. **`leaf_realism_02_color_variation.patch`** (`src/grow.js`, `src/maps.js`)
   - Adds balanced per-tile hue/warmth modulation (`variant` 0..3, mean ~1.0, scaled by `p.variation`) to non-flower leaf tiles in `paintLeaves()`.
   - Adds subtle per-leaf vertex-color hue micro-jitter (`(roll - 0.5) * 0.11 * p.variation`) on broadleaf blades, matching natural ~9° leaf-to-leaf hue spread.

## 3. Separate Three.js Shader Evaluation (Not Bundled)

RayTrophi's Vulkan shader patch (`LEAF_SHADER.patch`) is **not** ported here. For Three.js (`src/tree.js`), two small independent follow-ups are worth evaluating separately after the geometry/color patches:
1. **Matte abaxial underside:** `src/tree.js` already tints `!gl_FrontFacing` via `undersideMix` / `underColour`, but leaves `roughnessFactor` identical on both sides. Adding `if (!gl_FrontFacing && undersideMix > 0.) roughnessFactor = min(1.0, roughnessFactor + 0.16);` in `#include <roughnessmap_fragment>` gives realistic matte undersides with zero texture fetches.
2. **Vein-modulated transmission:** `src/maps.js:110` currently writes `orm[i * 4 + 3] = 255 * sat(height[i])`. Before repurposing `orm.a` for vein/petiole transmittance in Three.js, verify no shader or export path reads leaf `orm.a` as displacement/height.

## 4. Verification & Same-Seed Before/After

- **Patch hygiene (`git apply --check` against `39400a26`):**
  - `leaf_realism_01_geometry.patch`: **PASS** (`rc = 0`)
  - `leaf_realism_02_color_variation.patch`: **PASS** (`rc = 0`)
  - Stacked (`01` + `02`): **PASS** (`rc = 0`)
- **Same-seed before/after (analytical / Python port of `bladeGrid`, English Oak `seed=7`):**
  - Triangle count (`balanced` & `closeup`): **0% change** (exact same vertex/index count).
  - Midrib fold: `31.28° (std 0.00)` → `18.48° (std 7.45)` (orientation-independent).
  - Edge wave (`closeup`, `bladeRows=3`): `0.0000` → `0.0248` RMS/width.
- **Upstream Node test suite (pending Node.js runtime):**
  - `node` is not installed in this Windows environment; run the following before opening any PR:
    ```bash
    node --test test/leaf-realism-geometry.test.js test/foliage.test.js test/lod.test.js test/core.test.js
    ```

## 5. Draft PR Text (Hold for User Approval)

### PR 1 Draft — Local-normal broadleaf V-fold and subtle margin edge wave
> **Title:** Broadleaf blade: local-normal midrib V-fold and subtle margin wave
>
> **Summary:**
> - Moves the broadleaf midrib V-fold from world `+Y` onto the local leaf normal `n` with deterministic per-leaf fold variation (reusing the existing `roll` draw, zero extra RNG calls). Vertical and steeply angled leaves now retain a natural V-fold instead of flattening out.
> - Adds a subtle sinusoidal margin wave along `n` for multi-row (`closeup`) blades and a gentle asymmetric corner lift for 2-row (`balanced`) blades.
> - Zero extra triangles, zero extra memory, and `twig` / `blossom` / `paddle` paths are untouched.
> - Adds `test/leaf-realism-geometry.test.js` covering determinism and triangle-count stability in `balanced` and `closeup` detail.

### PR 2 Draft — Per-leaf and per-tile broadleaf hue micro-variation
> **Title:** Broadleaf foliage: subtle per-tile and per-leaf hue variation
>
> **Summary:**
> - Adds a zero-mean warmth/coolness tint across the 4 broadleaf atlas quadrants in `src/maps.js` (scaled by `p.variation`, skipped for flowers and dry fern pinnae).
> - Adds a subtle perpendicular hue micro-jitter to broadleaf vertex colors in `src/grow.js` using the existing `roll` draw (zero extra RNG calls, zero new textures, zero VRAM increase).
