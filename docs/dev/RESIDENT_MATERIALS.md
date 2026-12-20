# Vulkan material residency

Studio and Player share this path. A paint binding change queues its material ID,
including changes made while restoring a frozen surface. Publication merges these IDs
with host pixel updates. GPU-only pixel changes keep the existing texture binding.

The adapter compares the submitted core and extension records independently. A changed
record is patched on the compute queue with transfer barriers. The CPU mirror advances
after submission. Full scene synchronization compares records too, including new slots
when the existing buffers have room. Initial setup, capacity growth and failed patch
submission use the full upload path. Device shutdown clears the mirror.

Cold 2D bindings can append up to ten new images per compaction to compatible pages.
The viewport has 32 page bindings. Descriptor pressure can trigger a full repack.
PC can reserve up to seven spare layers per new dynamic page, targeting at most 4 MiB
of extra image data per page before allocation alignment. Android allocates exact
layer counts. The slot reference buffer starts at 2048 entries (8 KiB).
Texture creation and descriptor replacement can still wait for the GPU. The paint
pool budget is separate from texture storage and material buffers.

## Resident impact channels

Registration publishes sampled channel counts by actual canvas extent. The simulation
mask stays private to compute. Each desktop device plans an independent RGBA8 UNORM
pool during material packing. Compatible pages reserve a tail unavailable to ordinary
textures. Any remaining requests can use dedicated arrays within the 32 existing
descriptors. Allocation is best effort. The target per device before alignment is
the smaller of 96 MiB and 1/64 of dedicated VRAM, or 16 MiB if capacity is unknown.
This is extra texture storage outside the active simulation budget. Android keeps
on-demand allocation without speculative layers.

Only generated wet channel pixels enter the direct upload path. The upload writes
one array layer, regenerates its mip chain, and writes one slot reference. A frozen
surface retains the same layer for restoration. The pool is released with the page
storage and replanned on a structural repack. An incompatible extent, exhausted
reserve, device limit or failed optional allocation uses normal texture placement,
which can still repack. Staging upload, synchronization and first simulation
allocation remain measurable costs.

## Verification

Run `python -B scripts/test/check_resident_materials.py` for source checks.
After an x64 Release rebuild, start a fresh RoadValley.rtp Player session and run
`python -B scripts/test/check_resident_materials.py --live` externally.
This samples counter deltas and posts four synthetic contacts. Check the first and
repeated marks in the viewport, including after a scene reload. Expect slot syncs
and no table initialization or renderer-wide fallback during the probe.
For a cold run expect material.paint_pool.upload on each new target and zero
material.paint_pool.miss, material.pages.append and material.pages.repack deltas.
Repeat contacts must reuse both bindings. Use `--allow-warm` for a session with
prior hits, which cannot establish cold performance.
Compare material.slot.sync and frame timings with the previous run. Page append
and repack counts identify texture allocation pressure. In Studio, edit one material,
undo, and check both material preview and the active render backend.
