# TreeGen candidate - hedge geometry coverage

This test-only patch targets ProcThreeTree 2bb8c3a6348533b3d3d4b739ebeff6338530f264.
It samples blade origins before mesh centering using the real landscaping generator,
rules, brush and seeded random stream. The solid hedge patches already span the
full footprint, so checking only final bounds would miss a bare side.

Run `node --test test/nature-hedge-geometry.test.js` after applying the patch
with dependencies installed. A clean archive with the local Three.js resolver
passed on seeds 1, 7 and 42 in balanced and closeup detail. A negative control
replacing both Math.sign(y) calls with 1 in the temporary copy failed as expected.
The four counts at seed 1 in balanced detail were 0, 182, 3 and 534.

The original brush already produces signed samples with rng() * 2 - 1.
No production defect is claimed. Submitted as [draft PR #71](https://github.com/SamG-Coder/ProcThreeTree/pull/71)
by maxkemal (0ae6744). All seven tests passed with
`node --test test/nature-hedge-geometry.test.js test/nature.test.js`.
