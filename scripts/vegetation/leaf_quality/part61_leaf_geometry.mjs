// Parti 61: Leaf geometry quality audit for English Oak and Silver Birch
// across seeds 1, 7, 42 at Game (resolution=512) and Cinematic (resolution=1024)
// on fixed ProcThreeTree v2.20.0 (3f0e5cf).
// Usage: node scripts/vegetation/leaf_quality/part61_leaf_geometry.mjs
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { rules, grow } from '../ag23_28/common.mjs'

const speciesList = ['English Oak', 'Silver Birch']
const seeds = [1, 7, 42]
const tiers = [
  { label: 'game', resolution: 512 },
  { label: 'cinematic', resolution: 1024 },
]

function analyzeFoliage(foliage) {
  const pos = foliage.attributes.position.array
  const norm = foliage.attributes.normal.array
  const uv = foliage.attributes.uv.array
  const idx = foliage.index.array
  const vCount = foliage.attributes.position.count
  const triCount = idx.length / 3

  let zeroArea = 0
  let inverted = 0
  let normalLenMin = Infinity
  let normalLenMax = -Infinity
  let nonUnitNormals = 0
  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity

  for (let i = 0; i < vCount; i++) {
    const nx = norm[i * 3], ny = norm[i * 3 + 1], nz = norm[i * 3 + 2]
    const len = Math.hypot(nx, ny, nz)
    if (len < normalLenMin) normalLenMin = len
    if (len > normalLenMax) normalLenMax = len
    if (Math.abs(len - 1.0) > 1e-3) nonUnitNormals++
    const u = uv[i * 2], v = uv[i * 2 + 1]
    if (u < u0) u0 = u; if (u > u1) u1 = u
    if (v < v0) v0 = v; if (v > v1) v1 = v
  }

  for (let t = 0; t < triCount; t++) {
    const a = idx[t * 3] * 3
    const b = idx[t * 3 + 1] * 3
    const c = idx[t * 3 + 2] * 3
    const abx = pos[b] - pos[a], aby = pos[b + 1] - pos[a + 1], abz = pos[b + 2] - pos[a + 2]
    const acx = pos[c] - pos[a], acy = pos[c + 1] - pos[a + 1], acz = pos[c + 2] - pos[a + 2]
    const cx = aby * acz - abz * acy
    const cy = abz * acx - abx * acz
    const cz = abx * acy - aby * acx
    const area2 = Math.hypot(cx, cy, cz)
    if (area2 < 1e-10) {
      zeroArea++
      continue
    }
    const nx = (norm[a] + norm[b] + norm[c]) / 3
    const ny = (norm[a + 1] + norm[b + 1] + norm[c + 1]) / 3
    const nz = (norm[a + 2] + norm[b + 2] + norm[c + 2]) / 3
    if (cx * nx + cy * ny + cz * nz < 0) inverted++
  }

  foliage.computeBoundingBox()
  const hash = createHash('sha256').update(Buffer.from(pos.buffer, pos.byteOffset, pos.byteLength)).digest('hex').slice(0, 16)
  return {
    vertices: vCount,
    triangles: triCount,
    zeroAreaTris: zeroArea,
    invertedTris: inverted,
    normalLenRange: [+normalLenMin.toFixed(4), +normalLenMax.toFixed(4)],
    nonUnitNormals,
    uvBounds: [+u0.toFixed(4), +v0.toFixed(4), +u1.toFixed(4), +v1.toFixed(4)],
    boundsY: [+foliage.boundingBox.min.y.toFixed(4), +foliage.boundingBox.max.y.toFixed(4)],
    posSha16: hash,
  }
}

const results = []
for (const species of speciesList) {
  for (const seed of seeds) {
    for (const tier of tiers) {
      const r1 = rules({ species, seed, resolution: tier.resolution })
      const g1 = grow(r1)
      const a1 = analyzeFoliage(g1.foliage)
      // Determinism check on seed 1
      let deterministic = true
      if (seed === 1) {
        const g2 = grow(rules({ species, seed, resolution: tier.resolution }))
        const a2 = analyzeFoliage(g2.foliage)
        deterministic = a1.posSha16 === a2.posSha16 && a1.triangles === a2.triangles
        assert.equal(deterministic, true, `${species} ${tier.label} non-deterministic`)
      }
      results.push({ species, seed, tier: tier.label, resolution: tier.resolution, leaves: g1.leaves, deterministic, ...a1 })
    }
  }
}
console.log(JSON.stringify({ pin: '3f0e5cf63ac037567bad71b8d886efa21f92c377', results }, null, 2))
