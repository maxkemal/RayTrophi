// Parti 62: Measures existing upstream leaf atlas maps (generateMaps) AND runs a
// seeded single-field primary+secondary vein prototype deriving height, tangent-space
// normal, and thickness on the same UV axis at Game (512) and Cinematic (1024).
// Usage: node scripts/vegetation/leaf_quality/part62_leaf_veins.mjs
import { performance } from 'node:perf_hooks'
import { rules, generateMaps } from '../ag23_28/common.mjs'

function measureUpstreamMaps(species, resolution) {
  const t0 = performance.now()
  const r = rules({ species, seed: 1, resolution })
  const maps = generateMaps(r, 'leaf')
  const ms = +(performance.now() - t0).toFixed(2)
  const info = {}
  let totalBytes = 0
  for (const [k, tex] of Object.entries(maps)) {
    const { data, width, height } = tex.image
    totalBytes += data.byteLength
    info[k] = { width, height, bytes: data.byteLength }
  }
  const alb = maps.albedo.image
  let alpha50 = 0
  for (let i = 0; i < alb.width * alb.height; i++) {
    if (alb.data[i * 4 + 3] >= 128) alpha50++
  }
  return {
    species,
    resolution,
    genMs: ms,
    totalBytes,
    alphaCoverage050: +(alpha50 / (alb.width * alb.height)).toFixed(5),
    maps: info,
  }
}

// Seeded single-field vein prototype (primary midrib + lateral secondary veins)
function runVeinPrototype(size, seed = 7) {
  const t0 = performance.now()
  const height = new Float32Array(size * size)
  const thickness = new Float32Array(size * size)
  const normal = new Uint8Array(size * size * 4)

  const pairCount = 7
  let minH = Infinity, maxH = -Infinity, veinPixels = 0
  for (let y = 0; y < size; y++) {
    const v = (y + 0.5) / size
    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size
      const du = Math.abs(u - 0.5)
      // Midrib tapers toward apex (v=1)
      const midribW = 0.018 * (1.0 - 0.72 * v) + 0.002
      const midrib = Math.max(0, 1.0 - du / midribW)
      // Secondary lateral veins branching from midrib
      let sec = 0
      for (let p = 0; p < pairCount; p++) {
        const v0 = 0.14 + p * 0.11 + ((seed * 17 + p * 31) % 7) * 0.003
        const targetV = v0 + du * (0.58 - 0.12 * v0)
        const dist = Math.abs(v - targetV)
        const w = 0.010 * (1.0 - 0.55 * du) + 0.0015
        const val = Math.max(0, 1.0 - dist / w) * Math.max(0, 1.0 - du * 2.1)
        if (val > sec) sec = val
      }
      const h = Math.min(1, Math.max(midrib, sec * 0.75))
      const i = y * size + x
      height[i] = h
      thickness[i] = 0.18 + 0.82 * h
      if (h > 0.1) veinPixels++
      if (h < minH) minH = h
      if (h > maxH) maxH = h
    }
  }
  // Derive tangent-space normals from the exact same height field
  const strength = 2.0
  let nonUnit = 0
  for (let y = 0; y < size; y++) {
    const ym = Math.max(0, y - 1), yp = Math.min(size - 1, y + 1)
    for (let x = 0; x < size; x++) {
      const xm = Math.max(0, x - 1), xp = Math.min(size - 1, x + 1)
      const dx = (height[y * size + xp] - height[y * size + xm]) * strength
      const dy = (height[yp * size + x] - height[ym * size + x]) * strength
      const len = Math.hypot(-dx, -dy, 1.0)
      const nx = -dx / len, ny = -dy / len, nz = 1.0 / len
      if (Math.abs(Math.hypot(nx, ny, nz) - 1.0) > 1e-4) nonUnit++
      const o = (y * size + x) * 4
      normal[o] = Math.round((nx * 0.5 + 0.5) * 255)
      normal[o + 1] = Math.round((ny * 0.5 + 0.5) * 255)
      normal[o + 2] = Math.round((nz * 0.5 + 0.5) * 255)
      normal[o + 3] = 255
    }
  }
  // Check low-mip vein retention (box downsample 4x)
  const mipSize = size >> 2
  let mipVein = 0
  for (let y = 0; y < mipSize; y++) {
    for (let x = 0; x < mipSize; x++) {
      let sum = 0
      for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) sum += height[(y * 4 + j) * size + (x * 4 + i)]
      if (sum / 16 > 0.1) mipVein++
    }
  }
  const ms = +(performance.now() - t0).toFixed(2)
  return {
    size,
    seed,
    genMs: ms,
    memoryBytes: height.byteLength + thickness.byteLength + normal.byteLength,
    heightRange: [+minH.toFixed(4), +maxH.toFixed(4)],
    veinCoverage: +(veinPixels / (size * size)).toFixed(5),
    mip2VeinCoverage: +(mipVein / (mipSize * mipSize)).toFixed(5),
    nonUnitNormals: nonUnit,
  }
}

const upstreamStats = [
  measureUpstreamMaps('English Oak', 512),
  measureUpstreamMaps('English Oak', 1024),
  measureUpstreamMaps('Silver Birch', 512),
  measureUpstreamMaps('Silver Birch', 1024),
]
const prototypeStats = [
  runVeinPrototype(512, 7),
  runVeinPrototype(1024, 7),
]
console.log(JSON.stringify({ pin: '3f0e5cf63ac037567bad71b8d886efa21f92c377', upstreamStats, prototypeStats }, null, 2))
