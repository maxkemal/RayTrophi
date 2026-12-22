// Parti 64 / Q4: Trunk/branch joint, bark UV seam, and root contact audit
// for English Oak and Silver Birch (seed 7) on fixed 3f0e5cf.
// Usage: node scripts/vegetation/quality_ag/part64_q4_joints.mjs
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures, repo, slugOf } from '../ag23_28/common.mjs'

const tmpRoot = join(fixtures, 'local', 'ag64_tmp')
mkdirSync(tmpRoot, { recursive: true })

const targets = ['English Oak', 'Silver Birch']
const out = []

for (const species of targets) {
  const dir = join(tmpRoot, slugOf(species))
  mkdirSync(dir, { recursive: true })
  execFileSync(
    process.execPath,
    [join(repo, 'scripts', 'vegetation', 'fixture.mjs'), '--species', species, '--seed', '7', '--wood', '--out', dir],
    { stdio: 'pipe' },
  )
  const trace = JSON.parse(readFileSync(join(dir, 'trace.json'), 'utf8'))
  const sum = JSON.parse(readFileSync(join(dir, 'summary.json'), 'utf8'))
  const pos = new Float32Array(readFileSync(join(dir, 'bark.position.bin')).buffer.slice(0))
  const norm = new Float32Array(readFileSync(join(dir, 'bark.normal.bin')).buffer.slice(0))
  const uv = new Float32Array(readFileSync(join(dir, 'bark.uv.bin')).buffer.slice(0))

  let rootBelowZero = 0
  let nonUnitNorm = 0
  let uMax = -Infinity, vMax = -Infinity
  const vCount = pos.length / 3
  for (let i = 0; i < vCount; i++) {
    if (pos[i * 3 + 1] < 0) rootBelowZero++
    const nLen = Math.hypot(norm[i * 3], norm[i * 3 + 1], norm[i * 3 + 2])
    if (Math.abs(nLen - 1.0) > 1e-3) nonUnitNorm++
    if (uv[i * 2] > uMax) uMax = uv[i * 2]
    if (uv[i * 2 + 1] > vMax) vMax = uv[i * 2 + 1]
  }
  const byLevel = {}
  let orphanLimbs = 0
  for (const l of trace.limbs) {
    byLevel[l.level] = (byLevel[l.level] ?? 0) + 1
    if (l.id > 0 && (l.parent < 0 || l.parent >= l.id)) orphanLimbs++
  }
  out.push({
    species,
    seed: 7,
    barkVertices: vCount,
    barkTriangles: sum.geometry.bark.triangles,
    limbsTotal: trace.limbs.length,
    limbsByLevel: byLevel,
    orphanLimbs,
    rootVerticesBelowZeroY: rootBelowZero,
    barkBoundsY: [+sum.geometry.bark.min[1].toFixed(4), +sum.geometry.bark.max[1].toFixed(4)],
    nonUnitNormals: nonUnitNorm,
    uvMax: [+uMax.toFixed(4), +vMax.toFixed(4)],
  })
  rmSync(dir, { recursive: true, force: true })
}
rmSync(tmpRoot, { recursive: true, force: true })
console.log(JSON.stringify({ pin: '3f0e5cf63ac037567bad71b8d886efa21f92c377', results: out }, null, 2))
