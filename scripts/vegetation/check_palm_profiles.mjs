import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { src } from './upstream.mjs'

const pin = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const cwd = fileURLToPath(new URL('../', src))
const git = (...args) => execFileSync('git', args, { cwd, encoding: 'utf8' }).trim()
assert.equal(git('rev-parse', 'HEAD'), pin)
assert.equal(git('status', '--porcelain', '--', 'src'), '')
const { speciesCatalog } = await import(src + 'catalog.js')
const { grow } = await import(src + 'grow.js')
const palms = speciesCatalog.filter(x => x.type === 'Palm')
const counts = Object.fromEntries(['frond', 'pleated'].map(shape =>
  [shape, palms.filter(x => x.shape === shape).length]))
assert.equal(palms.length, 40)
assert.deepEqual(counts, { frond: 32, pleated: 8 })

function measure(species, seed) {
  const { wood, foliage, leaves } = grow({ species, seed })
  assert.ok(leaves > 0)
  const result = { species, seed, leaves }
  for (const [part, mesh] of Object.entries({ wood, foliage })) {
    const positions = mesh.attributes.position
    const indices = mesh.index
    assert.ok(positions.count && positions.array.every(Number.isFinite))
    const size = indices?.count ?? positions.count
    assert.ok(size > 0 && size % 3 === 0)
    if (indices) assert.ok(indices.array.every(i => i < positions.count))
    mesh.computeBoundingBox()
    const { min, max } = mesh.boundingBox
    result[part] = { triangles: size / 3, min: min.toArray(), max: max.toArray() }
    mesh.dispose()
  }
  return result
}

const samples = []
for (const [species, shape] of [['Canary Island Date Palm', 'frond'],
                                ['California Fan Palm', 'pleated']]) {
  const entry = palms.find(x => x.name === species)
  assert.equal(entry.shape, shape)
  assert.equal(entry.barkType, 'ringed')
  for (const seed of [1, 7, 42]) {
    const sample = measure(species, seed)
    assert.deepEqual(measure(species, seed), sample)
    samples.push(sample)
  }
}
console.log(JSON.stringify({ pin, counts, samples }, null, 2))
