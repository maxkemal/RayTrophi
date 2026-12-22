// Read-only work queue for the 195-tree baseline. Freeze --json before integrating new rows.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { repo, src } from './upstream.mjs'
import { parseLivePresets, generator } from './ag23_28/common.mjs'

const { speciesCatalog } = await import(src + 'catalog.js')
const { australianCrowns } = await import(src + 'plants/australian-trees.js')
const trees = parseLivePresets()
const cpp = readFileSync(join(repo, 'RayTrophiStudio/source/src/Vegetation/PlantCatalog.cpp'), 'utf8')
const local = new Map([...cpp.matchAll(/\{"([^"]+)", "(grass|shrub|flower|fern)", k/g)]
  .map(([, name, kind]) => [name, kind]))
assert.equal(trees.size, 195, 'Catalog changed. Use the frozen Parti 34 manifest.')
assert.equal(local.size, 14)
assert.equal(speciesCatalog.length, 1758)
assert.equal(new Set(speciesCatalog.map(s => s.name)).size, speciesCatalog.length)
const batches = Object.fromEntries(Array.from({ length: 10 }, (_, i) => [35 + i, []]))
const flowers = speciesCatalog.filter(s => s.kind === 'flower').sort((a, b) => a.id - b.id)
const early = new Set(flowers.slice(0, 188).map(s => s.name))
function batch(s) {
  if (s.isTree) return australianCrowns[s.name] ? 43 : 44
  if (s.kind === 'grass') return 35
  if (s.kind === 'flower') return early.has(s.name) ? 36 : 37
  if (s.kind === 'shrub') return 38
  if (['fern', 'crop'].includes(s.kind)) return 39
  if (['cactus', 'succulent', 'bamboo', 'tropical'].includes(s.kind)) return 40
  if (['marine', 'aquatic', 'marsh', 'moss', 'liverwort', 'epiphyte', 'climber'].includes(s.kind)) return 41
  assert.ok(['scrub', 'herb', 'plantation', 'ornamental', 'carnivorous', 'berry'].includes(s.kind), s.kind)
  return 42
}
for (const s of speciesCatalog) {
  if (s.isTree && trees.has(s.name)) continue
  const { id, name, botanicalName, kind } = s
  batches[batch(s)].push({ id, name, botanicalName, kind, localNameCollision: local.has(name) })
}
const all = Object.values(batches).flat()
assert.equal(all.length, 1563)
assert.equal(new Set(all.map(s => s.id)).size, all.length)
assert.equal(batches[43].length + batches[44].length, 511)
const collisions = all.filter(s => s.localNameCollision).map(s => s.name).sort()
assert.deepEqual(collisions, ['Daisy', 'Lady Fern'])
if (process.argv.includes('--json')) {
  console.log(JSON.stringify({ generator, local: Object.fromEntries(local), batches }, null, 2))
} else {
  for (const [number, items] of Object.entries(batches)) {
    console.log(number, items.length, [...new Set(items.map(s => s.kind))].join(', '))
  }
  console.log('Unique candidates:', all.length, 'name collisions:', collisions.join(', '))
}
