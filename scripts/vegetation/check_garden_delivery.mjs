// Independent check of the Antigravity selection. Do not overwrite the raw delivery.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures, src } from './upstream.mjs'

const { rules } = await import(src + 'rules.js')
const { grow } = await import(src + 'grow.js')
const { speciesCatalog } = await import(src + 'catalog.js')
const { phenologyId } = await import(src + 'phenology.js')
const rows = file => readFileSync(join(fixtures, 'selection', file + '.jsonl'), 'utf8')
  .trim().split('\n').map(JSON.parse)
const trees = rows('trees_9_audit')
const plants = rows('nontree_9_audit')
assert.equal(trees.length, 9)
assert.equal(plants.length, 9)
const ids = new Set()
let comparisons = 0
for (const row of [...trees, ...plants]) {
  const correction = row.species === 'Lavender' && row.sourceId == null
  const species = correction ? 'English Lavender' : row.species
  const id = correction ? 534 : row.sourceId
  assert.equal(speciesCatalog.find(item => item.id === id)?.name, species)
  assert(!ids.has(id))
  ids.add(id)
  for (const seed of [1, 7, 42]) {
    const recipe = rules({ species, seed })
    assert.equal(recipe.species, species, 'rules fallback: ' + species)
    const { wood, foliage, leaves } = grow(recipe)
    const actual = {
      barkVertices: wood.attributes.position.count, leafVertices: foliage.attributes.position.count,
      barkTriangles: (wood.index?.count ?? 0) / 3, leafTriangles: (foliage.index?.count ?? 0) / 3,
      leaves
    }
    if (correction) {
      console.log('Replacement', species, id, seed, JSON.stringify(actual))
    } else {
      for (const [key, value] of Object.entries(actual)) {
        assert.equal(value, row.seeds[seed][key], species + ' seed ' + seed + ' ' + key)
      }
      ++comparisons
    }
    wood.dispose()
    foliage.dispose()
  }
}
const seasonal = rows('trees_9_season')
assert.equal(seasonal.length, 36)
let unsupported = 0
for (const tree of trees) {
  const species = tree.species
  const samples = seasonal.filter(row => row.species === species)
  assert.deepEqual(samples.map(row => row.seasonDay).sort((a,b) => a-b), [15, 105, 185, 295])
  for (const sample of samples) {
    const recipe = rules({ species, seed: 1, seasonDay: sample.seasonDay })
    if (!phenologyId(species) || !recipe.phenology) {
      ++unsupported
      assert.equal(sample.totalTriangles, tree.seeds[1].totalTriangles)
      assert.equal(sample.leaves, tree.seeds[1].leaves)
    }
  }
}
console.log('Matching seed runs:', comparisons, 'unverified seasonal rows:', unsupported)
console.log('Scatter and card costs require separate Studio measurements.')
