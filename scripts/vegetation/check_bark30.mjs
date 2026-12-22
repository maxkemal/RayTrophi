// Replay the pinned JS reference independently of the Studio IPC comparison.
import { strict as assert } from 'node:assert'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { basename, dirname, join } from 'node:path'
import { fixtures, repo, src } from './upstream.mjs'

const { grow } = await import(src + 'grow.js')
const { rules } = await import(src + 'rules.js')
const { generateMaps } = await import(src + 'maps.js')
const read = path => JSON.parse(readFileSync(path, 'utf8'))
const ag44 = process.argv.includes('--ag44')
const ag48 = process.argv.includes('--ag48')
assert.ok(!(ag44 && ag48))
const selected = ag48 ? read(new URL('./trees48.json', import.meta.url))
  : ag44 ? read(new URL('./trees44.json', import.meta.url))
  : ['Blackwood', ...read(new URL('./bark30.json', import.meta.url))]
const paths = new Map()
if (ag44 || ag48) {
  const file = ag48 ? 'ag46_48/48/remaining_477.jsonl' : 'ag34_45/44/entries.jsonl'
  const rows = readFileSync(join(fixtures, file), 'utf8')
  for (const line of rows.trim().split('\n')) {
    const row = JSON.parse(line)
    if (selected.includes(row.displayName))
      paths.set(row.displayName, join(repo, row.existingFixturePath))
  }
  assert.equal(paths.size, selected.length)
}
const types = new Map()
let checked = 0
let textures = 0
for (const species of selected) {
  const root = paths.has(species) ? dirname(paths.get(species))
    : join(fixtures, species === 'Blackwood' ? 'ready35' : 'bark_only')
  const slug = paths.has(species) ? basename(paths.get(species))
    : read(join(root, 'manifest.json')).exportedSpecies.find(x => x.species === species).slug
  for (const seed of [1, 7, 42]) {
    const file = join(root, slug, slug + '_seed' + seed)
    const recipe = rules({ species, seed })
    const summary = read(file + '.summary.json')
    assert.deepEqual(JSON.parse(JSON.stringify(recipe)), read(file + '.recipe.json'), file)
    const tree = grow(recipe)
    assert.equal(tree.leaves, summary.leaves, file)
    for (const [part, mesh] of [['bark', tree.wood], ['leaf', tree.foliage]]) {
      mesh.computeBoundingBox()
      assert.deepEqual({
        vertices: mesh.attributes.position.count, triangles: mesh.index.count / 3,
        min: mesh.boundingBox.min.toArray(), max: mesh.boundingBox.max.toArray()
      }, summary.geometry[part], file)
      mesh.dispose()
    }
    if (!ag44 && seed === 1) {
      const sample = read(join(root, slug, slug + '_bark_sample.json'))
      for (const [name, map] of Object.entries(generateMaps(recipe, 'bark'))) {
        const key = 'bark' + name[0].toUpperCase() + name.slice(1) + 'Sha256'
        assert.equal(createHash('sha256').update(map.image.data).digest('hex'), sample[key], file + key)
        map.dispose()
        textures++
      }
      if (species !== 'Blackwood') types.set(recipe.barkType, 1 + (types.get(recipe.barkType) ?? 0))
    }
    checked++
  }
}
console.log('Upstream fixture checks', checked, 'geometry and recipes,', textures, 'bark maps')
console.log(Object.fromEntries(types))
