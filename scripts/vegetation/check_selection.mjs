// Re-run the pinned TreeGen geometry and verify the structural assumptions in PttGrow.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures, src } from './upstream.mjs'

const { grow } = await import(src + 'grow.js')
const { rules } = await import(src + 'rules.js')
const { supportsSurfaceRoots } = await import(src + 'surface-roots.js')
const read = file => JSON.parse(readFileSync(file, 'utf8'))
for (const species of ['Mountain Cabbage Tree', 'Polylepis incana', 'Polylepis pauta',
  'Polylepis reticulata']) {
  const slug = species.toLowerCase().replaceAll(' ', '_')
  const poly = species.startsWith('Polylepis ')
  for (const seed of [1, 7, 42]) {
    const file = join(fixtures, 'bark_only', slug, slug + '_seed' + seed)
    const p = rules({ species, seed })
    assert.deepEqual(JSON.parse(JSON.stringify(p)), read(file + '.recipe.json'))
    const expected = read(file + '.summary.json')
    const { wood, foliage, leaves } = grow(p)
    assert.equal(leaves, expected.leaves)
    assert.equal(supportsSurfaceRoots(species, p.habit), poly)
    const grids = wood.lodGrids
    for (let i = 1; i <= 9; ++i) {
      assert.deepEqual([...grids.slice(i * 3, i * 3 + 3)], [8, poly ? 10 : 16, 1])
    }
    if (poly) {
      for (const i of [10, 11]) {
        // Junction fitting may add five collar rows.
        assert.ok([22, 27].includes(grids[i * 3]))
        assert.equal(grids[i * 3 + 2], 1)
      }
    }
    for (const [part, mesh] of [['bark', wood], ['leaf', foliage]]) {
      mesh.computeBoundingBox()
      assert.deepEqual({
        vertices: mesh.attributes.position.count, triangles: mesh.index.count / 3,
        min: mesh.boundingBox.min.toArray(), max: mesh.boundingBox.max.toArray()
      }, expected.geometry[part], file)
      mesh.dispose()
    }
  }
  console.log(species, 'upstream seeds 1, 7, 42 passed')
}
