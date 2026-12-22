// Offline geometry audit. The renderer welds these grids before classification.
// Usage: node scripts/vegetation/check_surface_root_wind.mjs [upstream checkout]
import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'

const local = new URL('../../tests/vegetation_fixtures/local/upstream/', import.meta.url)
const source = process.argv[2] ? pathToFileURL(resolve(process.argv[2]) + '/') : new URL('ptt/', local)
const roots = []
globalThis.recordRoot = (start, count) => roots.push([start, count])
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') {
      return { url: new URL('three/build/three.module.js', local).href, shortCircuit: true }
    }
    if (specifier.startsWith('three/addons/')) {
      const file = 'three/examples/jsm/' + specifier.slice('three/addons/'.length)
      return { url: new URL(file, local).href, shortCircuit: true }
    }
    return next(specifier, context)
  },
  load(url, context, next) {
    const result = next(url, context)
    if (!url.endsWith('/surface-roots.js')) return result
    const marker = 'grids.push(segments, sides, fork ? 2 : 1)'
    assert.ok(String(result.source).includes(marker))
    const trace = 'globalThis.recordRoot(wood.count, (segments + 1) * (sides + 1))'
    return { ...result, source: String(result.source).replace(marker, trace + '\n    ' + marker) }
  },
})

const { rules } = await import(new URL('src/rules.js', source))
const { grow } = await import(new URL('src/grow.js', source))
const range = (arr, axis) => Math.max(...arr.map(x => x[axis])) - Math.min(...arr.map(x => x[axis]))
const span = arr => Math.max(range(arr, 0), range(arr, 2))

for (const species of ['English Oak', 'Silver Birch', 'West Himalayan Spruce']) {
  let total = 0
  let small = 0
  for (const seed of [1, 7, 42]) {
    roots.length = 0
    const p = rules({ species, seed, surfaceRoots: 1 })
    assert.equal(p.species, species)
    const { wood, foliage } = grow(p)
    const a = wood.attributes.position
    wood.computeBoundingBox()
    foliage.computeBoundingBox()
    const h = Math.max(wood.boundingBox.max.y, foliage.boundingBox.max.y)
    assert.ok(roots.length > 0)
    for (const [start, count] of roots) {
      const points = Array.from({ length: count }, (_, i) => [
        a.getX(start + i), a.getY(start + i), a.getZ(start + i),
      ])
      const contact = points.filter(v => Math.abs(v[1]) <= .0002 * h)
      const y = points.map(v => v[1])
      const pinned = h >= 1.2 && count >= 6 && Math.max(...y) <= .22 * h &&
        Math.min(...y) >= -.005 * h && span(points) >= .003 * h && contact.length >= 3 &&
        contact.length * 5 >= count && span(contact) >= .7 * span(points)
      assert.ok(pinned, JSON.stringify({ species, seed, start, count }))
      if (Math.hypot(...[0, 1, 2].map(axis => range(points, axis))) < .18 * h) small++
      total++
    }
    wood.dispose()
    foliage.dispose()
  }
  console.log(species, { total, small })
}
