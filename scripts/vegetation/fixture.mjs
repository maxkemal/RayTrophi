// Runs upstream ProcThreeTree as the parity oracle and dumps what it produced.
// node fixture.mjs --species "English Oak" --seed 1 --name oak_seed1 [--plain] [--wood] [--set height=17 ...]
// --set overrides one recipe field and may repeat. --wood skips leaf buffers and textures.
// --plain disables instrumentation (used to prove the trace does not change the output,
// and for coverage runs where source offsets must stay original).
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const args = process.argv.slice(2)
const option = (key, fallback) => (args.includes(key) ? args[args.indexOf(key) + 1] : fallback)
const plain = args.includes('--plain')
const woodOnly = args.includes('--wood')
const overrides = {}
args.forEach((arg, i) => {
  if (arg !== '--set') return
  const [key, text] = args[i + 1].split('=')
  overrides[key] = text !== '' && Number.isFinite(Number(text)) ? Number(text) : text
})
const species = option('--species', 'English Oak')
const seed = Number(option('--seed', '1'))
const name = option('--name', 'oak_seed1')
const fixtures = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const out = option('--out', join(fixtures, 'local', name))

const streams = []
const limbs = []
globalThis.__vegStream = (streamSeed) => streams[streams.push({ seed: streamSeed, draws: 0 }) - 1]

const stack = []
const draws = () => streams.reduce((sum, s) => sum + s.draws, 0)
globalThis.__vegLimb = (impl, callArgs, counts) => {
  const [, , radius, segments, sides, level] = callArgs
  const [wood0, leaf0] = counts()
  const limb = { id: limbs.length, parent: stack.at(-1) ?? -1, level, radius, segments, sides,
    firstDraw: draws(), firstWoodVertex: wood0, firstFoliageVertex: leaf0 }
  limbs.push(limb)
  stack.push(limb.id)
  const result = impl(...callArgs)
  stack.pop()
  const [wood1, leaf1] = counts()
  Object.assign(limb, { draws: draws() - limb.firstDraw, woodVertices: wood1 - wood0, foliageVertices: leaf1 - leaf0 })
  return result
}

function instrument(url, source) {
  if (url.endsWith('/src/random.js')) {
    const patched = source.replace('export function random(seed) {\n  return () => {',
      'export function random(seed) {\n  const stream = globalThis.__vegStream(seed)\n  return () => {\n    stream.draws++')
    if (patched === source) throw Error('random.js no longer matches the instrumentation')
    return patched
  }
  if (url.endsWith('/src/grow.js')) {
    const patched = source.replace('\n  function limb(\n',
      '\n  function limb(...callArgs) {\n    return globalThis.__vegLimb(limbImpl, callArgs, () => [wood.count, foliage.count])\n  }\n  function limbImpl(\n')
    if (patched === source) throw Error('grow.js no longer matches the instrumentation')
    // Wood colour before canopy shading, so the wood port can be checked without leaves.
    const shade = '\n  for (const batch of [wood, foliage])\n'
    if (patched.split(shade).length !== 2) throw Error('grow.js no longer matches the shading hook')
    return patched.replace(shade, '\n  globalThis.__vegTint = wood.tint.slice(0, wood.count * 3)' + shade)
  }
  return null
}

const threeUrl = pathToFileURL(join(upstream, 'three') + '/').href
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true }
    if (specifier.startsWith('three/addons/'))
      return { url: threeUrl + 'examples/jsm/' + specifier.slice('three/addons/'.length), shortCircuit: true }
    return next(specifier, context)
  },
  load(url, context, next) {
    const result = next(url, context)
    if (plain || !url.startsWith('file:')) return result
    const patched = instrument(url, readFileSync(fileURLToPath(url), 'utf8').replaceAll('\r\n', '\n'))
    return patched === null ? result : { ...result, source: patched }
  },
})

const src = pathToFileURL(join(upstream, 'ptt', 'src') + '/').href
const { rules } = await import(src + 'rules.js')
const { grow } = await import(src + 'grow.js')
const { generateMaps } = await import(src + 'maps.js')

mkdirSync(out, { recursive: true })
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex')
const buffers = {}
function dump(key, array, itemSize) {
  const bytes = Buffer.from(array.buffer, array.byteOffset, array.byteLength)
  writeFileSync(join(out, key + '.bin'), bytes)
  buffers[key] = { type: array.constructor.name, itemSize, length: array.length, sha256: sha(bytes) }
}

const input = { species, seed, ...overrides }
const recipe = rules(input)
writeFileSync(join(out, 'recipe.json'), JSON.stringify(recipe, null, 2))

const grown = grow(recipe)
const rng = streams.map((s) => ({ ...s }))
const geometry = {}
if (!plain) {
  dump('bark.tintBeforeShade', globalThis.__vegTint, 3)
  dump('bark.lodGrids', grown.wood.lodGrids, 3)
  dump('bark.rigLinks', grown.wood.rigLinks, 3)
}
for (const [part, mesh] of [['bark', grown.wood], ['leaf', grown.foliage]]) {
  if (woodOnly && part === 'leaf') continue
  for (const [key, attribute] of Object.entries(mesh.attributes))
    dump(part + '.' + key, attribute.array, attribute.itemSize)
  dump(part + '.index', mesh.index.array, 1)
  mesh.computeBoundingBox()
  geometry[part] = { vertices: mesh.attributes.position.count, triangles: mesh.index.count / 3,
    min: mesh.boundingBox.min.toArray(), max: mesh.boundingBox.max.toArray() }
}

const maps = {}
for (const kind of woodOnly ? [] : ['bark', 'leaf']) {
  for (const [key, texture] of Object.entries(generateMaps(recipe, kind))) {
    const { data, width, height } = texture.image
    dump(kind + '.map.' + key, data, 4)
    maps[kind + '.' + key] = { width, height }
  }
}

if (!plain) {
  writeFileSync(join(out, 'trace.json'), JSON.stringify({ rng, limbs }))
  // The same trace for the C++ test.
  writeFileSync(join(out, 'streams.bin'), new Float64Array(rng.flatMap((s) => [s.seed, s.draws])))
  writeFileSync(join(out, 'limbs.bin'), new Float64Array(limbs.flatMap((l) =>
    [l.level === 'terminal' ? 3 : l.level, l.radius, l.draws, l.firstWoodVertex, l.woodVertices])))
}
const byLevel = {}
for (const limb of limbs) byLevel[limb.level] = (byLevel[limb.level] ?? 0) + 1
const summary = {
  upstream: 'ProcThreeTree 3f0e5cf63ac037567bad71b8d886efa21f92c377', three: '0.187.0', node: process.version,
  species, seed, ...(Object.keys(overrides).length ? { overrides } : {}), leaves: grown.leaves, geometry, maps,
  buffers: Object.fromEntries(Object.entries(buffers).sort(([a], [b]) => a.localeCompare(b))),
}
if (!plain)
  Object.assign(summary, { growRng: rng, limbs: { total: limbs.length, byLevel } })
writeFileSync(join(out, 'summary.json'), JSON.stringify(summary, null, 1) + '\n')
console.log(JSON.stringify({ leaves: grown.leaves, geometry, streams: rng.length, limbs: limbs.length, byLevel }))
