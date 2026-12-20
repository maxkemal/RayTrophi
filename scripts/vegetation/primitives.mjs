// Writes tests/vegetation_fixtures/primitives.txt: reference values for the C++ primitives and recipe.
// node primitives.mjs
// One record per line: kind, inputs, "=", outputs. Doubles use the shortest round-trip form.
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures, src } from './upstream.mjs'

const T = await import('three')
const { random } = await import(src + 'random.js')
const { noiseSource } = await import(src + 'noise.js')
const { rules } = await import(src + 'rules.js')

const lines = []
const text = (v) => (Object.is(v, -0) ? '-0' : String(v))
const emit = (kind, input, output) => lines.push([kind, ...input.map(text), '=', ...output.map(text)].join(' '))
const rand = random(20251220)
const between = (lo, hi) => lo + (hi - lo) * rand()

// PRNG: first draws of plain, wrapped, fractional and negative seeds, then a deep draw.
for (const seed of [1, 334, 894, 14, 999999, 1327217884, 572199062, 2147483647, 4294967295, 8589934595, 0.5, 333.75, -7, -0.5]) {
  const next = random(seed)
  emit('rng', [seed], Array.from({ length: 24 }, next))
}
for (const [seed, skip] of [[1, 26800], [894, 309583]]) {
  const next = random(seed)
  for (let i = 0; i < skip; i++) next()
  emit('rngskip', [seed, skip], [next()])
}

// Noise: every lattice size the oak uses, with samples outside the base tile.
const sizes = [[89, 67], [5, 11], [5, 3], [15, 8], [47, 31], [133, 119], [20, 4], [83, 14], [15, 4], [15, 32],
  [8, 6], [98, 18], [237, 48], [86, 93], [213, 237], [42, 7], [7, 10], [223, 177], [227, 109], [11, 13],
  [34, 39], [71, 85], [25, 28], [151, 167], [64, 51], [1, 1], [255, 255]]
for (const seed of [14, 347]) {
  const source = noiseSource(seed)
  for (const [w, h] of sizes)
    for (let i = 0; i < 8; i++) {
      const u = i === 0 ? 0 : i === 1 ? 1 : between(-2.5, 3.5),
        v = i === 0 ? 1 : i === 1 ? 0 : between(-2.5, 3.5)
      emit('noise', [seed, u, v, w, h], [source.noise(u, v, w, h)])
      emit('cells', [seed, u, v, w, h], [source.cells(u, v, w, h)])
    }
}

// three.js centripetal Catmull-Rom, including repeated points.
for (let n = 2; n <= 9; n++)
  for (const segments of [1, 5, 16]) {
    const points = Array.from({ length: n }, () => [between(-5, 5), between(0, 10), between(-5, 5)])
    if (n === 6) points[3] = [...points[2]]
    if (n === 7) points[1] = [...points[0]]
    const curve = new T.CatmullRomCurve3(points.map((p) => new T.Vector3(...p)))
    emit('curve', [n, segments, ...points.flat()], curve.getPoints(segments).flatMap((p) => p.toArray()))
  }

// Colour management and vector helpers.
for (const hex of ['#000000', '#ffffff', '#0a0b0c', '#776854', '#4e752d', '#bdda58', '#b9aa8c', '#d8ebbc', '#c43e16', '#e5B149']) {
  const linear = new T.Color(hex)
  emit('colour', [hex], [...linear.toArray(), ...linear.clone().convertLinearToSRGB().toArray()])
}
for (let i = 0; i < 40; i++) {
  const v = [between(-3, 3), between(-3, 3), between(-3, 3)]
  const axis = new T.Vector3(between(-1, 1), between(-1, 1), between(-1, 1)).normalize()
  const angle = between(-7, 7)
  emit('rotate', [...v, ...axis.toArray(), angle], new T.Vector3(...v).applyAxisAngle(axis, angle).toArray())
  emit('normalize', v, new T.Vector3(...v).normalize().toArray())
}
emit('normalize', [0, 0, 0], new T.Vector3().normalize().toArray())

// Integer and typed-array conversions.
const edges = [0, 0.49999999999999994, 0.5, 1.5, 2.5, 3.5, 126.5, 127.5, 254.5, 254.50000000000003, 255.5, 256, 300.7,
  -0.4, -0.5, -0.6, -1.5, -2.5, -3.7, 511.9, 4294967297.5, 1e300]
for (const v of [...edges, ...Array.from({ length: 30 }, () => between(-40, 300))]) {
  emit('round', [v], [Math.round(v)])
  emit('u8clamp', [v], [...new Uint8ClampedArray([v])])
  if (Math.abs(v) < 1e15) emit('u8', [v], [...new Uint8Array([v])])
}
emit('u8clamp', [NaN], [...new Uint8ClampedArray([NaN])])

// Transcendentals: measures V8 against the C runtime, not the port.
const table = (name, count, make) => {
  for (let i = 0; i < count; i++) {
    const args = make()
    emit('math', [name, ...args], [Math[name](...args)])
  }
}
table('sin', 400, () => [between(-60, 60)])
table('cos', 400, () => [between(-60, 60)])
table('exp', 300, () => [between(-20, 3)])
table('atan2', 200, () => [between(-3, 3), between(-3, 3)])
table('asin', 100, () => [between(-0.96, 0.96)])
table('acos', 100, () => [between(-1, 1)])
const powers = [0.25, 0.41666, 0.43, 0.76, 0.84, 0.86, 0.89, 1.12, 1.28, 2, 2.4, 3, 8, 12]
table('pow', 400, () => [between(0, 1.6), powers[Math.floor(rand() * powers.length)]])
table('hypot', 150, () => [between(-3, 3), between(-3, 3)])
table('hypot', 150, () => [between(-3, 3), between(-3, 3), 1])

// Recipes. Scalars only: nested features are rejected by the C++ side until they are ported.
const oak = { species: 'English Oak' }
const cases = [
  { seed: 1 }, {}, { seed: 12.5, height: 14.2, radius: 0.51 }, { seed: -4, height: 1000, branches: 99.4, forks: 0 },
  { seed: 1e9, bend: -3, lean: 2 }, { detail: 'closeup', habit: 'winter', resolution: 1024, barkResolution: 2048 },
  { leaf: '#ABCDEF', bark: '#000000' }, { leafWidth: 0.4, leafRibs: 7.5, leafPairs: null, needleRise: 99 },
  { roughness: 0.4, barkType: 'plate', shape: 'maple', resolution: 256, spots: 0.1 },
  { roughness: 0.4, barkType: 'plate', shape: 'maple', resolution: 256, spots: 0.1, leafRoughness: 0.7 },
  { roughness: 0.4 }, { heightMode: 'legacy', branchCards: 'crossed', cardLeaves: 9.5, leafOpacity: 0.5 },
  { leafSource: 'native', barkSource: 'native' }, { shader: null, paint: null, growth: false, rootSite: false },
  { height: 'tall' }, { height: null }, { height: NaN }, { leaf: 'green' }, { leaf: '#fff' }, { resolution: 333 },
  { habit: 'nope' }, { leafForm: null }, { barkType: 3 }, { seed: true },
]
for (const input of cases) {
  let result
  try {
    result = JSON.stringify(rules({ ...oak, ...input }))
  } catch {
    result = null
  }
  lines.push('recipe')
  for (const [key, v] of Object.entries(input)) {
    const type = v === null ? 'null' : typeof v
    lines.push(`in ${type} ${key} ${v}`)
  }
  lines.push(result === null ? 'error' : 'out ' + result)
}

const head = '# ProcThreeTree 3f0e5cf63ac037567bad71b8d886efa21f92c377, three.js 0.187.0. Written by scripts/vegetation/primitives.mjs.'
writeFileSync(join(fixtures, 'primitives.txt'), [head, ...lines, ''].join('\n'))
console.log(`${lines.length} lines, node ${process.version}`)
