// Verifies and exports Parti 20 (oval_wave3):
// Audits all 12 oval/smooth candidates listed in Parti 19's
// missing_trees_scan.json for:
//   - special growth paths (grow.js, crownForm.spire/tiers/buttress/bole/forkStart,
//     broadleaf/woodlandCrowns, habit, branchCards, arrangement)
//   - leaf drawing paths (foliage.js custom flags, organ, maps.js dispatch, margin)
//   - bark pattern dispatch (bark-patterns.js nativeBark vs generic smooth,
//     nativeFinish, groove/ridge/lichen/scars)
// Exports seed 1/7/42 recipe, profile, geometry/bounds summary, leaf atlas ref,
// and bark sample stats for all candidates that pass strict verification
// (no unsupported special growth, leaf, or bark path).
// Lists any candidates requiring special paths separately in manifest.json.
// Leaves Parti 19 missing_trees_scan.json untouched (historical).
// Does not touch Ptt*, UI, catalog, generated .inl, or existing tests.
// Usage: node scripts/vegetation/export_oval_wave3.mjs
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const repo = join(here, '..', '..')
const fixtures = join(repo, 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'oval_wave3')
const tempRoot = join(fixtures, 'local', 'oval_wave3_tmp')
const threeUrl = pathToFileURL(join(upstream, 'three') + '/').href

registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true }
    if (specifier.startsWith('three/addons/'))
      return { url: threeUrl + 'examples/jsm/' + specifier.slice('three/addons/'.length), shortCircuit: true }
    return next(specifier, context)
  },
})

const srcDir = join(upstream, 'ptt', 'src')
const src = pathToFileURL(srcDir + '/').href
const { speciesCatalog } = await import(src + 'catalog.js')
const { rules } = await import(src + 'rules.js')
const { foliageProfile } = await import(src + 'foliage.js')
const { woodlandCrowns } = await import(src + 'plants/woodlands.js')
const { broadleaves } = await import(src + 'plants/broadleaves.js')

const growText = readFileSync(join(srcDir, 'grow.js'), 'utf8')
const barkText = readFileSync(join(srcDir, 'bark-patterns.js'), 'utf8')
const mapsText = readFileSync(join(srcDir, 'maps.js'), 'utf8')
const foliageText = readFileSync(join(srcDir, 'foliage.js'), 'utf8')

const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const seeds = [1, 7, 42]

// Candidate list comes directly from Parti 19's historical missing_trees_scan.json
const parti19Scan = JSON.parse(readFileSync(join(fixtures, 'birch_wave1', 'missing_trees_scan.json'), 'utf8'))
const candidates = parti19Scan.readyCleanWithCurrentGenerators['oval/smooth'] ?? []

function parseNativeBark(text) {
  const m = text.match(/const nativeBark\s*=\s*\{([\s\S]*?)\n\}/)
  const map = {}
  if (!m) return map
  for (const line of m[1].split('\n')) {
    const kv = line.match(/^\s*(?:'([^']+)'|"([^"]+)"|([A-Za-z0-9_]+))\s*:\s*'([^']+)'/)
    if (kv) map[kv[1] ?? kv[2] ?? kv[3]] = kv[4]
  }
  return map
}
const nativeBark = parseNativeBark(barkText)

function sampleRgbaStats(binPath, width, height) {
  const buf = readFileSync(binPath)
  const count = width * height
  let minR = 255, minG = 255, minB = 255, minA = 255
  let maxR = 0, maxG = 0, maxB = 0, maxA = 0
  let sumR = 0, sumG = 0, sumB = 0, sumA = 0
  let alphaGt50 = 0
  for (let i = 0; i < count; i++) {
    const o = i * 4
    const r = buf[o], g = buf[o + 1], b = buf[o + 2], a = buf[o + 3]
    if (r < minR) minR = r
    if (g < minG) minG = g
    if (b < minB) minB = b
    if (a < minA) minA = a
    if (r > maxR) maxR = r
    if (g > maxG) maxG = g
    if (b > maxB) maxB = b
    if (a > maxA) maxA = a
    sumR += r
    sumG += g
    sumB += b
    sumA += a
    if (a >= 128) alphaGt50++
  }
  const px = (x, y) => {
    const o = (y * width + x) * 4
    return [buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]
  }
  return {
    width,
    height,
    meanRgba: [
      +(sumR / count).toFixed(2),
      +(sumG / count).toFixed(2),
      +(sumB / count).toFixed(2),
      +(sumA / count).toFixed(2),
    ],
    minRgba: [minR, minG, minB, minA],
    maxRgba: [maxR, maxG, maxB, maxA],
    alphaCoverageGe050: +(alphaGt50 / count).toFixed(5),
    samples: {
      topLeft: px(0, 0),
      center: px(Math.floor(width / 2), Math.floor(height / 2)),
      midRight: px(Math.floor(width * 0.75), Math.floor(height / 2)),
      bottomMid: px(Math.floor(width / 2), height - 1),
    },
  }
}

// Check if a species name appears directly in grow.js / bark-patterns.js / maps.js / foliage.js
function mentionsSpecies(text, name) {
  return text.includes(`'${name}'`) || text.includes(`"${name}"`) || text.includes(`\`${name}\``)
}

function nonAsciiChars(str) {
  const out = []
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i)
    if (code > 127) {
      out.push({ index: i, char: str[i], codePoint: `U+${code.toString(16).toUpperCase().padStart(4, '0')}` })
    }
  }
  return out
}

const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')

// Standard BladeKind values already handled cleanly by PttLeaves.cpp oval/broadleaf path
// (plus known special foliageProfile keys that may require extra parity work)
const supportedFoliageKeys = new Set([
  'shape', 'margin', 'width', 'depth', 'lobes', 'ribs', 'teeth', 'bend', 'petiole',
  'sweep', 'acuminate', 'pointedHeart', 'cup', 'fold', 'twist', 'curl', 'droop',
  'rise', 'wave', 'notch', 'tip', 'base', 'veins', 'serration', 'asymmetry',
  'blade', 'spread', 'gloss', 'sheen',
])

const specialFoliageFlagKeys = [
  'pinnae', 'divided', 'bifoliate', 'butterfly', 'equalPairs', 'largeUpperPair',
  'lobedPinnae', 'finePinnules', 'alternatePinnules', 'opposite', 'whorled',
  'palmate', 'fan', 'frond', 'scale', 'needle', 'spine', 'blossom', 'flower',
  'fruit', 'cone', 'catkin', 'stipule', 'tendril', 'dripTip', 'doubleSerrate',
]

mkdirSync(outRoot, { recursive: true })
mkdirSync(tempRoot, { recursive: true })

const manifest = {
  generator,
  batch: 'Parti 20 (oval_wave3)',
  family: 'oval/smooth',
  sourceScan: 'tests/vegetation_fixtures/birch_wave1/missing_trees_scan.json (historical, untouched)',
  seeds,
  totalCandidates: candidates.length,
  exportedSpecies: [],
  heldBackSpecies: [],
}

for (const name of candidates) {
  const entry = speciesCatalog.find(s => s.name === name)
  if (!entry) {
    manifest.heldBackSpecies.push({
      species: name,
      reasons: ['not found in speciesCatalog'],
    })
    console.log(`HELD ${name}: not in catalog`)
    continue
  }

  const slug = slugOf(name)
  const r = rules({ species: name, seed: 1 })
  const fp = foliageProfile(r)
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const bl = Object.hasOwn(broadleaves, name) ? broadleaves[name] : null
  const nb = Object.hasOwn(nativeBark, name) ? nativeBark[name] : null

  const inGrowJs = mentionsSpecies(growText, name)
  const inBarkPatternsJs = mentionsSpecies(barkText, name)
  const inMapsJs = mentionsSpecies(mapsText, name)
  const inFoliageJs = mentionsSpecies(foliageText, name)
  const isAlderGroup = /Alder$/i.test(name) || /Alnus/i.test(entry.botanicalName ?? '')
  const isFigGroup = /Fig$/i.test(name) || /Ficus/i.test(entry.botanicalName ?? '')
  const isHornbeamGroup = /Hornbeam$/i.test(name) || /Carpinus/i.test(entry.botanicalName ?? '')

  // Detect any special growth/leaf/bark blockers beyond simple generic oval/smooth
  const blockers = []
  const notes = []

  if (r.shape !== 'oval' || r.barkType !== 'smooth') {
    blockers.push(`unexpected family ${r.shape}/${r.barkType}`)
  }
  if (inGrowJs) blockers.push('species named directly in grow.js')
  if (cw?.spire) blockers.push('crownForm.spire=true')
  if (cw?.tiers) blockers.push(`crownForm.tiers=${cw.tiers}`)
  if (cw?.buttress) blockers.push('crownForm.buttress=true (buttress roots)')
  if (cw?.bole != null) blockers.push(`crownForm.bole=${cw.bole}`)
  if (r.habit !== 'natural') blockers.push(`habit=${r.habit}`)
  if (r.organ !== 'native') blockers.push(`organ=${r.organ}`)
  if (r.arrangement === 'opposite') blockers.push('arrangement=opposite')
  if (r.branchCards && r.branchCards !== 'off') blockers.push(`branchCards=${r.branchCards}`)
  if (inMapsJs) blockers.push('species named directly in maps.js')

  // Bark dispatch verification
  // Note: bark-patterns.js line 180-181:
  //   pattern = nativeBark[species] === type ? species : type
  //   treatment = pattern !== type && broadleaves[pattern] ? nativeFinish[type] : pattern
  if (nb === 'smooth') {
    if (bl) {
      notes.push(`nativeBark='smooth' AND in broadleaves -> bark-patterns.js:181 uses nativeFinish['smooth']`)
    } else {
      blockers.push(`nativeBark='smooth' with species-specific bark-patterns.js branch (not broadleaves)`)
    }
  } else if (nb && nb !== 'smooth') {
    notes.push(`nativeBark='${nb}' != recipe.barkType='smooth' -> falls back to generic case 'smooth'`)
  } else if (inBarkPatternsJs) {
    blockers.push('species named directly in bark-patterns.js outside nativeBark table')
  }

  // Leaf profile verification
  const fpKeys = Object.keys(fp ?? {})
  const extraFlags = specialFoliageFlagKeys.filter(k => fp && fp[k])
  if (extraFlags.length > 0) {
    blockers.push(`special foliage flags: ${extraFlags.join(', ')}`)
  }
  if (fp?.shape && fp.shape !== 'oval' && !['ovate', 'obovate', 'oblong', 'ellipse', 'elm', 'cordate', 'fiddle', 'beech', 'round', 'diamond'].includes(fp.shape)) {
    blockers.push(`unmapped foliage.shape='${fp.shape}'`)
  }
  if (r.margin && !['native', 'serrate', 'spiny', 'wavy', 'lobed', 'smooth'].includes(r.margin)) {
    blockers.push(`non-standard margin='${r.margin}'`)
  }
  if (inFoliageJs) {
    notes.push('species named explicitly in foliage.js (profile table lookup)')
  }
  if (cw && cw.forkStart == null) {
    notes.push('crownForm.forkStart=null -> falls back to grow.js:2305-2325 begin (0.17 default)')
  }
  if (isAlderGroup) notes.push('alder genus (check multi-stem / generic grow.js path)')
  if (isFigGroup) notes.push('fig genus (check aerial/prop roots or special fig handling)')
  if (isHornbeamGroup) notes.push('hornbeam genus (check fluted/smooth bark)')
  if (bl) notes.push(`in broadleaves.js table (${JSON.stringify(bl)})`)
  if (fp?.cup) notes.push(`foliage.cup=${fp.cup}`)
  if (fp?.fold) notes.push(`foliage.fold=${fp.fold}`)
  if (fp?.twist) notes.push(`foliage.twist=${fp.twist}`)
  if (fp?.acuminate) notes.push(`foliage.acuminate=${fp.acuminate}`)
  if (fp?.pointedHeart) notes.push(`foliage.pointedHeart=true`)
  if (fpKeys.length > 0) {
    const unknownKeys = fpKeys.filter(k => !supportedFoliageKeys.has(k) && fp[k] != null && fp[k] !== false && fp[k] !== 0)
    if (unknownKeys.length > 0) {
      notes.push(`additional foliage keys: ${unknownKeys.map(k => `${k}=${JSON.stringify(fp[k])}`).join(', ')}`)
    }
  }

  const verification = {
    species: name,
    botanicalName: entry.botanicalName ?? '',
    slug,
    family: `${r.shape}/${r.barkType}`,
    nonAscii: nonAsciiChars(name),
    inGrowJs,
    inBarkPatternsJs,
    inMapsJs,
    inFoliageJs,
    inBroadleavesTable: !!bl,
    broadleavesEntry: bl,
    nativeBarkEntry: nb,
    margin: r.margin,
    foliageShape: fp?.shape ?? r.shape,
    foliageProfile: fp,
    crownForm: cw
      ? {
          stem: cw.stem,
          widths: cw.widths,
          arch: cw.arch,
          forkStart: cw.forkStart ?? null,
          forkLift: cw.forkLift,
          spire: !!cw.spire,
          tiers: cw.tiers ?? 0,
          lowerDrop: cw.lowerDrop ?? 0,
          buttress: cw.buttress ?? null,
          bole: cw.bole ?? null,
        }
      : null,
    blockers,
    notes,
  }

  if (blockers.length > 0) {
    manifest.heldBackSpecies.push(verification)
    console.log(`HELD ${name} [${r.shape}/${r.barkType}]: ${blockers.join('; ')}`)
    continue
  }

  // Export clean candidate (seed 1, 7, 42)
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })

  const profile = {
    generator,
    ...verification,
    bark: {
      barkType: r.barkType,
      bark: r.bark,
      youngBark: r.youngBark,
      barkTransition: r.barkTransition,
      ridges: r.ridges,
      barkScale: r.barkScale,
      grooveScale: r.grooveScale,
      grooveDepth: r.grooveDepth,
      scars: r.scars,
      lichen: r.lichen,
      weathering: r.weathering,
      roughness: r.roughness,
    },
    recipeDefaults: {
      seed: r.seed,
      height: r.height,
      radius: r.radius,
      bend: r.bend,
      lean: r.lean,
      flare: r.flare,
      start: r.start,
      spread: r.spread,
      lift: r.lift,
      twist: r.twist,
      branches: r.branches,
      forks: r.forks,
      density: r.density,
      leafSize: r.leafSize,
      droop: r.droop,
      irregularity: r.irregularity,
    },
  }
  writeFileSync(join(speciesDir, `${slug}.profile.json`), JSON.stringify(profile, null, 2) + '\n')

  const seedSummaries = {}
  for (const seed of seeds) {
    const tmpOut = join(tempRoot, `${slug}_s${seed}`)
    mkdirSync(tmpOut, { recursive: true })
    execFileSync(
      process.execPath,
      [join(here, 'fixture.mjs'), '--species', name, '--seed', String(seed), '--plain', '--out', tmpOut],
      { stdio: 'pipe' },
    )
    copyFileSync(join(tmpOut, 'recipe.json'), join(speciesDir, `${slug}_seed${seed}.recipe.json`))
    copyFileSync(join(tmpOut, 'summary.json'), join(speciesDir, `${slug}_seed${seed}.summary.json`))
    const sum = JSON.parse(readFileSync(join(tmpOut, 'summary.json'), 'utf8'))
    if (seed === 1) {
      const leafW = sum.maps['leaf.albedo'].width
      const leafH = sum.maps['leaf.albedo'].height
      const barkW = sum.maps['bark.albedo'].width
      const barkH = sum.maps['bark.albedo'].height
      const atlasRef = {
        generator,
        species: name,
        family: `${r.shape}/${r.barkType}`,
        seed: 1,
        resolution: r.resolution,
        margin: r.margin,
        foliageProfile: fp,
        summaryMaps: sum.maps,
        leafAlbedoStats: sampleRgbaStats(join(tmpOut, 'leaf.map.albedo.bin'), leafW, leafH),
        leafAlbedoSha256: sum.buffers['leaf.map.albedo'].sha256,
        leafNormalSha256: sum.buffers['leaf.map.normal'].sha256,
        leafOrmSha256: sum.buffers['leaf.map.orm'].sha256,
      }
      writeFileSync(join(speciesDir, `${slug}_leaf_atlas_ref.json`), JSON.stringify(atlasRef, null, 2) + '\n')

      const barkSample = {
        generator,
        species: name,
        family: `${r.shape}/${r.barkType}`,
        seed: 1,
        barkType: r.barkType,
        nativeBarkEntry: nb,
        inBroadleavesTable: !!bl,
        barkAlbedoStats: sampleRgbaStats(join(tmpOut, 'bark.map.albedo.bin'), barkW, barkH),
        barkNormalStats: sampleRgbaStats(join(tmpOut, 'bark.map.normal.bin'), barkW, barkH),
        barkOrmStats: sampleRgbaStats(join(tmpOut, 'bark.map.orm.bin'), barkW, barkH),
        barkAlbedoSha256: sum.buffers['bark.map.albedo'].sha256,
        barkNormalSha256: sum.buffers['bark.map.normal'].sha256,
        barkOrmSha256: sum.buffers['bark.map.orm'].sha256,
      }
      writeFileSync(join(speciesDir, `${slug}_bark_sample.json`), JSON.stringify(barkSample, null, 2) + '\n')
    }
    seedSummaries[seed] = {
      leaves: sum.leaves,
      barkVertices: sum.geometry.bark.vertices,
      barkTriangles: sum.geometry.bark.triangles,
      leafVertices: sum.geometry.leaf.vertices,
      leafTriangles: sum.geometry.leaf.triangles,
      totalTriangles: sum.geometry.bark.triangles + sum.geometry.leaf.triangles,
      barkBounds: { min: sum.geometry.bark.min, max: sum.geometry.bark.max },
      leafBounds: { min: sum.geometry.leaf.min, max: sum.geometry.leaf.max },
    }
    rmSync(tmpOut, { recursive: true, force: true })
  }

  manifest.exportedSpecies.push({
    species: name,
    botanicalName: entry.botanicalName ?? '',
    slug,
    family: `${r.shape}/${r.barkType}`,
    margin: r.margin,
    foliageShape: fp?.shape ?? r.shape,
    nativeBarkEntry: nb,
    inBroadleavesTable: !!bl,
    forkStart: cw?.forkStart ?? null,
    notes,
    seeds: seedSummaries,
  })
  console.log(
    `EXPORTED ${name} [${r.shape}/${r.barkType}] blade=${fp?.shape ?? r.shape} margin=${r.margin} nb=${nb ?? 'none'} s1=${seedSummaries[1].leaves}/${seedSummaries[1].totalTriangles} s7=${seedSummaries[7].leaves}/${seedSummaries[7].totalTriangles} s42=${seedSummaries[42].leaves}/${seedSummaries[42].totalTriangles}`,
  )
}

rmSync(tempRoot, { recursive: true, force: true })
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(
  `DONE: exported=${manifest.exportedSpecies.length}, heldBack=${manifest.heldBackSpecies.length} -> tests/vegetation_fixtures/oval_wave3/`,
)
