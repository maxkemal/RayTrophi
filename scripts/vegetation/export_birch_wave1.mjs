// Exports v2.20.0 reference fixtures for Parti 19 (birch_wave1):
//   Silver Birch (Betula pendula), Paper Birch, Downy Birch, River Birch,
//   Gray Birch, Erman\u2019s Birch, Heart-leaved Paper Birch.
// Also scans all unique speciesCatalog.isTree entries (706) against the live
// C++ treeProfiles[] list (66) and writes missing_trees_scan.json (640).
// Does not touch Ptt*, UI, catalog, generated .inl, or existing tests.
// Usage: node scripts/vegetation/export_birch_wave1.mjs
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const repo = join(here, '..', '..')
const fixtures = join(repo, 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'birch_wave1')
const tempRoot = join(fixtures, 'local', 'birch_wave1_tmp')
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

const growText = readFileSync(join(srcDir, 'grow.js'), 'utf8')
const barkText = readFileSync(join(srcDir, 'bark-patterns.js'), 'utf8')
const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const seeds = [1, 7, 42]

const birchWave1Species = [
  'Silver Birch',
  'Paper Birch',
  'Downy Birch',
  'River Birch',
  'Gray Birch',
  'Erman\u2019s Birch',
  'Heart-leaved Paper Birch',
]

// Extract nativeBark mapping from bark-patterns.js (lines ~16-95)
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

// Extract live tree species names from C++ headers (read-only)
function parseLiveTreeSpecies() {
  const vegDir = join(repo, 'RayTrophiStudio', 'source', 'src', 'Vegetation')
  const names = new Set()
  const files = ['TreeProfiles.h', 'PttBroadleafProfiles.inl', 'PttPineCandidates.inl']
  for (const file of files) {
    const text = readFileSync(join(vegDir, file), 'utf8')
    const re = /\{\s*"([^"]+)"\s*,\s*GrowthForm::/g
    let match
    while ((match = re.exec(text)) !== null) {
      // MSVC source literals encode non-ASCII species names as UTF-8 bytes.
      names.add(match[1].replace(/(?:\\x[0-9a-f]{2})+/gi, bytes =>
        Buffer.from(bytes.replaceAll('\\x', ''), 'hex').toString('utf8')))
    }
  }
  return names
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

const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')

const upstreamRefs = {
  growFlags: 'ptt/src/grow.js:689,721-725 (mountainBirch, silverBirch, paperBirch, riverBirch, himalayan, birch)',
  growMultiStem: 'ptt/src/grow.js:984,1013-1036 (birch/mountainBirch share root collar, 2 extra leaders -> 3 stems total)',
  growCrownProfile: 'ptt/src/grow.js:2121,2127-2128,2165 (silverBirch vs birch vs riverBirch 0.76x profile)',
  growRiseAndLean: 'ptt/src/grow.js:2216-2217,2232-2233,2251 (silverBirch arch=0.13+0.16*(1-u)*droop)',
  growForkAndShoot: 'ptt/src/grow.js:2356-2361,2486-2495,2523-2526 (silverBirch 8-seg weeping shoot vs birch 3-seg)',
  barkPriority: 'ptt/src/bark-patterns.js:60-64,180,328-367 (no generic case paper; only nativeBark species dispatch)',
  foliageDefaults: 'ptt/src/foliage.js:97,147,157,175-177,317-321',
  forkStartBeginTable: 'ptt/src/grow.js:2305-2325 (0.17 default for birches)',
}

mkdirSync(outRoot, { recursive: true })
mkdirSync(tempRoot, { recursive: true })

const manifest = {
  generator,
  batch: 'Parti 19 (birch_wave1)',
  seeds,
  upstreamRefs,
  species: [],
  missingCatalogEntries: [],
}

for (const name of birchWave1Species) {
  const entry = speciesCatalog.find(s => s.name === name)
  if (!entry) {
    manifest.missingCatalogEntries.push({ name, nonAscii: nonAsciiChars(name) })
    console.log(`WARNING: not found in speciesCatalog: ${JSON.stringify(name)}`)
    continue
  }
  const slug = slugOf(name)
  const r = rules({ species: name, seed: 1 })
  const fp = foliageProfile(r)
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const growCustom = growText.includes(`'${name}'`) || growText.includes(`"${name}"`)
  const nb = Object.hasOwn(nativeBark, name) ? nativeBark[name] : null
  const barkDispatchesSpeciesCase = nb === r.barkType
  const barkHasGenericCase = r.barkType !== 'paper' && !['scroll'].includes(r.barkType)
  const unicode = nonAsciiChars(name)
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })

  // Exact grow.js branch classification
  const isSilverBirchPath = name === 'Silver Birch'
  const isMultiStemBirchPath = name === 'Paper Birch' || name === 'River Birch' || name === 'Himalayan Birch'
  const isMountainBirchPath = name === 'Mountain Birch'
  const growPath = isSilverBirchPath
    ? 'silverBirch (single trunk, weeping 8-seg shoots)'
    : isMultiStemBirchPath
      ? 'birch (3-stem clump, riverBirch/himalayan special side offsets)'
      : isMountainBirchPath
        ? 'mountainBirch (3-stem clump, stemHeight=0.61, wind-leaned)'
        : 'generic broadleaf (no species-specific branch in grow.js)'

  const deviations = []
  if (unicode.length > 0) {
    deviations.push(`non-ASCII name: ${unicode.map(u => `${u.codePoint} '${u.char}' at index ${u.index}`).join(', ')}`)
  }
  if (r.barkType === 'paper' && !barkDispatchesSpeciesCase) {
    deviations.push(
      `bark-patterns.js has NO generic case 'paper'; nativeBark['${name}']=${JSON.stringify(nb)} != 'paper' -> falls through with NO structure relief/stain!`,
    )
  } else if (nb && nb !== r.barkType) {
    deviations.push(`nativeBark['${name}']='${nb}' differs from rules.barkType='${r.barkType}'`)
  }
  if (isSilverBirchPath) {
    deviations.push('silverBirch path: custom profile/rise/arch/forkDir.y, 0.68x shoot step, weeping 8-seg shoot (curve=0.21)')
  }
  if (isMultiStemBirchPath) {
    deviations.push(
      `birch multi-stem clump (3 leaders sharing root collar, grow.js:1013-1036)${name === 'River Birch' ? '; riverBirch profile *= 0.76, branchHeight=0.04' : '; paperBirch shoot droop *= 0.31*v'}`,
    )
  }
  if (cw && cw.forkStart == null) {
    deviations.push('crownForm.forkStart is null -> falls back to grow.js:2305-2325 begin (0.17 default)')
  }

  const profile = {
    generator,
    species: name,
    botanicalName: entry.botanicalName ?? '',
    isTree: !!entry.isTree,
    slug,
    nonAscii: unicode,
    family: `${r.shape}/${r.barkType}`,
    shape: r.shape,
    barkType: r.barkType,
    growPath,
    specialGrowth: {
      isSilverBirchPath,
      isMultiStemBirchPath,
      isMountainBirchPath,
      growCustom,
      spire: !!cw?.spire,
      tiers: cw?.tiers ?? 0,
      habit: r.habit,
      organ: r.organ,
      arrangement: r.arrangement,
      branchCards: r.branchCards,
    },
    barkDispatch: {
      recipeBarkType: r.barkType,
      nativeBarkEntry: nb,
      dispatchesSpeciesCase: barkDispatchesSpeciesCase,
      hasGenericPaperCaseInUpstream: false,
      bandsEnabledInGrowJs: r.barkType === 'paper' || r.barkType === 'ringed',
      note: barkDispatchesSpeciesCase
        ? `Matches bark-patterns.js:328-367 case '${name}'`
        : `No generic case 'paper' in bark-patterns.js; falls through default return at line 521`,
    },
    crownForm: cw
      ? {
          stem: cw.stem,
          widths: cw.widths,
          arch: cw.arch,
          forkStart: cw.forkStart ?? null,
          forkStartFallbackPerGrowJs: 0.17,
          forkLift: cw.forkLift,
          spire: !!cw.spire,
          tiers: cw.tiers ?? 0,
          lowerDrop: cw.lowerDrop ?? 0,
          buttress: cw.buttress ?? null,
          bole: cw.bole ?? null,
        }
      : null,
    foliage: {
      shape: r.shape,
      margin: r.margin,
      resolution: r.resolution,
      leafSize: r.leafSize,
      droop: r.droop,
      density: r.density,
      profile: fp,
    },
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
    deviations,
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
        dispatchesSpeciesCase: barkDispatchesSpeciesCase,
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

  manifest.species.push({
    species: name,
    botanicalName: entry.botanicalName ?? '',
    slug,
    family: `${r.shape}/${r.barkType}`,
    nonAscii: unicode,
    growPath,
    nativeBarkEntry: nb,
    barkDispatchesSpeciesCase,
    droop: r.droop,
    deviations,
    seeds: seedSummaries,
  })
  console.log(
    `EXPORTED ${name} [${r.shape}/${r.barkType}] nativeBark=${nb ?? 'none'} droop=${r.droop} s1=${seedSummaries[1].leaves}/${seedSummaries[1].totalTriangles} s7=${seedSummaries[7].leaves}/${seedSummaries[7].totalTriangles} s42=${seedSummaries[42].leaves}/${seedSummaries[42].totalTriangles}`,
  )
}

// Scan all 706 unique speciesCatalog.isTree vs 66 live TreeProfiles
const liveTrees = parseLiveTreeSpecies()
const uniqueTrees = new Map()
for (const s of speciesCatalog) {
  if (!s.isTree) continue
  if (!uniqueTrees.has(s.name)) uniqueTrees.set(s.name, s)
}

const liveIntersection = []
const missingEntries = []
for (const [name, s] of uniqueTrees) {
  if (liveTrees.has(name)) liveIntersection.push(name)
  else missingEntries.push({ name, botanicalName: s.botanicalName ?? '' })
}

const familyStats = {}
const cleanByFamily = {}
const currentSupportedFamilies = new Set([
  'pine/plate',
  'pine/furrowed',
  'oak/furrowed',
  'lance/reticulate',
  'oval/furrowed',
  'oval/smooth',
  'compound/furrowed',
  'compound/plate',
  'needle/scaly',
])

for (const item of missingEntries) {
  const r = rules({ species: item.name, seed: 1 })
  const cw = Object.hasOwn(woodlandCrowns, item.name) ? woodlandCrowns[item.name] : null
  const fam = `${r.shape}/${r.barkType}`
  const flags = []
  if (growText.includes(`'${item.name}'`) || growText.includes(`"${item.name}"`)) flags.push('growCustom')
  if (cw?.spire) flags.push('spire')
  if (cw?.tiers) flags.push('tiers')
  if (r.habit !== 'natural') flags.push(`habit:${r.habit}`)
  if (r.organ !== 'native') flags.push(`organ:${r.organ}`)
  if (r.arrangement === 'opposite') flags.push('opposite')
  if (r.branchCards && r.branchCards !== 'off') flags.push(`cards:${r.branchCards}`)
  if (nonAsciiChars(item.name).length > 0) flags.push('nonAscii')
  const isClean = flags.length === 0
  if (!familyStats[fam]) {
    familyStats[fam] = {
      family: fam,
      total: 0,
      clean: 0,
      growCustom: 0,
      spire: 0,
      tiers: 0,
      nonNaturalHabit: 0,
      nonNativeOrgan: 0,
      opposite: 0,
      cards: 0,
      nonAscii: 0,
      supportedShapeBarkInCurrentGenerators: currentSupportedFamilies.has(fam),
    }
  }
  const st = familyStats[fam]
  st.total++
  if (isClean) {
    st.clean++
    if (!cleanByFamily[fam]) cleanByFamily[fam] = []
    cleanByFamily[fam].push(item.name)
  }
  if (flags.includes('growCustom')) st.growCustom++
  if (flags.includes('spire')) st.spire++
  if (flags.includes('tiers')) st.tiers++
  if (r.habit !== 'natural') st.nonNaturalHabit++
  if (r.organ !== 'native') st.nonNativeOrgan++
  if (r.arrangement === 'opposite') st.opposite++
  if (r.branchCards && r.branchCards !== 'off') st.cards++
  if (nonAsciiChars(item.name).length > 0) st.nonAscii++
}

const sortedFamilies = Object.values(familyStats).sort((a, b) => b.total - a.total || a.family.localeCompare(b.family))
const scan = {
  generator,
  totalUniqueIsTree: uniqueTrees.size,
  liveTreeProfilesParsed: liveTrees.size,
  liveIntersectionCount: liveIntersection.length,
  missingCount: missingEntries.length,
  liveNotInIsTree: [...liveTrees].filter(n => !uniqueTrees.has(n)).sort(),
  families: sortedFamilies,
  readyCleanWithCurrentGenerators: Object.fromEntries(
    sortedFamilies
      .filter(f => f.supportedShapeBarkInCurrentGenerators && f.clean > 0)
      .map(f => [f.family, cleanByFamily[f.family].sort()]),
  ),
}
writeFileSync(join(outRoot, 'missing_trees_scan.json'), JSON.stringify(scan, null, 2) + '\n')

rmSync(tempRoot, { recursive: true, force: true })
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(
  `SCAN: uniqueIsTree=${scan.totalUniqueIsTree}, live=${scan.liveIntersectionCount}, missing=${scan.missingCount}, liveNotInIsTree=${JSON.stringify(scan.liveNotInIsTree)}`,
)
console.log(`DONE: ${manifest.species.length} birch_wave1 species exported to tests/vegetation_fixtures/birch_wave1/`)
