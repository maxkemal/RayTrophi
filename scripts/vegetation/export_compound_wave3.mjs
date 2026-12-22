// Exports v2.20.0 profiles, compound-leaflet metadata, and seed 1/7/42
// recipe + summary JSONs for 6 clean remaining compound/furrowed and
// compound/plate candidates using standard leaflet / broadleafSpray paths:
//   compound/plate:    Honey Locust, Magonia pubescens, Crabwood
//   compound/furrowed: Tamarind, Schinopsis brasiliensis, Mockernut Hickory
// Excludes all 8 prior compound exports (Carob, Neem, Chinese Pistache,
// African Blackwood, Mopane, Sweet Thorn, Indian Rosewood, Wild Plum) as well
// as species requiring special habit, organ, opposite arrangement, growCustom,
// non-ASCII names, pinnae/divided, bifoliate, butterfly, equalPairs,
// largeUpperPair, lobedPinnae, finePinnules, or alternatePinnules.
// Does not touch Ptt*, UI, catalog, or core files.
// Usage: node scripts/vegetation/export_compound_wave3.mjs
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'compound_wave3')
const tempRoot = join(fixtures, 'local', 'compound_wave3_tmp')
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
const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const seeds = [1, 7, 42]
const wave3Species = [
  'Honey Locust',
  'Magonia pubescens',
  'Crabwood',
  'Tamarind',
  'Schinopsis brasiliensis',
  'Mockernut Hickory',
]
const excludedPrior = [
  'Carob',
  'Neem',
  'Chinese Pistache',
  'African Blackwood',
  'Mopane',
  'Sweet Thorn',
  'Indian Rosewood',
  'Wild Plum',
]
const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')

const upstreamRefs = {
  compoundDefaults: 'ptt/src/foliage.js:394-397 (pairs ??= 6, terminal ??= true)',
  broadleafSpray: 'ptt/src/foliage.js:428-515',
  atlasDispatch: 'ptt/src/maps.js:874-882 (shape === compound -> leaflet())',
  defaultCardWidth: 'ptt/src/grow.js:1105 (compound: 0.41)',
  forkStartBeginTable: 'ptt/src/grow.js:2305-2325 (0.61 emergent, 0.5 umbrella/willow/baobab/poinciana/blackPine, 0.35 oak/gum/olive/banyan, 0.17 default)',
}

mkdirSync(outRoot, { recursive: true })
mkdirSync(tempRoot, { recursive: true })

const manifest = {
  generator,
  batch: 'Parti 15 (compound_wave3)',
  families: ['compound/plate', 'compound/furrowed'],
  excludesPrior: excludedPrior,
  seeds,
  upstreamRefs,
  species: [],
}

for (const name of wave3Species) {
  const slug = slugOf(name)
  const r = rules({ species: name, seed: 1 })
  const fp = foliageProfile(r)
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const growCustom = growText.includes(`'${name}'`) || growText.includes(`"${name}"`)
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })

  const deviations = []
  if (cw && cw.forkStart == null) {
    deviations.push('crownForm.forkStart is null -> falls back to grow.js:2305-2325 begin (0.17 default)')
  }
  if (fp.terminal === false) deviations.push('terminal=false (even-pinnate)')
  if (fp.slender) deviations.push(`slender=${fp.slender}`)
  if (fp.tooth) deviations.push(`tooth=${fp.tooth}`)
  if (fp.terminalWidth) deviations.push(`terminalWidth=${fp.terminalWidth}`)

  const profile = {
    generator,
    species: name,
    botanicalName: speciesCatalog.find(s => s.name === name)?.botanicalName ?? '',
    slug,
    family: `${r.shape}/${r.barkType}`,
    shape: r.shape,
    barkType: r.barkType,
    eligibility: {
      spire: !!cw?.spire,
      tiers: cw?.tiers ?? 0,
      pinnae: r.pinnae ?? 0,
      foliagePinnae: !!fp.pinnae,
      foliageDivided: !!fp.divided,
      bifoliate: !!fp.bifoliate,
      butterfly: !!fp.butterfly,
      equalPairs: !!fp.equalPairs,
      largeUpperPair: !!fp.largeUpperPair,
      lobedPinnae: !!fp.lobedPinnae,
      finePinnules: !!fp.finePinnules,
      alternatePinnules: !!fp.alternatePinnules,
      habit: r.habit,
      organ: r.organ,
      arrangement: r.arrangement,
      branchCards: r.branchCards,
      hasCrownForm: !!cw,
      growCustom,
      asciiName: !/[^ -~]/.test(name),
    },
    deviations,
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
        }
      : null,
    compoundLeaf: {
      pairs: fp.pairs ?? null,
      terminal: fp.terminal ?? null,
      width: fp.width ?? null,
      slender: fp.slender ?? null,
      tooth: fp.tooth ?? null,
      terminalWidth: fp.terminalWidth ?? null,
      margin: r.margin,
      resolution: r.resolution,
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
    },
  }
  writeFileSync(join(speciesDir, `${slug}.profile.json`), JSON.stringify(profile, null, 2) + '\n')

  const seedSummaries = {}
  for (const seed of seeds) {
    const tmpOut = join(tempRoot, `${slug}_s${seed}`)
    mkdirSync(tmpOut, { recursive: true })
    const fixtureArgs = [
      join(here, 'fixture.mjs'),
      '--species', name,
      '--seed', String(seed),
      '--plain',
      '--out', tmpOut,
    ]
    execFileSync(process.execPath, fixtureArgs, { stdio: 'pipe' })
    copyFileSync(join(tmpOut, 'recipe.json'), join(speciesDir, `${slug}_seed${seed}.recipe.json`))
    copyFileSync(join(tmpOut, 'summary.json'), join(speciesDir, `${slug}_seed${seed}.summary.json`))
    const sum = JSON.parse(readFileSync(join(tmpOut, 'summary.json'), 'utf8'))
    if (seed === 1) {
      const atlasRef = {
        generator,
        species: name,
        family: `${r.shape}/${r.barkType}`,
        seed: 1,
        resolution: r.resolution,
        pairs: fp.pairs ?? null,
        terminal: fp.terminal ?? null,
        width: fp.width ?? null,
        summaryMaps: sum.maps ?? null,
      }
      writeFileSync(join(speciesDir, `${slug}_leaf_atlas_ref.json`), JSON.stringify(atlasRef, null, 2) + '\n')
    }
    seedSummaries[seed] = {
      leaves: sum.leaves,
      barkVertices: sum.geometry.bark.vertices,
      barkTriangles: sum.geometry.bark.triangles,
      leafVertices: sum.geometry.leaf.vertices,
      leafTriangles: sum.geometry.leaf.triangles,
      totalTriangles: sum.geometry.bark.triangles + sum.geometry.leaf.triangles,
    }
    rmSync(tmpOut, { recursive: true, force: true })
  }

  manifest.species.push({
    species: name,
    slug,
    family: `${r.shape}/${r.barkType}`,
    pairs: fp.pairs ?? null,
    terminal: fp.terminal ?? null,
    width: fp.width ?? null,
    deviations,
    seeds: seedSummaries,
  })
  console.log(
    `EXPORTED ${name} [${r.shape}/${r.barkType}]: pairs=${fp.pairs}, term=${fp.terminal}, s1=${seedSummaries[1].leaves}/${seedSummaries[1].totalTriangles}, s7=${seedSummaries[7].leaves}/${seedSummaries[7].totalTriangles}, s42=${seedSummaries[42].leaves}/${seedSummaries[42].totalTriangles}`,
  )
}

rmSync(tempRoot, { recursive: true, force: true })
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.species.length} compound_wave3 species exported to tests/vegetation_fixtures/compound_wave3/`)
