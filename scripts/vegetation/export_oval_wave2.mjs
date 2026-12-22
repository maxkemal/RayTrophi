// Exports v2.20.0 profiles, seed 1/7/42 recipe + summary JSONs, leaf atlas
// reference metadata, and deviation notes for oval_wave2: 4 clean oval/furrowed
// and 4 clean oval/smooth species (excluding prior 4 oval pilots and willows).
// Does not touch C++, .inl, UI, catalog, or core files.
// Usage: node scripts/vegetation/export_oval_wave2.mjs
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'oval_wave2')
const tempRoot = join(fixtures, 'local', 'oval_wave2_tmp')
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
const wave2Species = [
  // oval/furrowed (4 clean, excluding American Basswood & Siberian Elm)
  'Sawtooth Oak',
  'Fiddle-leaf Fig',
  'Balsam Poplar',
  'Wych Elm',
  // oval/smooth (4 clean, excluding Japanese Beech & American Beech)
  'English Holly',
  'Red Alder',
  'American Hornbeam',
  'Sacred Fig',
]
const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')

mkdirSync(outRoot, { recursive: true })
mkdirSync(tempRoot, { recursive: true })

const manifest = {
  generator,
  batch: 'Parti 12 (oval_wave2)',
  families: ['oval/furrowed', 'oval/smooth'],
  excludes: [
    'American Basswood (prior pilot)',
    'Siberian Elm (prior pilot)',
    'Japanese Beech (prior pilot)',
    'American Beech (prior pilot)',
    'Weeping Willow / Grey Willow (excluded)',
  ],
  seeds,
  species: [],
}

for (const name of wave2Species) {
  const slug = slugOf(name)
  const r = rules({ species: name, seed: 1 })
  const fp = foliageProfile(r)
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const growCustom = growText.includes(`'${name}'`) || growText.includes(`"${name}"`)
  const family = `${r.shape}/${r.barkType}`
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })

  const deviations = []
  if (cw && cw.forkStart == null) deviations.push('crownForm.forkStart is null (needs broadleaf fallback, not 0.0)')
  if (r.margin !== 'native') deviations.push(`margin=${r.margin}`)
  if (r.barkType === 'smooth') deviations.push('requires barkType=smooth')
  if (r.leafCurl || r.leafFold || r.leafTwist || r.leafCup) {
    deviations.push(`leafDeform(curl=${r.leafCurl},fold=${r.leafFold},twist=${r.leafTwist},cup=${r.leafCup})`)
  }
  if (r.surfaceRoots > 0) deviations.push(`surfaceRoots=${r.surfaceRoots}`)
  if (r.barkTransition !== 1) deviations.push(`barkTransition=${r.barkTransition}`)

  const profile = {
    generator,
    species: name,
    botanicalName: speciesCatalog.find(s => s.name === name)?.botanicalName ?? '',
    slug,
    family,
    shape: r.shape,
    barkType: r.barkType,
    eligibility: {
      spire: !!cw?.spire,
      tiers: cw?.tiers ?? 0,
      habit: r.habit,
      organ: r.organ,
      arrangement: r.arrangement,
      branchCards: r.branchCards,
      detail: r.detail,
      leafForm: r.leafForm,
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
          forkLift: cw.forkLift,
          spire: !!cw.spire,
          tiers: cw.tiers ?? 0,
          lowerDrop: cw.lowerDrop ?? 0,
        }
      : null,
    ovalLeaf: {
      width: fp.width ?? null,
      depth: fp.depth ?? null,
      ribs: fp.ribs ?? null,
      teeth: fp.teeth ?? null,
      bend: fp.bend ?? null,
      petiole: fp.petiole ?? null,
      margin: r.margin,
      toothDepth: r.toothDepth,
      venation: r.venation,
      veins: r.veins,
      leafCurl: r.leafCurl,
      leafFold: r.leafFold,
      leafTwist: r.leafTwist,
      leafCup: r.leafCup,
      leaf: r.leaf,
      tips: r.tips,
      underside: r.underside,
      undersideMix: r.undersideMix,
      leafRoughness: r.leafRoughness,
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
    execFileSync(
      process.execPath,
      [join(here, 'fixture.mjs'), '--species', name, '--seed', String(seed), '--plain', '--out', tmpOut],
      { stdio: 'pipe' },
    )
    copyFileSync(join(tmpOut, 'recipe.json'), join(speciesDir, `${slug}_seed${seed}.recipe.json`))
    copyFileSync(join(tmpOut, 'summary.json'), join(speciesDir, `${slug}_seed${seed}.summary.json`))
    const sum = JSON.parse(readFileSync(join(tmpOut, 'summary.json'), 'utf8'))
    if (seed === 1) {
      const atlasRef = {
        generator,
        species: name,
        family,
        seed: 1,
        resolution: r.resolution,
        margin: r.margin,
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
    family,
    margin: r.margin,
    width: fp.width ?? null,
    height: r.height,
    deviations,
    seeds: seedSummaries,
  })
  console.log(
    `EXPORTED ${name} (${family}): m=${r.margin}, w=${fp.width}, s1=${seedSummaries[1].leaves}/${seedSummaries[1].totalTriangles}, dev=${deviations.length}`,
  )
}

rmSync(tempRoot, { recursive: true, force: true })
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.species.length} oval_wave2 species exported to tests/vegetation_fixtures/oval_wave2/`)
