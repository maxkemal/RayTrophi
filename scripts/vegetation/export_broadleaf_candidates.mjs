// Exports upstream profile JSON and seed 1/7/42 recipe + summary JSON fixtures
// for oak/furrowed (5) and lance/reticulate (3) candidates (the remaining two
// families that share bark/leaf generators with English Oak and Weeping Willow).
// Does not touch C++, .inl, or catalog files.
// Usage: node scripts/vegetation/export_broadleaf_candidates.mjs
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'broadleaf_candidates')
const tempRoot = join(fixtures, 'local', 'broadleaf_candidates_tmp')
const threeUrl = pathToFileURL(join(upstream, 'three') + '/').href

registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true }
    if (specifier.startsWith('three/addons/'))
      return { url: threeUrl + 'examples/jsm/' + specifier.slice('three/addons/'.length), shortCircuit: true }
    return next(specifier, context)
  },
})

const src = pathToFileURL(join(upstream, 'ptt', 'src') + '/').href
const { speciesCatalog } = await import(src + 'catalog.js')
const { rules } = await import(src + 'rules.js')
const { foliageProfile } = await import(src + 'foliage.js')
const { woodlandCrowns } = await import(src + 'plants/woodlands.js')

const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const seeds = [1, 7, 42]
const targetFamilies = new Set(['oak/furrowed', 'lance/reticulate'])
const anchors = new Set(['English Oak', 'Weeping Willow'])

const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')

const candidates = speciesCatalog
  .filter(x => x.isTree && !anchors.has(x.name))
  .map(x => x.name)
  .filter(name => {
    const r = rules({ species: name })
    return targetFamilies.has(`${r.shape}/${r.barkType}`)
  })
  .sort((a, b) => a.localeCompare(b, 'en'))

mkdirSync(outRoot, { recursive: true })
mkdirSync(tempRoot, { recursive: true })

const manifest = {
  generator,
  families: ['oak/furrowed', 'lance/reticulate'],
  excludes: ['English Oak (anchor)', 'Weeping Willow (anchor)'],
  seeds,
  candidates: [],
}

for (const name of candidates) {
  const slug = slugOf(name)
  const r = rules({ species: name })
  const fp = foliageProfile(r)
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const family = `${r.shape}/${r.barkType}`
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })

  const profile = {
    generator,
    species: name,
    botanicalName: speciesCatalog.find(s => s.name === name)?.botanicalName ?? '',
    slug,
    family,
    shape: r.shape,
    barkType: r.barkType,
    growthForm: r.shape === 'oak' ? 'spreading' : 'weeping',
    eligibility: {
      spire: !!cw?.spire,
      hasTiers: (cw?.tiers ?? 0) > 0,
      tiers: cw?.tiers ?? 0,
      hasCrownForm: !!cw,
      habit: r.habit,
      organ: r.organ,
      branchCards: r.branchCards,
      detail: r.detail,
      leafForm: r.leafForm,
    },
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
    leafProfile: {
      width: fp.width ?? null,
      depth: fp.depth ?? null,
      lobes: fp.lobes ?? null,
      ribs: fp.ribs ?? null,
      teeth: fp.teeth ?? null,
      bend: fp.bend ?? null,
      petiole: fp.petiole ?? null,
      margin: r.margin,
      toothDepth: r.toothDepth,
      underside: r.underside,
      undersideMix: r.undersideMix,
      leafCurl: r.leafCurl,
      leafFold: r.leafFold,
      leafTwist: r.leafTwist,
      leafCup: r.leafCup,
      veins: r.veins,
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
      grainLean: r.grainLean,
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
      leaf: r.leaf,
      tips: r.tips,
      spots: r.spots,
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

  manifest.candidates.push({
    species: name,
    slug,
    family,
    spire: !!cw?.spire,
    tiers: cw?.tiers ?? 0,
    seeds: seedSummaries,
  })
  console.log(`EXPORTED ${name} (${family}): spire=${!!cw?.spire}, tiers=${cw?.tiers ?? 0}, s1=${seedSummaries[1].leaves}/${seedSummaries[1].totalTriangles}`)
}

rmSync(tempRoot, { recursive: true, force: true })
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.candidates.length} candidates exported to tests/vegetation_fixtures/broadleaf_candidates/`)
