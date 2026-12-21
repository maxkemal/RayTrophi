// Exports upstream profile JSON and seed 1/7/42 summary JSON fixtures for
// pine/plate candidates that have no spire, branchlet, tipSpray, or special grow branch.
// Does not touch C++, .inl, or catalog files.
// Usage: node scripts/vegetation/export_pine_candidates.mjs
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'pine_candidates')
const tempRoot = join(fixtures, 'local', 'pine_candidates_tmp')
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
const specialGrow = new Set(['Deodar Cedar', 'Mexican Weeping Pine', 'Swiss Stone Pine'])

const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')

const eligible = speciesCatalog
  .filter(x => x.isTree && x.name !== 'Scots Pine' && x.name !== 'Aleppo Pine')
  .map(x => x.name)
  .filter(name => {
    const r = rules({ species: name })
    if (r.shape !== 'pine' || r.barkType !== 'plate') return false
    const fp = foliageProfile(r)
    const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
    if (cw?.spire) return false
    if (fp.branchlet) return false
    if (fp.tipSpray) return false
    if (specialGrow.has(name)) return false
    return true
  })
  .sort((a, b) => a.localeCompare(b, 'en'))

mkdirSync(outRoot, { recursive: true })
mkdirSync(tempRoot, { recursive: true })

const manifest = {
  generator,
  excludes: ['Scots Pine (anchor)', 'Aleppo Pine (already tested separately)'],
  seeds,
  candidates: [],
}

for (const name of eligible) {
  const slug = slugOf(name)
  const r = rules({ species: name })
  const fp = foliageProfile(r)
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const hls = r.height * r.leafSize * 0.151
  const clamped113 = fp.pine.length >= 1.13 && hls > 1.13
  const bent = fp.pine.needle >= 0.07
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })

  const profile = {
    generator,
    species: name,
    botanicalName: speciesCatalog.find(s => s.name === name)?.botanicalName ?? '',
    slug,
    shape: r.shape,
    barkType: r.barkType,
    eligibility: {
      spire: false,
      branchlet: false,
      tipSpray: false,
      specialGrowBranch: false,
      hasTiers: (cw?.tiers ?? 0) > 0,
      tiers: cw?.tiers ?? 0,
      bent,
      clamped113,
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
    pineShoot: {
      needle: fp.pine.needle,
      needleMm: Math.round(fp.pine.needle * 1000),
      length: fp.pine.length,
      scale: fp.pine.scale,
      aspect: fp.pine.aspect,
      weep: fp.pine.weep,
      width: fp.width,
      widthTimesAspect: fp.width * fp.pine.aspect,
      rise: fp.rise,
      pairs: fp.pairs,
      tuft: fp.tuft,
      bent,
      clamped113,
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
    tierGroup: (cw?.tiers ?? 0) > 0 ? 'tiered' : 'tierless',
    tiers: cw?.tiers ?? 0,
    needleMm: Math.round(fp.pine.needle * 1000),
    bent,
    clamped113,
    seeds: seedSummaries,
  })
  console.log(`EXPORTED ${name} (${slug}): tiers=${cw?.tiers ?? 0}, needle=${Math.round(fp.pine.needle * 1000)}mm, bent=${bent}, clamped=${clamped113}`)
}

rmSync(tempRoot, { recursive: true, force: true })
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.candidates.length} candidates exported to tests/vegetation_fixtures/pine_candidates/`)
