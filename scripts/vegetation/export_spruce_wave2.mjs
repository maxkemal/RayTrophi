// Exports v2.20.0 profiles, spruceShoot parameters, species-specific bark
// pattern citation (bark-patterns.js:401-424), and seed 1/7/42 recipe +
// geometry summary JSONs for the 5 remaining spruce species requested in
// Parti 16:
//   West Himalayan Spruce, Red Spruce, Engelmann Spruce,
//   Serbian Spruce, Oriental Spruce.
// Excludes Sitka Spruce and White Spruce (already exported in remaining_candidates/).
// Does not touch Ptt*, UI, catalog, or core files.
// Usage: node scripts/vegetation/export_spruce_wave2.mjs
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'spruce_wave2')
const tempRoot = join(fixtures, 'local', 'spruce_wave2_tmp')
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
const { spruceProfile } = await import(src + 'spruce.js')
const { woodlandCrowns } = await import(src + 'plants/woodlands.js')

const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const seeds = [1, 7, 42]
const wave2Spruces = [
  'West Himalayan Spruce',
  'Red Spruce',
  'Engelmann Spruce',
  'Serbian Spruce',
  'Oriental Spruce',
]
const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')

const upstreamRefs = {
  spruceProfile: 'ptt/src/spruce.js:8-25',
  spruceShoot: 'ptt/src/spruce.js:33-140',
  barkPatternPrimary: 'ptt/src/bark-patterns.js:401-424 (species-specific overlapping-scale case; horizontal=false for all spruces)',
  barkPatternFallbackNote: 'ptt/src/bark-patterns.js:501-508 is generic scaly fallback and is NOT reached for named spruces (diverged on Sitka/White)',
  forkStartBeginTable: 'ptt/src/grow.js:2305-2325 (0.61 emergent, 0.5 umbrella/willow/baobab/poinciana/blackPine, 0.35 oak/gum/olive/banyan, 0.17 default)',
}

mkdirSync(outRoot, { recursive: true })
mkdirSync(tempRoot, { recursive: true })

const manifest = {
  generator,
  batch: 'Parti 16 (spruce_wave2)',
  excludesPrior: ['Sitka Spruce', 'White Spruce'],
  seeds,
  upstreamRefs,
  species: [],
}

for (const name of wave2Spruces) {
  const slug = slugOf(name)
  const r = rules({ species: name, seed: 1 })
  const fp = foliageProfile(r)
  const sp = spruceProfile(name) ?? null
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })

  const flags = []
  if (sp?.max <= 8) flags.push('shortNeedles (max<=8mm -> frequency=0.95, denser sites)')
  if (sp?.max >= 24) flags.push('thickNeedles (max>=24mm -> fewer secondary forks)')
  if (sp?.max > 30) flags.push('longNeedles (max>30mm -> aspect=0.96)')
  if (cw && cw.forkStart == null) flags.push('crownForm.forkStart=null -> default 0.17')

  const profile = {
    generator,
    species: name,
    botanicalName: speciesCatalog.find(s => s.name === name)?.botanicalName ?? '',
    slug,
    family: `${r.shape}/${r.barkType}`,
    shape: r.shape,
    barkType: r.barkType,
    barkPatternSource: 'ptt/src/bark-patterns.js:401-424',
    barkPatternHorizontal: false,
    flags,
    spruceProfile: sp,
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
    foliage: {
      shape: fp.shape,
      pairs: fp.pairs ?? null,
      tuft: fp.tuft ?? null,
      width: fp.width ?? null,
      rise: fp.rise ?? null,
      bend: fp.bend ?? null,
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
        family: `${r.shape}/${r.barkType}`,
        seed: 1,
        resolution: r.resolution,
        spruceProfile: sp,
        barkPatternSource: 'ptt/src/bark-patterns.js:401-424',
        summaryMaps: sum.maps ?? null,
      }
      writeFileSync(join(speciesDir, `${slug}_atlas_ref.json`), JSON.stringify(atlasRef, null, 2) + '\n')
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
    spruceProfile: sp,
    barkPatternSource: 'ptt/src/bark-patterns.js:401-424',
    flags,
    seeds: seedSummaries,
  })
  console.log(
    `EXPORTED ${name}: needle=${sp.min}-${sp.max}mm len=${sp.length} aspect=${sp.aspect}, s1=${seedSummaries[1].leaves}/${seedSummaries[1].totalTriangles}, s7=${seedSummaries[7].leaves}/${seedSummaries[7].totalTriangles}, s42=${seedSummaries[42].leaves}/${seedSummaries[42].totalTriangles}`,
  )
}

rmSync(tempRoot, { recursive: true, force: true })
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.species.length} spruce_wave2 species exported to tests/vegetation_fixtures/spruce_wave2/`)
