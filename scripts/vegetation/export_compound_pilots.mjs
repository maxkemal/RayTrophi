// Exports pilot upstream profiles, seed 1/7/42 recipe + summary JSONs, and
// leaf atlas reference metadata for compound/furrowed and compound/plate families.
// Does not touch C++, .inl, UI, or catalog files.
// Usage: node scripts/vegetation/export_compound_pilots.mjs
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'compound_candidates')
const tempRoot = join(fixtures, 'local', 'compound_pilots_tmp')
const threeUrl = pathToFileURL(join(upstream, 'three') + '/').href

registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true }
    if (sStartsWith(specifier, 'three/addons/'))
      return { url: threeUrl + 'examples/jsm/' + specifier.slice('three/addons/'.length), shortCircuit: true }
    return next(specifier, context)
  },
})

function sStartsWith(s, prefix) {
  return s.startsWith(prefix)
}

const src = pathToFileURL(join(upstream, 'ptt', 'src') + '/').href
const { speciesCatalog } = await import(src + 'catalog.js')
const { rules } = await import(src + 'rules.js')
const { foliageProfile } = await import(src + 'foliage.js')
const { woodlandCrowns } = await import(src + 'plants/woodlands.js')
const { generateMaps } = await import(src + 'maps.js')

const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const seeds = [1, 7, 42]
const pilots = ['Carob', 'Neem', 'Chinese Pistache', 'African Blackwood']
const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
const sha = buf => createHash('sha256').update(buf).digest('hex')

function measureAtlasAlpha(rgba, size) {
  const pixels = size * size
  let pass043 = 0
  let pass050 = 0
  let mismatch = 0
  for (let i = 0; i < pixels; i++) {
    const a = rgba[i * 4 + 3] / 255
    const p43 = a >= 0.43
    const p50 = a >= 0.5
    if (p43) pass043++
    if (p50) pass050++
    if (p43 !== p50) mismatch++
  }
  return {
    pixels,
    coverageAt043: +(pass043 / pixels).toFixed(6),
    coverageAt050: +(pass050 / pixels).toFixed(6),
    cutoffDiffFraction: +(mismatch / pixels).toFixed(6),
  }
}

mkdirSync(outRoot, { recursive: true })
mkdirSync(tempRoot, { recursive: true })

const manifest = {
  generator,
  families: ['compound/furrowed', 'compound/plate'],
  seeds,
  pilots: [],
}

for (const name of pilots) {
  const slug = slugOf(name)
  const r = rules({ species: name, seed: 1 })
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
    eligibility: {
      spire: !!cw?.spire,
      tiers: cw?.tiers ?? 0,
      pinnae: r.pinnae ?? 0,
      habit: r.habit,
      organ: r.organ,
      arrangement: r.arrangement,
      branchCards: r.branchCards,
      detail: r.detail,
      leafForm: r.leafForm,
      hasCrownForm: !!cw,
      asciiName: !/[^ -~]/.test(name),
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
    compoundLeaf: {
      pairs: fp.pairs ?? null,
      terminal: fp.terminal ?? null,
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

  // Generate leaf atlas reference hashes & alpha coverage metadata (seed 1).
  const maps = generateMaps(r)
  const leafMaps = {}
  for (const key of ['leafColor', 'leafNormal', 'leafOrm', 'leafMap']) {
    if (maps[key]?.image?.data) {
      const data = maps[key].image.data
      const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength)
      leafMaps[key] = {
        width: maps[key].image.width,
        height: maps[key].image.height,
        sha256: sha(bytes),
        ...(key.toLowerCase().includes('color') || key === 'leafMap'
          ? { alpha: measureAtlasAlpha(data, maps[key].image.width) }
          : {}),
      }
    }
  }
  const atlasRef = {
    generator,
    species: name,
    family,
    seed: 1,
    resolution: r.resolution,
    pairs: fp.pairs ?? null,
    terminal: fp.terminal ?? null,
    width: fp.width ?? null,
    maps: Object.keys(leafMaps).length ? leafMaps : maps.leaf ? { note: 'see seed1 summary.maps' } : { availableKeys: Object.keys(maps) },
  }
  writeFileSync(join(speciesDir, `${slug}_leaf_atlas_ref.json`), JSON.stringify(atlasRef, null, 2) + '\n')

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
    if (seed === 1 && !Object.keys(leafMaps).length && sum.maps) {
      atlasRef.summaryMaps = sum.maps
      writeFileSync(join(speciesDir, `${slug}_leaf_atlas_ref.json`), JSON.stringify(atlasRef, null, 2) + '\n')
    }
    seedSummaries[seed] = {
      leaves: sum.leaves,
      barkTriangles: sum.geometry.bark.triangles,
      leafTriangles: sum.geometry.leaf.triangles,
      totalTriangles: sum.geometry.bark.triangles + sum.geometry.leaf.triangles,
    }
    rmSync(tmpOut, { recursive: true, force: true })
  }

  manifest.pilots.push({
    species: name,
    slug,
    family,
    pairs: fp.pairs ?? null,
    terminal: fp.terminal ?? null,
    width: fp.width ?? null,
    seeds: seedSummaries,
  })
  console.log(`EXPORTED ${name} (${family}): pairs=${fp.pairs}, term=${fp.terminal}, s1=${seedSummaries[1].leaves}/${seedSummaries[1].totalTriangles}`)
}

rmSync(tempRoot, { recursive: true, force: true })
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.pilots.length} compound pilots exported to tests/vegetation_fixtures/compound_candidates/`)
