// Shared helper for Parti 23–28 (scripts/vegetation/ag23_28/).
// Uses upstream ProcThreeTree v2.20.0 (3f0e5cf63ac037567bad71b8d886efa21f92c377)
// directly in-process with the exact same buffer/summary format as fixture.mjs --plain.
// Does NOT modify any C++, catalog, UI, test, or existing fixture files.
import { createHash } from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
export const repo = join(here, '..', '..', '..')
export const fixtures = join(repo, 'tests', 'vegetation_fixtures')
export const upstream = join(fixtures, 'local', 'upstream')
export const srcDir = join(upstream, 'ptt', 'src')
export const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
export const upstreamLabel = `ProcThreeTree ${generator}`
export const threeVersion = '0.187.0'

const threeUrl = pathToFileURL(join(upstream, 'three') + '/').href
registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true }
    if (specifier.startsWith('three/addons/'))
      return { url: threeUrl + 'examples/jsm/' + specifier.slice('three/addons/'.length), shortCircuit: true }
    return next(specifier, context)
  },
})

const src = pathToFileURL(srcDir + '/').href
export const { speciesCatalog } = await import(src + 'catalog.js')
export const { rules } = await import(src + 'rules.js')
export const { grow } = await import(src + 'grow.js')
export const { generateMaps } = await import(src + 'maps.js')
export const { foliageProfile } = await import(src + 'foliage.js')
export const { woodlandCrowns } = await import(src + 'plants/woodlands.js')
export const { broadleaves } = await import(src + 'plants/broadleaves.js')

export const growText = readFileSync(join(srcDir, 'grow.js'), 'utf8')
export const barkText = readFileSync(join(srcDir, 'bark-patterns.js'), 'utf8')
export const mapsText = readFileSync(join(srcDir, 'maps.js'), 'utf8')
export const foliageText = readFileSync(join(srcDir, 'foliage.js'), 'utf8')

// Decodes C++ string literals including \xHH UTF-8 byte escapes and \uHHHH escapes.
export function decodeCppString(raw) {
  const bytes = []
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] === '\\' && i + 1 < raw.length) {
      const next = raw[i + 1]
      if (next === 'x' && i + 3 < raw.length) {
        bytes.push(parseInt(raw.slice(i + 2, i + 4), 16))
        i += 3
        continue
      }
      if (next === 'u' && i + 5 < raw.length) {
        const ch = String.fromCharCode(parseInt(raw.slice(i + 2, i + 6), 16))
        for (const b of Buffer.from(ch, 'utf8')) bytes.push(b)
        i += 5
        continue
      }
      if (next === '\\' || next === '"') {
        bytes.push(next.charCodeAt(0))
        i++
        continue
      }
    }
    for (const b of Buffer.from(raw[i], 'utf8')) bytes.push(b)
  }
  return Buffer.from(bytes).toString('utf8')
}

export function parseLivePresets() {
  const path = join(repo, 'RayTrophiStudio', 'source', 'src', 'Vegetation', 'PttRecipePresets.inl')
  const text = readFileSync(path, 'utf8')
  const set = new Set()
  const re = /r\.species\s*=\s*"((?:\\.|[^"\\])*)"\s*;/g
  let m
  while ((m = re.exec(text)) !== null) {
    set.add(decodeCppString(m[1]))
  }
  return set
}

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
export const nativeBark = parseNativeBark(barkText)

export function mentionsSpecies(text, name) {
  return text.includes(`'${name}'`) || text.includes(`"${name}"`) || text.includes(`\`${name}\``)
}

export function nonAsciiChars(str) {
  const out = []
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i)
    if (code > 127) {
      out.push({ index: i, char: str[i], codePoint: `U+${code.toString(16).toUpperCase().padStart(4, '0')}` })
    }
  }
  return out
}

export const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')

export function getMissingTrees() {
  const live = parseLivePresets()
  const unique = new Map()
  for (const s of speciesCatalog) {
    if (!s.isTree) continue
    if (!unique.has(s.name)) unique.set(s.name, s)
  }
  const missing = []
  for (const [name, entry] of unique) {
    if (!live.has(name)) missing.push(entry)
  }
  missing.sort((a, b) => a.name.localeCompare(b.name))
  return { uniqueCount: unique.size, liveCount: live.size, live, missing }
}

// Families / bark / shape already implemented in current C++ Ptt* (as of 97 live presets)
export const supportedShapes = new Set(['oak', 'pine', 'lance', 'oval', 'compound', 'needle'])
export const supportedBarks = new Set(['furrowed', 'plate', 'reticulate', 'smooth', 'scaly', 'paper'])
export const supportedBladeForms = new Set([
  'scalloped', 'pointed', 'deepsinus', 'lance', 'chestnut',
  'ovate', 'obovate', 'oblong', 'ellipse', 'elm', 'cordate', 'fiddle', 'beech',
  'round', 'diamond', 'triangle', 'lobed',
])
export const compoundSpecialKeys = [
  'pinnae', 'divided', 'bifoliate', 'equalPairs', 'largeUpperPair',
  'lobedPinnae', 'finePinnules', 'alternatePinnules',
]

export function auditSpecies(name, entry = null) {
  const cat = entry ?? speciesCatalog.find(s => s.name === name) ?? { name, botanicalName: '' }
  const r = rules({ species: name, seed: 1 })
  const fp = foliageProfile(r) ?? {}
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const bl = Object.hasOwn(broadleaves, name) ? broadleaves[name] : null
  const nb = Object.hasOwn(nativeBark, name) ? nativeBark[name] : null
  const unicode = nonAsciiChars(name)

  const inGrowJs = mentionsSpecies(growText, name)
  const inBarkPatternsJs = mentionsSpecies(barkText, name)
  const inMapsJs = mentionsSpecies(mapsText, name)
  const inFoliageJs = mentionsSpecies(foliageText, name)

  const blockers = []
  const clusters = new Set()

  if (!supportedShapes.has(r.shape)) {
    blockers.push(`shape:${r.shape}`)
    clusters.add(`leaf_shape:${r.shape}`)
  }
  if (!supportedBarks.has(r.barkType)) {
    blockers.push(`bark:${r.barkType}`)
    clusters.add(`bark_type:${r.barkType}`)
  } else if (r.barkType === 'paper' && nb !== 'paper') {
    blockers.push('bark:paper_missing_generic')
    clusters.add('bark_paper_generic_fallback')
  }
  if (r.shape === 'compound') {
    if (fp.divided || fp.pinnae) {
      blockers.push(`compound:bipinnate(pinnae=${fp.pinnae ?? 0})`)
      clusters.add('compound_bipinnate_divided')
    }
    if (fp.bifoliate) {
      blockers.push('compound:bifoliate')
      clusters.add('compound_bifoliate')
    }
    for (const k of ['equalPairs', 'largeUpperPair', 'lobedPinnae', 'finePinnules', 'alternatePinnules']) {
      if (fp[k]) {
        blockers.push(`compound:${k}`)
        clusters.add(`compound_${k}`)
      }
    }
  }
  if (r.shape === 'oval' && fp.form && !supportedBladeForms.has(String(fp.form).toLowerCase())) {
    blockers.push(`blade_form:${fp.form}`)
    clusters.add(`blade_form:${fp.form}`)
  }
  if (r.shape === 'needle' && !/spruce/i.test(name)) {
    blockers.push('conifer:non_spruce_needle')
    clusters.add('conifer_non_spruce_needle')
  }
  if (r.organ && r.organ !== 'native') {
    blockers.push(`organ:${r.organ}`)
    clusters.add(`organ:${r.organ}`)
  }
  if (r.arrangement === 'opposite') {
    blockers.push('arrangement:opposite')
    clusters.add('arrangement:opposite')
  }
  if (r.habit && r.habit !== 'natural') {
    blockers.push(`habit:${r.habit}`)
    clusters.add(`habit:${r.habit}`)
  }
  if (r.branchCards && r.branchCards !== 'off') {
    blockers.push(`branchCards:${r.branchCards}`)
    clusters.add(`branchCards:${r.branchCards}`)
  }
  if (cw?.spire) {
    blockers.push('crown:spire')
    clusters.add('crown:spire')
  }
  if (cw?.tiers) {
    blockers.push(`crown:tiers=${cw.tiers}`)
    clusters.add('crown:tiers')
  }
  if (cw?.buttress) {
    blockers.push('crown:buttress')
    clusters.add('crown:buttress')
  }
  if (cw?.bole != null) {
    blockers.push(`crown:bole=${cw.bole}`)
    clusters.add('crown:bole')
  }
  if (inGrowJs) {
    blockers.push('grow:species_custom')
    clusters.add('grow:species_custom')
  }
  if (inMapsJs) {
    blockers.push('maps:species_custom')
    clusters.add('maps:species_custom')
  }
  if (nb === r.barkType && !bl && !['furrowed', 'plate', 'smooth', 'reticulate', 'scaly', 'paper'].includes(nb)) {
    blockers.push(`bark:species_native:${nb}`)
    clusters.add(`bark:species_native:${nb}`)
  }
  if (unicode.length > 0) {
    blockers.push(`name:non_ascii(${unicode.map(u => u.codePoint).join(',')})`)
    clusters.add('name:utf8_escape_non_ascii')
  }

  return {
    species: name,
    botanicalName: cat.botanicalName ?? '',
    slug: slugOf(name),
    family: `${r.shape}/${r.barkType}`,
    shape: r.shape,
    barkType: r.barkType,
    margin: r.margin,
    organ: r.organ,
    arrangement: r.arrangement,
    habit: r.habit,
    branchCards: r.branchCards,
    nativeBarkEntry: nb,
    inGrowJs,
    inBarkPatternsJs,
    inMapsJs,
    inFoliageJs,
    inBroadleavesTable: !!bl,
    broadleavesEntry: bl,
    nonAscii: unicode,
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
    foliageProfile: fp,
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
      needleLength: r.needleLength ?? null,
    },
    blockers,
    firstBlocker: blockers[0] ?? null,
    clusters: [...clusters],
    ready: blockers.length === 0,
  }
}

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex')

function rgbaStats(data, width, height) {
  const count = width * height
  let minR = 255, minG = 255, minB = 255, minA = 255
  let maxR = 0, maxG = 0, maxB = 0, maxA = 0
  let sumR = 0, sumG = 0, sumB = 0, sumA = 0
  let alphaGt50 = 0
  for (let i = 0; i < count; i++) {
    const o = i * 4
    const r = data[o], g = data[o + 1], b = data[o + 2], a = data[o + 3]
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
    return [data[o], data[o + 1], data[o + 2], data[o + 3]]
  }
  return {
    width,
    height,
    meanRgba: [+(sumR / count).toFixed(2), +(sumG / count).toFixed(2), +(sumB / count).toFixed(2), +(sumA / count).toFixed(2)],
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

function runPlainInProcess(species, seed) {
  const recipe = rules({ species, seed })
  const grown = grow(recipe)
  const buffers = {}
  const recordBuf = (key, array, itemSize) => {
    const bytes = Buffer.from(array.buffer, array.byteOffset, array.byteLength)
    buffers[key] = { type: array.constructor.name, itemSize, length: array.length, sha256: sha256(bytes) }
  }
  const geometry = {}
  for (const [part, mesh] of [['bark', grown.wood], ['leaf', grown.foliage]]) {
    for (const [key, attribute] of Object.entries(mesh.attributes)) {
      recordBuf(`${part}.${key}`, attribute.array, attribute.itemSize)
    }
    recordBuf(`${part}.index`, mesh.index.array, 1)
    mesh.computeBoundingBox()
    geometry[part] = {
      vertices: mesh.attributes.position.count,
      triangles: mesh.index.count / 3,
      min: mesh.boundingBox.min.toArray(),
      max: mesh.boundingBox.max.toArray(),
    }
  }
  const maps = {}
  const mapBuffers = {}
  for (const kind of ['bark', 'leaf']) {
    for (const [key, texture] of Object.entries(generateMaps(recipe, kind))) {
      const { data, width, height } = texture.image
      recordBuf(`${kind}.map.${key}`, data, 4)
      maps[`${kind}.${key}`] = { width, height }
      if (seed === 1) {
        mapBuffers[`${kind}.${key}`] = { data, width, height }
      }
    }
  }
  const summary = {
    upstream: upstreamLabel,
    three: threeVersion,
    node: process.version,
    species,
    seed,
    leaves: grown.leaves,
    geometry,
    maps,
    buffers: Object.fromEntries(Object.entries(buffers).sort(([a], [b]) => a.localeCompare(b))),
  }
  return { recipe, summary, mapBuffers }
}

export function exportBatch({ batchName, outDirName, speciesList, seeds = [1, 7, 42], includeRngTrace = false }) {
  const outRoot = join(fixtures, outDirName)
  mkdirSync(outRoot, { recursive: true })
  const byName = new Map()
  const records = []
  const errors = []

  for (const name of speciesList) {
    const audit = auditSpecies(name)
    const speciesDir = join(outRoot, audit.slug)
    mkdirSync(speciesDir, { recursive: true })
    writeFileSync(join(speciesDir, `${audit.slug}.profile.json`), JSON.stringify({ generator, ...audit }, null, 2) + '\n')
    const rec = {
      species: audit.species,
      botanicalName: audit.botanicalName,
      slug: audit.slug,
      family: audit.family,
      blockers: audit.blockers,
      firstBlocker: audit.firstBlocker,
      ready: audit.ready,
      nativeBarkEntry: audit.nativeBarkEntry,
      inGrowJs: audit.inGrowJs,
      branchCards: audit.branchCards,
      margin: audit.margin,
      organ: audit.organ,
      seeds: {},
    }
    byName.set(name, { audit, rec, speciesDir })
    records.push(rec)
  }

  // First seed 1 for ALL species, then 7, then 42 (per Codex Parti 23-28 instruction)
  for (const seed of seeds) {
    console.log(`[${batchName}] === seed ${seed} (${speciesList.length} species) ===`)
    let ok = 0
    for (const name of speciesList) {
      const { audit, rec, speciesDir } = byName.get(name)
      try {
        const { recipe, summary, mapBuffers } = runPlainInProcess(name, seed)
        writeFileSync(join(speciesDir, `${audit.slug}_seed${seed}.recipe.json`), JSON.stringify(recipe, null, 2))
        writeFileSync(join(speciesDir, `${audit.slug}_seed${seed}.summary.json`), JSON.stringify(summary, null, 1) + '\n')
        if (seed === 1) {
          const leafAlbedo = mapBuffers['leaf.albedo']
          if (leafAlbedo) {
            writeFileSync(
              join(speciesDir, `${audit.slug}_leaf_atlas_ref.json`),
              JSON.stringify(
                {
                  generator,
                  species: name,
                  family: audit.family,
                  seed: 1,
                  resolution: recipe.resolution,
                  margin: recipe.margin,
                  foliageProfile: audit.foliageProfile,
                  summaryMaps: summary.maps,
                  leafAlbedoStats: rgbaStats(leafAlbedo.data, leafAlbedo.width, leafAlbedo.height),
                  leafAlbedoSha256: summary.buffers['leaf.map.albedo']?.sha256 ?? null,
                  leafNormalSha256: summary.buffers['leaf.map.normal']?.sha256 ?? null,
                  leafOrmSha256: summary.buffers['leaf.map.orm']?.sha256 ?? null,
                },
                null,
                2,
              ) + '\n',
            )
          }
          const barkAlbedo = mapBuffers['bark.albedo']
          const barkNormal = mapBuffers['bark.normal']
          const barkOrm = mapBuffers['bark.orm']
          if (barkAlbedo) {
            writeFileSync(
              join(speciesDir, `${audit.slug}_bark_sample.json`),
              JSON.stringify(
                {
                  generator,
                  species: name,
                  family: audit.family,
                  seed: 1,
                  barkType: recipe.barkType,
                  nativeBarkEntry: audit.nativeBarkEntry,
                  barkAlbedoStats: rgbaStats(barkAlbedo.data, barkAlbedo.width, barkAlbedo.height),
                  barkNormalStats: barkNormal ? rgbaStats(barkNormal.data, barkNormal.width, barkNormal.height) : null,
                  barkOrmStats: barkOrm ? rgbaStats(barkOrm.data, barkOrm.width, barkOrm.height) : null,
                  barkAlbedoSha256: summary.buffers['bark.map.albedo']?.sha256 ?? null,
                  barkNormalSha256: summary.buffers['bark.map.normal']?.sha256 ?? null,
                  barkOrmSha256: summary.buffers['bark.map.orm']?.sha256 ?? null,
                },
                null,
                2,
              ) + '\n',
            )
          }
          if (includeRngTrace) {
            const tmpOut = join(fixtures, 'local', `${outDirName}_rng_tmp_${audit.slug}`)
            mkdirSync(tmpOut, { recursive: true })
            execFileSync(
              process.execPath,
              [join(repo, 'scripts', 'vegetation', 'fixture.mjs'), '--species', name, '--seed', '1', '--out', tmpOut],
              { stdio: 'pipe' },
            )
            const trace = JSON.parse(readFileSync(join(tmpOut, 'trace.json'), 'utf8'))
            writeFileSync(
              join(speciesDir, `${audit.slug}_seed1.rng_order.json`),
              JSON.stringify(
                {
                  generator,
                  species: name,
                  seed: 1,
                  streamCount: trace.rng.length,
                  streams: trace.rng,
                  limbCount: trace.limbs.length,
                  limbsByLevel: trace.limbs.reduce((acc, l) => {
                    acc[l.level] = (acc[l.level] ?? 0) + 1
                    return acc
                  }, {}),
                },
                null,
                2,
              ) + '\n',
            )
            rmSync(tmpOut, { recursive: true, force: true })
          }
        }
        rec.seeds[seed] = {
          leaves: summary.leaves,
          barkVertices: summary.geometry.bark.vertices,
          barkTriangles: summary.geometry.bark.triangles,
          leafVertices: summary.geometry.leaf.vertices,
          leafTriangles: summary.geometry.leaf.triangles,
          totalTriangles: summary.geometry.bark.triangles + summary.geometry.leaf.triangles,
          barkBounds: { min: summary.geometry.bark.min, max: summary.geometry.bark.max },
          leafBounds: { min: summary.geometry.leaf.min, max: summary.geometry.leaf.max },
        }
        ok++
      } catch (err) {
        const message = String(err?.message ?? err)
        errors.push({ species: name, seed, error: message })
        rec.seeds[seed] = { error: message }
        console.log(`[${batchName}] ERROR ${name} s${seed}: ${message}`)
      }
    }
    console.log(`[${batchName}] seed ${seed} done: ${ok}/${speciesList.length} ok`)
  }

  const readyCount = records.filter(r => r.ready).length
  const manifest = {
    generator,
    batch: batchName,
    seeds,
    totalSpecies: records.length,
    readyCount,
    portPendingCount: records.length - readyCount,
    errorCount: errors.length,
    exportedSpecies: records,
    errors,
  }
  writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
  console.log(`[${batchName}] COMPLETE: total=${records.length}, ready=${readyCount}, pending=${records.length - readyCount}, errors=${errors.length}`)
  return manifest
}
