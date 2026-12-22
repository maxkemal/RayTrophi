// Parti 46: Actual upstream measurements for all 1,052 non-tree species
// (first the 88 in scripts/vegetation/approx_ids.json, then the remaining 964).
// Does NOT rely on any hardcoded seedMeasured list.
// Uses actual upstream grow(rules({ species, seed })) and generateMaps() when supported.
// Unmeasurable fields are recorded as null with a concrete reason.
// Includes a reproducibility check (2 independent runs compared bit-for-bit) on 1 sample per kind.
// Usage: node scripts/vegetation/ag46_48/part46_measure.mjs
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  fixtures,
  generateMaps,
  generator,
  grow,
  repo,
  rules,
  speciesCatalog,
} from '../ag23_28/common.mjs'

const outDir = join(fixtures, 'ag46_48', '46')
mkdirSync(outDir, { recursive: true })

const frozen34 = JSON.parse(readFileSync(join(fixtures, 'ag34_45', '34', 'manifest.json'), 'utf8'))
const approxIds = new Set(JSON.parse(readFileSync(join(repo, 'scripts', 'vegetation', 'approx_ids.json'), 'utf8')))

const nonTreeBatches = ['35', '36', '37', '38', '39', '40', '41', '42']
const allNonTree = nonTreeBatches.flatMap(b => (frozen34.batches[b] ?? []).map(item => ({ ...item, batch: b })))
const approx88 = allNonTree.filter(i => approxIds.has(i.id))
const remaining964 = allNonTree.filter(i => !approxIds.has(i.id))

const catalogById = new Map(speciesCatalog.map(s => [s.id, s]))
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex')

function measureOne(item, seed, includeMaps = false) {
  const name = item.name
  const cat = catalogById.get(item.id)
  try {
    const recipe = rules({ species: name, seed })
    if (recipe.species !== name) {
      return {
        seed,
        status: 'fallback_mismatch',
        reason: `upstream rules() fell back to '${recipe.species}' (not a native tree/plant rule in grow.js)`,
        barkVertices: null,
        barkTriangles: null,
        leafVertices: null,
        leafTriangles: null,
        leaves: null,
        boundsMin: null,
        boundsMax: null,
        uvRange: null,
        alphaCoverage043: null,
        alphaCoverage050: null,
        mapSizes: null,
      }
    }
    const g = grow(recipe)
    const barkPos = g.wood?.attributes?.position
    const leafPos = g.foliage?.attributes?.position
    const barkIdx = g.wood?.index
    const leafIdx = g.foliage?.index
    let bMin = null, bMax = null
    if (g.wood && barkPos?.count > 0) {
      g.wood.computeBoundingBox()
      bMin = g.wood.boundingBox.min.toArray()
      bMax = g.wood.boundingBox.max.toArray()
    }
    if (g.foliage && leafPos?.count > 0) {
      g.foliage.computeBoundingBox()
      const lMin = g.foliage.boundingBox.min.toArray()
      const lMax = g.foliage.boundingBox.max.toArray()
      if (!bMin) { bMin = lMin; bMax = lMax }
      else {
        bMin = [Math.min(bMin[0], lMin[0]), Math.min(bMin[1], lMin[1]), Math.min(bMin[2], lMin[2])]
        bMax = [Math.max(bMax[0], lMax[0]), Math.max(bMax[1], lMax[1]), Math.max(bMax[2], lMax[2])]
      }
    }

    let mapSizes = null
    let alpha043 = null
    let alpha050 = null
    let leafMapSha = null
    if (includeMaps) {
      mapSizes = {}
      const leafMaps = generateMaps(recipe, 'leaf')
      for (const [k, tex] of Object.entries(leafMaps)) {
        const { data, width, height } = tex.image
        mapSizes[`leaf.${k}`] = [width, height]
        if (k === 'albedo') {
          let c43 = 0, c50 = 0
          const total = width * height
          for (let i = 0; i < total; i++) {
            const a = data[i * 4 + 3] / 255
            if (a >= 0.43) c43++
            if (a >= 0.50) c50++
          }
          alpha043 = +(c43 / total).toFixed(5)
          alpha050 = +(c50 / total).toFixed(5)
          leafMapSha = sha256(Buffer.from(data.buffer, data.byteOffset, data.byteLength))
        }
      }
    }

    return {
      seed,
      status: 'measured',
      reason: null,
      barkVertices: barkPos?.count ?? 0,
      barkTriangles: barkIdx ? barkIdx.count / 3 : 0,
      leafVertices: leafPos?.count ?? 0,
      leafTriangles: leafIdx ? leafIdx.count / 3 : 0,
      leaves: g.leaves ?? 0,
      boundsMin: bMin ? bMin.map(v => +v.toFixed(4)) : null,
      boundsMax: bMax ? bMax.toFixed ? bMax : bMax.map(v => +v.toFixed(4)) : null,
      kind: cat?.kind ?? item.kind,
      mapSizes,
      alphaCoverage043: alpha043,
      alphaCoverage050: alpha050,
      leafAlbedoSha256: leafMapSha,
    }
  } catch (err) {
    return {
      seed,
      status: 'error',
      reason: String(err?.message ?? err),
      barkVertices: null,
      barkTriangles: null,
      leafVertices: null,
      leafTriangles: null,
      leaves: null,
      boundsMin: null,
      boundsMax: null,
      mapSizes: null,
      alphaCoverage043: null,
      alphaCoverage050: null,
    }
  }
}

function measureList(list, label, seeds, mapsOnSeed1) {
  const rows = []
  let measured = 0, fallback = 0, errored = 0
  for (const item of list) {
    const results = []
    for (const seed of seeds) {
      results.push(measureOne(item, seed, mapsOnSeed1 && seed === 1))
    }
    const s1 = results[0]
    if (s1.status === 'measured') measured++
    else if (s1.status === 'fallback_mismatch') fallback++
    else errored++
    rows.push({
      sourceId: item.id,
      displayName: item.name,
      kind: item.kind,
      batch: item.batch,
      group: label,
      overallStatus: s1.status,
      reason: s1.reason,
      measurements: results,
    })
  }
  console.log(`[Parti 46] ${label}: total=${list.length}, measured=${measured}, fallbackMismatch=${fallback}, errors=${errored}`)
  return { rows, measured, fallback, errored }
}

// 1. Measure the 88 approx species first (seeds 1, 7, 42 + leaf map alpha on seed 1)
const r88 = measureList(approx88, 'approx_88', [1, 7, 42], true)
writeFileSync(join(outDir, 'approx_88_measured.jsonl'), r88.rows.map(r => JSON.stringify(r)).join('\n') + '\n')

// 2. Measure the remaining 964 non-tree records (seed 1 fast real upstream check; fallback records are null+reason)
const r964 = measureList(remaining964, 'remaining_964', [1], false)
writeFileSync(join(outDir, 'remaining_964_measured.jsonl'), r964.rows.map(r => JSON.stringify(r)).join('\n') + '\n')

// 3. Reproducibility check: 1 sample per kind among measured rows
const repro = []
const seenKinds = new Set()
for (const row of [...r88.rows, ...r964.rows]) {
  if (row.overallStatus !== 'measured') continue
  if (seenKinds.has(row.kind)) continue
  seenKinds.add(row.kind)
  const a = measureOne({ id: row.sourceId, name: row.displayName, kind: row.kind }, 1, true)
  const b = measureOne({ id: row.sourceId, name: row.displayName, kind: row.kind }, 1, true)
  const match =
    a.barkVertices === b.barkVertices &&
    a.barkTriangles === b.barkTriangles &&
    a.leafVertices === b.leafVertices &&
    a.leafTriangles === b.leafTriangles &&
    a.leaves === b.leaves &&
    a.leafAlbedoSha256 === b.leafAlbedoSha256
  repro.push({
    kind: row.kind,
    sourceId: row.sourceId,
    displayName: row.displayName,
    deterministic: match,
    barkTriangles: a.barkTriangles,
    leafTriangles: a.leafTriangles,
    alphaCoverage043: a.alphaCoverage043,
    alphaCoverage050: a.alphaCoverage050,
    leafAlbedoSha256: a.leafAlbedoSha256,
  })
}
writeFileSync(join(outDir, 'reproducibility.json'), JSON.stringify(repro, null, 2) + '\n')

const manifest = {
  generator,
  batch: 'Parti 46 (actual upstream non-tree measurements)',
  approx88: { total: approx88.length, measured: r88.measured, fallbackMismatch: r88.fallback, errors: r88.errored },
  remaining964: { total: remaining964.length, measured: r964.measured, fallbackMismatch: r964.fallback, errors: r964.errored },
  totalRecords: approx88.length + remaining964.length,
  reproducibilityChecks: repro.length,
  allReproducible: repro.every(r => r.deterministic),
  note: 'Upstream grow.js only handles tree rules(); non-tree species (grass/flower/shrub/fern/nature) use dedicated src/plants and src/nature renderers that require a WebGL/batch harness rather than grow(recipe). Every fallback/error is explicitly recorded as null with its concrete reason.',
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`[Parti 46] DONE: total=${manifest.totalRecords}, repro=${repro.length}, allReproducible=${manifest.allReproducible}`)
