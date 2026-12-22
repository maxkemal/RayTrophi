// Parti 52–54: Vine/climber (52), boxwood/privet/hedge (53), and independent
// metric reference paths (54) on fixed ProcThreeTree v2.20.0 (3f0e5cf).
// Rejects any silent default-species fallback (rules().species !== name is an error).
// Unmeasured LOD/card costs are recorded as null + concrete reason.
// Usage: node scripts/vegetation/path_refs/build_path_refs.mjs
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  fixtures,
  generator,
  grow,
  rules,
  slugOf,
  speciesCatalog,
} from '../ag23_28/common.mjs'
import { src } from '../upstream.mjs'

const { nature } = await import(src + 'nature/catalog.js')
const { bushes, bushLeaves } = await import(src + 'plants/bushes.js')
const { plantRows } = await import(src + 'plants/catalog.js')

const outRoot = join(fixtures, 'path_refs')
mkdirSync(join(outRoot, '52'), { recursive: true })
mkdirSync(join(outRoot, '53'), { recursive: true })
mkdirSync(join(outRoot, '54'), { recursive: true })

function uvBounds(mesh) {
  const arr = mesh?.attributes?.uv?.array
  if (!arr || arr.length === 0) return null
  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity
  for (let i = 0; i < arr.length; i += 2) {
    if (arr[i] < u0) u0 = arr[i]
    if (arr[i] > u1) u1 = arr[i]
    if (arr[i + 1] < v0) v0 = arr[i + 1]
    if (arr[i + 1] > v1) v1 = arr[i + 1]
  }
  return [+u0.toFixed(4), +v0.toFixed(4), +u1.toFixed(4), +v1.toFixed(4)]
}

function measureSpecies(entry) {
  const name = entry.name
  const seedRuns = {}
  let fallbackError = null
  for (const seed of [1, 7, 42]) {
    try {
      const r = rules({ species: name, seed })
      if (r.species !== name) {
        fallbackError = `rules() silently fell back to '${r.species}'`
        seedRuns[seed] = { status: 'fallback_error', reason: fallbackError }
        continue
      }
      const g = grow(r)
      const bv = g.wood?.attributes?.position?.count ?? 0
      const bt = g.wood?.index ? g.wood.index.count / 3 : 0
      const lv = g.foliage?.attributes?.position?.count ?? 0
      const lt = g.foliage?.index ? g.foliage.index.count / 3 : 0
      let bMin = null, bMax = null
      if (g.wood && bv > 0) {
        g.wood.computeBoundingBox()
        bMin = g.wood.boundingBox.min.toArray().map(v => +v.toFixed(4))
        bMax = g.wood.boundingBox.max.toArray().map(v => +v.toFixed(4))
      }
      let lMin = null, lMax = null
      if (g.foliage && lv > 0) {
        g.foliage.computeBoundingBox()
        lMin = g.foliage.boundingBox.min.toArray().map(v => +v.toFixed(4))
        lMax = g.foliage.boundingBox.max.toArray().map(v => +v.toFixed(4))
      }
      seedRuns[seed] = {
        status: 'measured',
        shape: r.shape,
        barkType: r.barkType,
        barkVertices: bv,
        barkTriangles: bt,
        leafVertices: lv,
        leafTriangles: lt,
        totalTriangles: bt + lt,
        leaves: g.leaves ?? 0,
        barkUvBounds: uvBounds(g.wood),
        leafUvBounds: uvBounds(g.foliage),
        barkBounds: bMin ? { min: bMin, max: bMax } : null,
        leafBounds: lMin ? { min: lMin, max: lMax } : null,
      }
    } catch (err) {
      seedRuns[seed] = { status: 'error', reason: String(err?.message ?? err) }
    }
  }
  return { seedRuns, fallbackError }
}

const plantRowByName = new Map(plantRows.map(r => [r[0], r]))

// ============================================================================
// PARTI 52: Hedera, ivy, vine, and climber species
// ============================================================================
const vineRe = /\b(hedera|ivy|vine|creeper|clematis|wisteria|liana|climber|climbing|brier|brier|passion|bougainvillea|honeysuckle)\b/i
const climberCandidates = speciesCatalog.filter(s => {
  const row = plantRowByName.get(s.name)
  const hay = `${s.name} ${s.botanicalName ?? ''} ${s.kind} ${row?.[5] ?? ''}`
  return s.kind === 'climber' || vineRe.test(hay)
})

const rows52 = []
for (const entry of climberCandidates) {
  const nat = nature[entry.name] ?? null
  const bush = bushes[entry.name] ?? null
  const { seedRuns, fallbackError } = measureSpecies(entry)
  const s1 = seedRuns[1]
  const pathMode = nat?.form === 'ivy' || /hedera|ivy/i.test(entry.name)
    ? 'support_surface_or_trunk_wrap'
    : entry.kind === 'climber'
      ? 'free_climber_geometry'
      : bush
        ? 'shrub_arching_or_trellis'
        : 'card_or_free_geometry'
  rows52.push({
    sourceId: entry.id,
    displayName: entry.name,
    botanicalName: entry.botanicalName ?? '',
    slug: slugOf(entry.name),
    kind: entry.kind,
    natureForm: nat?.form ?? null,
    natureTraits: nat?.traits ?? null,
    pathMode,
    usesSupportSurface: pathMode === 'support_surface_or_trunk_wrap',
    wrapsTrunk: /hedera|ivy|liana|creeper|strangler/i.test(`${entry.name} ${entry.botanicalName ?? ''} ${nat?.traits ?? ''}`),
    isCardOnly: s1?.status === 'measured' && s1.barkTriangles === 0 && s1.leafTriangles <= 12,
    fallbackError,
    lodCost: null,
    lodCostReason: 'not measured in headless upstream run',
    seeds: seedRuns,
  })
}

writeFileSync(join(outRoot, '52', 'climbers.jsonl'), rows52.map(r => JSON.stringify(r)).join('\n') + '\n')
const m52 = {
  generator,
  batch: 'Parti 52 (Hedera/ivy/vine/climber)',
  totalCandidates: rows52.length,
  measuredOk: rows52.filter(r => r.seeds[1]?.status === 'measured').length,
  fallbackErrors: rows52.filter(r => r.fallbackError).length,
  byKind: rows52.reduce((a, r) => ((a[r.kind] = (a[r.kind] ?? 0) + 1), a), {}),
  byPathMode: rows52.reduce((a, r) => ((a[r.pathMode] = (a[r.pathMode] ?? 0) + 1), a), {}),
  cardOnlyCount: rows52.filter(r => r.isCardOnly).length,
}
writeFileSync(join(outRoot, '52', 'manifest.json'), JSON.stringify(m52, null, 2) + '\n')
console.log(`[Parti 52] total=${m52.totalCandidates}, measured=${m52.measuredOk}, fallbackErr=${m52.fallbackErrors}, cardOnly=${m52.cardOnlyCount}`)

// ============================================================================
// PARTI 53: Boxwood, privet, and hedge species
// ============================================================================
const hedgeRe = /\b(boxwood|buxus|common box|privet|ligustrum|hedge|hedgerow|laurel|photinia|yew|euonymus|spindle|escallonia)\b/i
const hedgeCandidates = speciesCatalog.filter(s => {
  const row = plantRowByName.get(s.name)
  const hay = `${s.name} ${s.botanicalName ?? ''} ${row?.[4] ?? ''} ${row?.[5] ?? ''}`
  return hedgeRe.test(hay) && !s.isTree
})

const rows53 = []
for (const entry of hedgeCandidates) {
  const bush = bushes[entry.name] ?? null
  const leaf = bushLeaves[entry.name] ?? null
  const row = plantRowByName.get(entry.name)
  const { seedRuns, fallbackError } = measureSpecies(entry)
  const tags = `${row?.[4] ?? ''} ${row?.[5] ?? ''}`.toLowerCase()
  rows53.push({
    sourceId: entry.id,
    displayName: entry.name,
    botanicalName: entry.botanicalName ?? '',
    slug: slugOf(entry.name),
    kind: entry.kind,
    architecture: bush?.architecture ?? null,
    barkType: bush?.barkType ?? null,
    leafProfile: leaf,
    supportsSinglePlant: true,
    supportsTrimmedLine: /\b(hedge|hedgerow|box|privet|topiary|cushion)\b/.test(`${entry.name.toLowerCase()} ${tags}`),
    supportsRepeatedScatter: true,
    fallbackError,
    lodCost: null,
    lodCostReason: 'not measured in headless upstream run',
    seeds: seedRuns,
  })
}

writeFileSync(join(outRoot, '53', 'hedges.jsonl'), rows53.map(r => JSON.stringify(r)).join('\n') + '\n')
const m53 = {
  generator,
  batch: 'Parti 53 (boxwood/privet/hedge)',
  totalCandidates: rows53.length,
  measuredOk: rows53.filter(r => r.seeds[1]?.status === 'measured').length,
  fallbackErrors: rows53.filter(r => r.fallbackError).length,
  trimmedLineEligible: rows53.filter(r => r.supportsTrimmedLine).length,
  byKind: rows53.reduce((a, r) => ((a[r.kind] = (a[r.kind] ?? 0) + 1), a), {}),
}
writeFileSync(join(outRoot, '53', 'manifest.json'), JSON.stringify(m53, null, 2) + '\n')
console.log(`[Parti 53] total=${m53.totalCandidates}, measured=${m53.measuredOk}, trimmed=${m53.trimmedLineEligible}, fallbackErr=${m53.fallbackErrors}`)

// ============================================================================
// PARTI 54: 8 independent metric reference paths
// ============================================================================
function dist3(a, b) {
  return Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
}
function arcLength(pts, closed = false) {
  let len = 0
  for (let i = 1; i < pts.length; i++) len += dist3(pts[i - 1], pts[i])
  if (closed && pts.length > 2) len += dist3(pts[pts.length - 1], pts[0])
  return +len.toFixed(6)
}

const sPts = Array.from({ length: 9 }, (_, i) => {
  const t = i / 8
  return [+(t * 6.0).toFixed(4), 0.0, +(Math.sin(t * Math.PI * 2) * 1.2).toFixed(4)]
})
const loopPts = Array.from({ length: 8 }, (_, i) => {
  const a = (i * 2 * Math.PI) / 8
  return [+(Math.cos(a) * 2.5).toFixed(4), 0.0, +(Math.sin(a) * 2.5).toFixed(4)]
})

const paths = [
  {
    id: 'straight',
    label: 'Düz (4 m)',
    closed: false,
    expectedAccepted: true,
    expectedRejectReason: null,
    spacingMeters: 0.5,
    normal: [0, 1, 0],
    points: [[0, 0, 0], [2, 0, 0], [4, 0, 0]],
  },
  {
    id: 'l_shape',
    label: 'L Şekli (3 m + 3 m)',
    closed: false,
    expectedAccepted: true,
    expectedRejectReason: null,
    spacingMeters: 0.5,
    normal: [0, 1, 0],
    points: [[0, 0, 0], [3, 0, 0], [3, 0, 3]],
  },
  {
    id: 's_curve',
    label: 'S Eğrisi (6 m açıklık)',
    closed: false,
    expectedAccepted: true,
    expectedRejectReason: null,
    spacingMeters: 0.5,
    normal: [0, 1, 0],
    points: sPts,
  },
  {
    id: 'closed_loop',
    label: 'Kapalı Halka (r=2.5 m)',
    closed: true,
    expectedAccepted: true,
    expectedRejectReason: null,
    spacingMeters: 0.6,
    normal: [0, 1, 0],
    points: loopPts,
  },
  {
    id: 'sloped_ground',
    label: 'Eğimli Zemin (25°)',
    closed: false,
    expectedAccepted: true,
    expectedRejectReason: null,
    spacingMeters: 0.5,
    normal: [-0.4226, 0.9063, 0],
    points: [[0, 0, 0], [2, 0.9326, 0], [4, 1.8652, 0]],
  },
  {
    id: 'vertical_wall',
    label: 'Dik Duvar (+Y tırmanış)',
    closed: false,
    expectedAccepted: true,
    expectedRejectReason: null,
    spacingMeters: 0.4,
    normal: [0, 0, 1],
    points: [[0, 0, 0], [0, 1.5, 0], [0, 3.0, 0]],
  },
  {
    id: 'corner_wrap',
    label: 'Köşe Dönüşü (90° duvar)',
    closed: false,
    expectedAccepted: true,
    expectedRejectReason: null,
    spacingMeters: 0.4,
    normal: [0.7071, 0, 0.7071],
    points: [[0, 0, 0], [1.5, 0.5, 0], [1.5, 1.5, 1.5]],
  },
  {
    id: 'gap_reject',
    label: 'Boşluk (beklenen ret: 5 m atlama)',
    closed: false,
    expectedAccepted: false,
    expectedRejectReason: 'segment_gap_exceeds_max_step',
    maxSegmentStepMeters: 2.0,
    spacingMeters: 0.5,
    normal: [0, 1, 0],
    points: [[0, 0, 0], [0.5, 0, 0], [5.5, 0, 0], [6.0, 0, 0]],
  },
].map(p => {
  const segLengths = []
  for (let i = 1; i < p.points.length; i++) segLengths.push(+dist3(p.points[i - 1], p.points[i]).toFixed(6))
  if (p.closed && p.points.length > 2) segLengths.push(+dist3(p.points[p.points.length - 1], p.points[0]).toFixed(6))
  return {
    ...p,
    totalLengthMeters: arcLength(p.points, p.closed),
    segmentLengthsMeters: segLengths,
    startPoint: p.points[0],
    endPoint: p.closed ? p.points[0] : p.points[p.points.length - 1],
  }
})

writeFileSync(join(outRoot, '54', 'reference_paths.json'), JSON.stringify({ generator, unit: 'metres', paths }, null, 2) + '\n')
console.log(`[Parti 54] wrote ${paths.length} reference paths`)
