// Audits the 18 priority selection species from docs/dev/VEG_HANDOFF.md ("Tür öncelikleri"):
//   Trees (9): White Poplar, European Aspen, Apple Tree, Pear Tree, Sweet Cherry Tree,
//              Peach Tree, Apricot Tree, Almond Tree, Mediterranean Olive
//   Grasses (3): Blue Fescue, Common Reed, Fountain Grass
//   Shrubs (3):  Common Lilac, Rosemary, Bigleaf Hydrangea
//   Flowers (3): Lavender, Common Poppy, Daisy
// Fixed upstream ProcThreeTree v2.20.0 (3f0e5cf63ac037567bad71b8d886efa21f92c377).
// Does NOT modify Studio code, old fixtures, or catalogs.
// Usage: node scripts/vegetation/selection/audit_selection.mjs
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  barkText,
  broadleaves,
  fixtures,
  foliageProfile,
  generateMaps,
  generator,
  grow,
  growText,
  mentionsSpecies,
  nativeBark,
  rules,
  slugOf,
  speciesCatalog,
  woodlandCrowns,
} from '../ag23_28/common.mjs'
import { buildTreeFixtureIndex } from '../ag34_45/common.mjs'
import { src } from '../upstream.mjs'

const { createMeshLOD, planTreeLODs } = await import(src + 'lod.js')
const { plantCover, bushes, bushLeaves } = await import(src + 'plants/catalog.js').then(async m => {
  const b = await import(src + 'plants/bushes.js')
  return { plantCover: m.cover, bushes: b.bushes, bushLeaves: b.bushLeaves }
})

const outDir = join(fixtures, 'selection')
mkdirSync(outDir, { recursive: true })

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex')
const fixtureIndex = buildTreeFixtureIndex()

const trees9 = [
  'White Poplar',
  'European Aspen',
  'Apple Tree',
  'Pear Tree',
  'Sweet Cherry Tree',
  'Peach Tree',
  'Apricot Tree',
  'Almond Tree',
  'Mediterranean Olive',
]

const nonTrees9 = [
  { name: 'Blue Fescue', kind: 'grass' },
  { name: 'Common Reed', kind: 'grass' },
  { name: 'Fountain Grass', kind: 'grass' },
  { name: 'Common Lilac', kind: 'shrub' },
  { name: 'Rosemary', kind: 'shrub' },
  { name: 'Bigleaf Hydrangea', kind: 'shrub' },
  { name: 'English Lavender', kind: 'flower', expectedId: 534 },
  { name: 'Common Poppy', kind: 'flower' },
  { name: 'Daisy', kind: 'flower' },
]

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

function alphaCoverage(image) {
  const { data, width, height } = image
  let c43 = 0, c50 = 0
  const n = width * height
  for (let i = 0; i < n; i++) {
    const a = data[i * 4 + 3] / 255
    if (a >= 0.43) c43++
    if (a >= 0.50) c50++
  }
  return { c43: +(c43 / n).toFixed(5), c50: +(c50 / n).toFixed(5) }
}

function findGrowLines(name) {
  const lines = growText.split('\n')
  const hits = []
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].includes(`'${name}'`) || lines[i].includes(`"${name}"`)) {
      hits.push({ line: i + 1, text: lines[i].trim().slice(0, 120) })
    }
  }
  return hits
}

function safeMeshCost(g) {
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
  return {
    barkVertices: bv,
    barkTriangles: bt,
    leafVertices: lv,
    leafTriangles: lt,
    totalTriangles: bt + lt,
    leaves: g.leaves ?? 0,
    barkBounds: bMin ? { min: bMin, max: bMax } : null,
    leafBounds: lMin ? { min: lMin, max: lMax } : null,
    barkUvBounds: uvBounds(g.wood),
    leafUvBounds: uvBounds(g.foliage),
  }
}

// 1. Audit 9 trees (seeds 1, 7, 42 + LOD cost + 4-season evidence)
const treeRows = []
const seasonRows = []
const seasonDays = [
  { label: 'winter', day: 15 },
  { label: 'spring', day: 105 },
  { label: 'summer', day: 185 },
  { label: 'autumn', day: 295 },
]

for (const name of trees9) {
  const cat = speciesCatalog.find(s => s.name === name)
  const existingPath = fixtureIndex.get(name) ?? null
  const r1 = rules({ species: name, seed: 1 })
  if (r1.species !== name) {
    throw new Error(`rules() species mismatch for '${name}': got '${r1.species}'`)
  }
  const hasPhenology = !!r1.phenologyId
  const fp = foliageProfile(r1) ?? {}
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const growHits = findGrowLines(name)
  const nb = nativeBark[name] ?? null

  const seedRuns = {}
  let leafAtlasInfo = null
  let barkAtlasInfo = null
  let lodCost = null

  for (const seed of [1, 7, 42]) {
    const r = rules({ species: name, seed })
    if (r.species !== name) {
      throw new Error(`rules() species mismatch for '${name}' seed ${seed}: got '${r.species}'`)
    }
    const g = grow(r)
    const cost = safeMeshCost(g)
    seedRuns[seed] = {
      ...cost,
      organ: r.organ,
      organDensity: r.organDensity ?? null,
      organSize: r.organSize ?? null,
      organColour: r.organColour ?? null,
      height: r.height,
      spread: r.spread,
    }
    if (seed === 1) {
      const leafMaps = generateMaps(r, 'leaf')
      const la = leafMaps.albedo.image
      leafAtlasInfo = {
        size: [la.width, la.height],
        alpha: alphaCoverage(la),
        albedoSha256: sha256(Buffer.from(la.data.buffer, la.data.byteOffset, la.data.byteLength)),
      }
      const barkMaps = generateMaps(r, 'bark')
      const ba = barkMaps.albedo.image
      barkAtlasInfo = {
        size: [ba.width, ba.height],
        albedoSha256: sha256(Buffer.from(ba.data.buffer, ba.data.byteOffset, ba.data.byteLength)),
      }
      // Measure near vs scatter vs card cost using upstream planTreeLODs / createMeshLOD
      try {
        const plan = planTreeLODs(r, 'game')
        const nearTris = cost.totalTriangles
        const lod1Factor = plan?.levels?.[1]?.factor ?? 0.45
        const lod1 = createMeshLOD(g, lod1Factor)
        const lod1Tris =
          (lod1?.wood?.index ? lod1.wood.index.count / 3 : 0) +
          (lod1?.foliage?.index ? lod1.foliage.index.count / 3 : 0)
        lodCost = {
          nearTriangles: nearTris,
          scatterLod1Factor: lod1Factor,
          scatterLod1Triangles: lod1Tris,
          cardTriangles: null,
          cardTrianglesReason: 'not measured in headless upstream run',
          lodPlan: plan,
        }
      } catch (err) {
        lodCost = {
          nearTriangles: cost.totalTriangles,
          scatterLod1Triangles: null,
          scatterLod1Reason: String(err?.message ?? err),
          cardTriangles: null,
          cardTrianglesReason: 'not measured in headless upstream run',
        }
      }
    }
  }

  // 4-season sweep on seed 1
  for (const s of seasonDays) {
    try {
      const rs = rules({ species: name, seed: 1, seasonDay: s.day })
      if (rs.species !== name) {
        throw new Error(`rules() species mismatch for '${name}' seasonDay ${s.day}: got '${rs.species}'`)
      }
      if (!hasPhenology) {
        const gs = grow(rs)
        const cs = safeMeshCost(gs)
        seasonRows.push({
          species: name,
          season: s.label,
          seasonDay: s.day,
          phenologyId: null,
          calendarSupport: 'no_calendar_support',
          reason: 'takvim desteği yok (phenologyId yok)',
          totalTriangles: cs.totalTriangles,
          barkTriangles: cs.barkTriangles,
          leafTriangles: cs.leafTriangles,
          leaves: cs.leaves,
        })
        continue
      }
      const gs = grow(rs)
      const cs = safeMeshCost(gs)
      seasonRows.push({
        species: name,
        season: s.label,
        seasonDay: s.day,
        phenologyId: rs.phenologyId,
        calendarSupport: 'supported',
        totalTriangles: cs.totalTriangles,
        barkTriangles: cs.barkTriangles,
        leafTriangles: cs.leafTriangles,
        leaves: cs.leaves,
        leafColour: rs.leaf ?? rs.leafColour ?? null,
        tipColour: rs.tips ?? null,
        organ: rs.organ,
        organDensity: rs.organDensity ?? null,
      })
    } catch (err) {
      seasonRows.push({
        species: name,
        season: s.label,
        seasonDay: s.day,
        error: String(err?.message ?? err),
      })
    }
  }

  treeRows.push({
    sourceId: cat?.id ?? null,
    species: name,
    botanicalName: cat?.botanicalName ?? '',
    slug: slugOf(name),
    family: `${r1.shape}/${r1.barkType}`,
    margin: r1.margin,
    organ: r1.organ,
    organParams: {
      organ: r1.organ,
      organColour: r1.organColour ?? null,
      organDensity: r1.organDensity ?? null,
      organSize: r1.organSize ?? null,
    },
    nativeBarkEntry: nb,
    inBroadleavesTable: Object.hasOwn(broadleaves, name),
    inGrowJs: growHits.length > 0,
    growJsHits: growHits,
    crownForm: cw,
    foliageProfile: fp,
    existingFixturePath: existingPath,
    leafAtlas: leafAtlasInfo,
    barkAtlas: barkAtlasInfo,
    lodCost,
    seeds: seedRuns,
  })
  console.log(
    `[TREE] ${name} [${r1.shape}/${r1.barkType}] organ=${r1.organ} s1=${seedRuns[1].leaves}/${seedRuns[1].totalTriangles} growHits=${growHits.length}`,
  )
}

// 2. Audit 9 non-tree selection species (seeds 1, 7, 42 + distinctive organs + near/scatter/card cost)
const approxIds = new Set(JSON.parse(readFileSync(join(fixtures, '..', '..', 'scripts', 'vegetation', 'approx_ids.json'), 'utf8')))
const nonTreeRows = []

for (const item of nonTrees9) {
  const matches = speciesCatalog.filter(s => s.name === item.name)
  const cat = matches.find(m => m.kind === item.kind) ?? matches[0]
  const cov = plantCover[item.name] ?? null
  const bush = bushes[item.name] ?? null
  const blade = bushLeaves[item.name] ?? null

  const seedRuns = {}
  let leafAtlasInfo = null
  for (const seed of [1, 7, 42]) {
    const r = rules({ species: item.name, seed })
    if (r.species !== item.name) {
      throw new Error(`rules() species mismatch for '${item.name}' seed ${seed}: got '${r.species}'`)
    }
    const g = grow(r)
    const cost = safeMeshCost(g)
    seedRuns[seed] = cost
    if (seed === 1) {
      try {
        const lm = generateMaps(r, 'leaf')
        const la = lm.albedo.image
        leafAtlasInfo = {
          size: [la.width, la.height],
          alpha: alphaCoverage(la),
          albedoSha256: sha256(Buffer.from(la.data.buffer, la.data.byteOffset, la.data.byteLength)),
        }
      } catch (err) {
        leafAtlasInfo = { error: String(err?.message ?? err) }
      }
    }
  }

  const distinctiveOrgans =
    item.kind === 'grass'
      ? { form: cov?.form ?? null, height: cov?.height ?? null, count: cov?.count ?? null, needsPlumeOrSeedhead: /reed|fountain/i.test(item.name) }
      : item.kind === 'shrub'
        ? { architecture: bush?.architecture ?? null, barkType: bush?.barkType ?? null, bloom: bush?.bloom ?? null, berries: bush?.berries ?? null, leaf: blade ?? null }
        : { form: cov?.form ?? null, height: cov?.height ?? null, needsSpike: /lavender/i.test(item.name), needsDistinctPetals: /poppy|daisy/i.test(item.name) }

  nonTreeRows.push({
    sourceId: cat?.id ?? null,
    species: item.name,
    botanicalName: cat?.botanicalName ?? '',
    kind: item.kind,
    slug: slugOf(item.name),
    inApprox88: cat ? approxIds.has(cat.id) : false,
    catalogMatchesCount: matches.length,
    distinctiveOrgans,
    leafAtlas: leafAtlasInfo,
    costComparison: {
      nearTriangles: seedRuns[1].totalTriangles,
      scatterEstimateTriangles: null,
      scatterEstimateReason: 'not measured in headless upstream run',
      cardTriangles: null,
      cardTrianglesReason: 'not measured in headless upstream run',
      nearVertices: seedRuns[1].barkVertices + seedRuns[1].leafVertices,
    },
    seeds: seedRuns,
  })
  console.log(
    `[NON-TREE] ${item.name} (${item.kind}) id=${cat?.id} approx88=${cat ? approxIds.has(cat.id) : false} s1=${seedRuns[1].leaves}/${seedRuns[1].totalTriangles} tris`,
  )
}

writeFileSync(join(outDir, 'trees_9_audit.jsonl'), treeRows.map(r => JSON.stringify(r)).join('\n') + '\n')
writeFileSync(join(outDir, 'trees_9_season.jsonl'), seasonRows.map(r => JSON.stringify(r)).join('\n') + '\n')
writeFileSync(join(outDir, 'nontree_9_audit.jsonl'), nonTreeRows.map(r => JSON.stringify(r)).join('\n') + '\n')

const manifest = {
  generator,
  batch: 'VEG Selection Audit (18 priority species)',
  treesCount: treeRows.length,
  nonTreesCount: nonTreeRows.length,
  seasonRuns: seasonRows.length,
  seeds: [1, 7, 42],
  seasonDays,
  trees: treeRows.map(t => ({
    species: t.species,
    family: t.family,
    organ: t.organ,
    inGrowJs: t.inGrowJs,
    s1Triangles: t.seeds[1].totalTriangles,
    existingFixturePath: t.existingFixturePath,
  })),
  nonTrees: nonTreeRows.map(n => ({
    species: n.species,
    kind: n.kind,
    sourceId: n.sourceId,
    inApprox88: n.inApprox88,
    s1Triangles: n.seeds[1].totalTriangles,
  })),
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`SELECTION AUDIT COMPLETE: trees=${treeRows.length}, nonTrees=${nonTreeRows.length}, seasons=${seasonRows.length}`)
