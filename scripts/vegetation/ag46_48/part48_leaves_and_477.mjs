// Parti 48:
//   (a) Extracts contour/bbox, topology, alpha coverage, and UV/atlas reference
//       across seeds 1 / 7 / 42 for the 7 special leaves listed in VEG_HANDOFF.md:
//         Bur Oak, Shagbark Hickory, Lancewood, Hungarian Oak,
//         Pyrenean Oak, Japanese Emperor Oak, Chilean Hazelnut
//   (b) Re-classifies ALL remaining trees against TODAY's 229-tree live baseline
//       (PttRecipePresets.inl) with mutually exclusive engine jobs (no double-counting).
// Usage: node scripts/vegetation/ag46_48/part48_leaves_and_477.mjs
import { createHash } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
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
  nativeBark,
  nonAsciiChars,
  parseLivePresets,
  rules,
  speciesCatalog,
  woodlandCrowns,
} from '../ag23_28/common.mjs'
import { buildTreeFixtureIndex, liveBarkTypes, supportedBladeForms, supportedShapes } from '../ag34_45/common.mjs'

const outDir = join(fixtures, 'ag46_48', '48')
mkdirSync(outDir, { recursive: true })

const special7 = [
  'Bur Oak',
  'Shagbark Hickory',
  'Lancewood',
  'Hungarian Oak',
  'Pyrenean Oak',
  'Japanese Emperor Oak',
  'Chilean Hazelnut',
]

const sha256 = bytes => createHash('sha256').update(bytes).digest('hex')

function analyzeAlphaContour(data, width, height, thresholdByte) {
  let minX = width, minY = height, maxX = -1, maxY = -1
  let opaque = 0
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const a = data[(y * width + x) * 4 + 3]
      if (a >= thresholdByte) {
        opaque++
        if (x < minX) minX = x
        if (y < minY) minY = y
        if (x > maxX) maxX = x
        if (y > maxY) maxY = y
      }
    }
  }
  const total = width * height
  return {
    coverage: +(opaque / total).toFixed(5),
    bboxPx: maxX >= minX ? [minX, minY, maxX, maxY] : null,
    bboxUv: maxX >= minX
      ? [
          +(minX / width).toFixed(4),
          +(minY / height).toFixed(4),
          +((maxX + 1) / width).toFixed(4),
          +((maxY + 1) / height).toFixed(4),
        ]
      : null,
  }
}

const specialRows = []
for (const name of special7) {
  for (const seed of [1, 7, 42]) {
    const recipe = rules({ species: name, seed })
    const fp = foliageProfile(recipe) ?? {}
    const g = grow(recipe)
    const leafMaps = generateMaps(recipe, 'leaf')
    const albedo = leafMaps.albedo.image
    const contour043 = analyzeAlphaContour(albedo.data, albedo.width, albedo.height, Math.ceil(0.43 * 255))
    const contour050 = analyzeAlphaContour(albedo.data, albedo.width, albedo.height, Math.ceil(0.50 * 255))
    const uvArr = g.foliage.attributes.uv.array
    let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity
    for (let i = 0; i < uvArr.length; i += 2) {
      if (uvArr[i] < uMin) uMin = uvArr[i]
      if (uvArr[i] > uMax) uMax = uvArr[i]
      if (uvArr[i + 1] < vMin) vMin = uvArr[i + 1]
      if (uvArr[i + 1] > vMax) vMax = uvArr[i + 1]
    }
    specialRows.push({
      species: name,
      seed,
      family: `${recipe.shape}/${recipe.barkType}`,
      margin: recipe.margin,
      foliageProfile: fp,
      leaves: g.leaves,
      leafVertices: g.foliage.attributes.position.count,
      leafTriangles: g.foliage.index.count / 3,
      barkVertices: g.wood.attributes.position.count,
      barkTriangles: g.wood.index.count / 3,
      uvBounds: [+uMin.toFixed(4), +vMin.toFixed(4), +uMax.toFixed(4), +vMax.toFixed(4)],
      atlasSize: [albedo.width, albedo.height],
      contourAt043: contour043,
      contourAt050: contour050,
      leafAlbedoSha256: sha256(Buffer.from(albedo.data.buffer, albedo.data.byteOffset, albedo.data.byteLength)),
    })
  }
  console.log(`[Parti 48] measured special leaf: ${name} (seeds 1/7/42)`)
}
writeFileSync(join(outDir, 'special_7_leaves.jsonl'), specialRows.map(r => JSON.stringify(r)).join('\n') + '\n')

// (b) Re-classify ALL remaining trees against live PttRecipePresets.inl (229 baseline)
const live = parseLivePresets()
const uniqueTrees = new Map()
for (const s of speciesCatalog) {
  if (!s.isTree) continue
  if (!uniqueTrees.has(s.name)) uniqueTrees.set(s.name, s)
}
const fixtureIndex = buildTreeFixtureIndex()
const special7Set = new Set(special7)

const remRows = []
const jobCounts = new Map()
const assignJob = (job, species) => {
  if (!jobCounts.has(job)) jobCounts.set(job, { job, gain: 0, sampleSpecies: species })
  jobCounts.get(job).gain++
}

for (const [name, cat] of [...uniqueTrees.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
  if (live.has(name)) continue
  const r = rules({ species: name, seed: 1 })
  const fp = foliageProfile(r) ?? {}
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const inGrowJs = growText.includes(`'${name}'`) || growText.includes(`"${name}"`)
  const nb = nativeBark[name] ?? null
  const unicode = nonAsciiChars(name)

  const blockers = []
  if (special7Set.has(name)) blockers.push('special_7_leaf_features')
  if (!supportedShapes.has(r.shape)) blockers.push(`shape:${r.shape}`)
  if (!liveBarkTypes.has(r.barkType)) blockers.push(`bark:${r.barkType}`)
  if (r.shape === 'compound' && (fp.divided || fp.pinnae)) blockers.push('compound:bipinnate')
  if (r.shape === 'compound' && fp.bifoliate) blockers.push('compound:bifoliate')
  if (r.shape === 'oval' && fp.form && !supportedBladeForms.has(String(fp.form).toLowerCase())) {
    blockers.push(`blade_form:${fp.form}`)
  }
  if (r.shape === 'needle' && !/spruce/i.test(name)) blockers.push('conifer:non_spruce_needle')
  if (r.organ && r.organ !== 'native') blockers.push(`organ:${r.organ}`)
  if (r.arrangement === 'opposite') blockers.push('arrangement:opposite')
  if (r.habit && r.habit !== 'natural') blockers.push(`habit:${r.habit}`)
  if (r.branchCards && r.branchCards !== 'off') blockers.push(`branchCards:${r.branchCards}`)
  if (cw?.spire) blockers.push('crown:spire')
  if (cw?.tiers) blockers.push('crown:tiers')
  if (cw?.bole != null) blockers.push('crown:bole')
  if (inGrowJs) blockers.push('grow:species_custom')
  if (unicode.length > 0) blockers.push('name:non_ascii')

  const primaryJob = blockers[0] ?? 'ready_to_wire'
  assignJob(primaryJob, name)

  remRows.push({
    sourceId: cat.id,
    displayName: name,
    botanicalName: cat.botanicalName ?? '',
    family: `${r.shape}/${r.barkType}`,
    nativeBarkEntry: nb,
    inBroadleavesTable: Object.hasOwn(broadleaves, name),
    inGrowJs,
    primaryJob,
    blockers,
    existingFixturePath: fixtureIndex.get(name) ?? null,
  })
}

writeFileSync(join(outDir, 'remaining_477.jsonl'), remRows.map(r => JSON.stringify(r)).join('\n') + '\n')
const rankedJobs = [...jobCounts.values()].sort((a, b) => b.gain - a.gain)

const manifest = {
  generator,
  batch: 'Parti 48 (7 special leaves + 477 tree re-classification)',
  specialLeavesCount: special7.length,
  specialLeafRuns: specialRows.length,
  liveBaselineTrees: live.size,
  totalUniqueIsTree: uniqueTrees.size,
  remainingTrees: remRows.length,
  withExistingFixture: remRows.filter(r => r.existingFixturePath).length,
  rankedMutuallyExclusiveJobs: rankedJobs.slice(0, 15),
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`[Parti 48] DONE: specialRuns=${specialRows.length}, live=${live.size}, remaining=${remRows.length}`)
