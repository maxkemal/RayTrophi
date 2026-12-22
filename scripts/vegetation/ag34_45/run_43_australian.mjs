// Parti 43: Remaining 66 Australian crown trees (first Parti 30's 37, then other 29).
// Uses Blackwood as an audit sample ONLY (NOT counted in the 66).
// Groups by exact crown model (arms, height, reach, drop, bend, basal, fill) and
// links directly to existing historical fixtures without re-generating them.
// Usage: node scripts/vegetation/ag34_45/run_43_australian.mjs
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  ag34Root,
  australianCrowns,
  buildTreeFixtureIndex,
  eucalypts,
  fixtures,
  frozen34,
  generator,
  liveBarkTypes,
  nativeBark,
  rules,
  supportedShapes,
} from './common.mjs'

const outDir = join(ag34Root, '43')
mkdirSync(outDir, { recursive: true })

const items = frozen34.batches['43'] ?? []
const fixtureIndex = buildTreeFixtureIndex()

// Identify which of the 66 were in Parti 30 (bark_only)
const barkOnlySet = new Set(
  JSON.parse(readFileSync(join(fixtures, 'bark_only', 'manifest.json'), 'utf8'))
    .exportedSpecies.map(r => r.species),
)

// Order: first the 37 in Parti 30, then the remaining 29
const ordered = [
  ...items.filter(i => barkOnlySet.has(i.name)),
  ...items.filter(i => !barkOnlySet.has(i.name)),
]

function crownKey(cw) {
  return JSON.stringify({
    arms: cw.arms,
    height: cw.height,
    reach: cw.reach,
    drop: cw.drop,
    bend: cw.bend,
    basal: !!cw.basal,
    fill: !!cw.fill,
  })
}

const modelMap = new Map()
const entries = []

for (const item of ordered) {
  const cw = australianCrowns[item.name]
  const isEucalypt = !!eucalypts[item.name]
  const r = rules({ species: item.name, seed: 1 })
  const key = crownKey(cw)
  if (!modelMap.has(key)) {
    modelMap.set(key, {
      modelId: `au_crown_${modelMap.size + 1}`,
      spec: JSON.parse(key),
      count: 0,
      sampleSpecies: item.name,
      species: [],
    })
  }
  const grp = modelMap.get(key)
  grp.count++
  grp.species.push(item.name)

  const blockers = []
  if (!supportedShapes.has(r.shape)) blockers.push(`shape:${r.shape}`)
  if (!liveBarkTypes.has(r.barkType)) blockers.push(`bark:${r.barkType}`)
  if (r.organ !== 'native') blockers.push(`organ:${r.organ}`)
  if (r.arrangement === 'opposite') blockers.push('arrangement:opposite')

  entries.push({
    sourceId: item.id,
    displayName: item.name,
    botanicalName: item.botanicalName ?? '',
    kind: 'tree',
    inParti30BarkOnly: barkOnlySet.has(item.name),
    isEucalypt,
    family: `${r.shape}/${r.barkType}`,
    nativeBarkEntry: nativeBark[item.name] ?? null,
    crownModelId: grp.modelId,
    crownParams: cw,
    adultLength: cw.adultLength ?? null,
    usesGumScaffold: isEucalypt,
    usesGumSkin: isEucalypt && ['smooth', 'spotted', 'scribbly', 'ribbon', 'mottled'].includes(r.barkType),
    leafOrientation: isEucalypt ? 'pendulous_edge_on_gum_spray' : 'standard',
    existingFixturePath: fixtureIndex.get(item.name) ?? null,
    blockers,
  })
}

// Blackwood audit sample (explicitly NOT counted in 66)
const bwCrown = australianCrowns['Blackwood']
const bwRules = rules({ species: 'Blackwood', seed: 1 })
const blackwoodAudit = {
  generator,
  species: 'Blackwood',
  countedInParti43: false,
  family: `${bwRules.shape}/${bwRules.barkType}`,
  crownModel: bwCrown,
  isEucalypt: !!eucalypts['Blackwood'],
  existingFixturePath: fixtureIndex.get('Blackwood') ?? null,
  note: 'Audit reference only; excluded from the 66 Parti 43 count per task contract.',
}

writeFileSync(join(outDir, 'entries.jsonl'), entries.map(e => JSON.stringify(e)).join('\n') + '\n')
writeFileSync(join(outDir, 'crown_models.json'), JSON.stringify([...modelMap.values()], null, 2) + '\n')
writeFileSync(join(outDir, 'blackwood_audit.json'), JSON.stringify(blackwoodAudit, null, 2) + '\n')

const manifest = {
  generator,
  batch: 'Parti 43 (Australian crowns)',
  totalTrees: entries.length,
  inParti30BarkOnly: entries.filter(e => e.inParti30BarkOnly).length,
  otherAustralian: entries.filter(e => !e.inParti30BarkOnly).length,
  eucalyptCount: entries.filter(e => e.isEucalypt).length,
  distinctCrownModels: modelMap.size,
  withExistingFixture: entries.filter(e => e.existingFixturePath).length,
  blackwoodCountedIn66: false,
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')

console.log(
  `PARTI 43 COMPLETE: total=${manifest.totalTrees} (p30=${manifest.inParti30BarkOnly}, other=${manifest.otherAustralian}), models=${manifest.distinctCrownModels}, fixturesLinked=${manifest.withExistingFixture}`,
)
