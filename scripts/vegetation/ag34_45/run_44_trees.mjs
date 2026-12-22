// Parti 44: Re-classifies ALL 445 remaining non-Australian trees against TODAY's
// live 195-tree C++ capabilities (PttBark 16 bark types, supported shapes/forms).
// Links directly to existing historical fixtures without re-generating them.
// Usage: node scripts/vegetation/ag34_45/run_44_trees.mjs
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  ag34Root,
  buildTreeFixtureIndex,
  foliageProfile,
  frozen34,
  generator,
  growText,
  liveBarkTypes,
  nativeBark,
  nonAsciiChars,
  rules,
  supportedBladeForms,
  supportedShapes,
  woodlandCrowns,
} from './common.mjs'

const outDir = join(ag34Root, '44')
mkdirSync(outDir, { recursive: true })

const items = frozen34.batches['44'] ?? []
const fixtureIndex = buildTreeFixtureIndex()

const entries = []
const newlyUnlockableByFamily = {}
const blockerCounts = {}

for (const item of items) {
  const name = item.name
  const r = rules({ species: name, seed: 1 })
  const fp = foliageProfile(r) ?? {}
  const cw = Object.hasOwn(woodlandCrowns, name) ? woodlandCrowns[name] : null
  const nb = nativeBark[name] ?? null
  const inGrowJs = growText.includes(`'${name}'`) || growText.includes(`"${name}"`)
  const unicode = nonAsciiChars(name)

  const blockers = []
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

  const family = `${r.shape}/${r.barkType}`
  const readyNow = blockers.length === 0
  if (readyNow) {
    newlyUnlockableByFamily[family] = (newlyUnlockableByFamily[family] ?? 0) + 1
  } else {
    const fb = blockers[0]
    blockerCounts[fb] = (blockerCounts[fb] ?? 0) + 1
  }

  entries.push({
    sourceId: item.id,
    displayName: name,
    botanicalName: item.botanicalName ?? '',
    kind: 'tree',
    family,
    nativeBarkEntry: nb,
    inGrowJs,
    readyWithCurrent195Cpp: readyNow,
    firstBlocker: blockers[0] ?? null,
    blockers,
    existingFixturePath: fixtureIndex.get(name) ?? null,
  })
}

writeFileSync(join(outDir, 'entries.jsonl'), entries.map(e => JSON.stringify(e)).join('\n') + '\n')

const manifest = {
  generator,
  batch: 'Parti 44 (remaining trees re-classified against 195-tree baseline)',
  totalTrees: entries.length,
  readyWithCurrent195Cpp: entries.filter(e => e.readyWithCurrent195Cpp).length,
  blockedCount: entries.filter(e => !e.readyWithCurrent195Cpp).length,
  withExistingFixture: entries.filter(e => e.existingFixturePath).length,
  newlyUnlockableByFamily: Object.entries(newlyUnlockableByFamily)
    .sort((a, b) => b[1] - a[1])
    .map(([family, count]) => ({ family, count })),
  topFirstBlockers: Object.entries(blockerCounts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 15)
    .map(([blocker, count]) => ({ blocker, count })),
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')

console.log(
  `PARTI 44 COMPLETE: total=${manifest.totalTrees}, readyNow=${manifest.readyWithCurrent195Cpp}, blocked=${manifest.blockedCount}, fixturesLinked=${manifest.withExistingFixture}`,
)
