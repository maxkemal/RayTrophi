// Parti 23: missing_v2 — complete machine-readable audit of all 609 missing
// trees (706 unique speciesCatalog.isTree minus 97 live PttRecipePresets.inl).
// Usage: node scripts/vegetation/ag23_28/part23_missing_v2.mjs
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { auditSpecies, fixtures, generator, getMissingTrees } from './common.mjs'

const outRoot = join(fixtures, 'missing_v2')
mkdirSync(outRoot, { recursive: true })

const { uniqueCount, liveCount, missing } = getMissingTrees()
const audited = missing.map(entry => auditSpecies(entry.name, entry))

const byFamily = {}
const byFirstBlocker = {}
const byCluster = {}
const readySpecies = []

for (const row of audited) {
  if (!byFamily[row.family]) {
    byFamily[row.family] = { family: row.family, total: 0, ready: 0, blockers: {} }
  }
  byFamily[row.family].total++
  if (row.ready) {
    byFamily[row.family].ready++
    readySpecies.push({
      species: row.species,
      botanicalName: row.botanicalName,
      slug: row.slug,
      family: row.family,
      inBroadleavesTable: row.inBroadleavesTable,
      margin: row.margin,
    })
  } else {
    const fb = row.firstBlocker ?? 'unknown'
    byFirstBlocker[fb] = (byFirstBlocker[fb] ?? 0) + 1
    byFamily[row.family].blockers[fb] = (byFamily[row.family].blockers[fb] ?? 0) + 1
  }
  for (const c of row.clusters) {
    if (!byCluster[c]) byCluster[c] = { cluster: c, count: 0, singleBlockerUnlocks: 0, sampleSpecies: [] }
    byCluster[c].count++
    if (row.clusters.length === 1) byCluster[c].singleBlockerUnlocks++
    if (byCluster[c].sampleSpecies.length < 8) byCluster[c].sampleSpecies.push(row.species)
  }
}

const top10SharedJobs = Object.values(byCluster)
  .sort((a, b) => b.count - a.count || b.singleBlockerUnlocks - a.singleBlockerUnlocks)
  .slice(0, 10)

const familySummary = Object.values(byFamily)
  .sort((a, b) => b.total - a.total || a.family.localeCompare(b.family))

const dump = {
  generator,
  batch: 'Parti 23 (missing_v2)',
  totalUniqueIsTree: uniqueCount,
  livePresetsDecoded: liveCount,
  missingCount: audited.length,
  readyCount: readySpecies.length,
  top10SharedJobs,
  readySpecies,
  familySummary,
  firstBlockerSummary: Object.entries(byFirstBlocker)
    .sort((a, b) => b[1] - a[1])
    .map(([blocker, count]) => ({ blocker, count })),
  species: audited,
}
writeFileSync(join(outRoot, 'missing_v2.json'), JSON.stringify(dump, null, 2) + '\n')

const manifest = {
  generator,
  batch: 'Parti 23 (missing_v2)',
  totalUniqueIsTree: uniqueCount,
  livePresetsDecoded: liveCount,
  missingCount: audited.length,
  readyCount: readySpecies.length,
  top10SharedJobs,
  familyCount: familySummary.length,
  outputFile: 'missing_v2.json',
}
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')

console.log(`PARTI 23 COMPLETE: unique=${uniqueCount}, live=${liveCount}, missing=${audited.length}, ready=${readySpecies.length}`)
console.log('TOP 10 SHARED JOBS:')
for (const j of top10SharedJobs) {
  console.log(`  - ${j.cluster}: touches=${j.count}, singleBlockerUnlocks=${j.singleBlockerUnlocks}`)
}
