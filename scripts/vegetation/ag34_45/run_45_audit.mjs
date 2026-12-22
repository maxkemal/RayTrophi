// Parti 45: Full union & integrity audit for Parti 34–45.
// Verifies: 35–42 = 1,052, 43–44 = 511, union = 1,563 unique sourceIds, 0 dupes.
// Reports collisions (Daisy, Lady Fern), valid/approx/pending preset counts, and
// top 10 mutually exclusive engine jobs (no species double-counted!).
// Usage: node scripts/vegetation/ag34_45/run_45_audit.mjs
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { ag34Root, frozen34, generator } from './common.mjs'

const outDir = join(ag34Root, '45')
mkdirSync(outDir, { recursive: true })

const nonTreeBatches = ['35', '36', '37', '38', '39', '40', '41', '42']
const treeBatches = ['43', '44']

const seenIds = new Set()
const duplicates = []
const batchStats = {}
let nonTreeTotal = 0
let treeTotal = 0
let totalExactPresets = 0
let totalApproxPresets = 0
let totalPending = 0
let totalValidationErrors = 0
const collisions = []
const allEntries = []

for (const b of [...nonTreeBatches, ...treeBatches]) {
  const m = JSON.parse(readFileSync(join(ag34Root, b, 'manifest.json'), 'utf8'))
  const lines = readFileSync(join(ag34Root, b, 'entries.jsonl'), 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l))

  for (const e of lines) {
    if (seenIds.has(e.sourceId)) duplicates.push({ batch: b, sourceId: e.sourceId, name: e.displayName })
    seenIds.add(e.sourceId)
    if (e.localNameCollision) {
      collisions.push({
        batch: b,
        sourceId: e.sourceId,
        displayName: e.displayName,
        botanicalName: e.botanicalName,
        kind: e.kind,
        proposedKey: `${e.kind}:${e.sourceId}`,
      })
    }
    allEntries.push({ batch: b, ...e })
  }

  if (nonTreeBatches.includes(b)) {
    nonTreeTotal += lines.length
    totalExactPresets += m.exactPresetCount ?? 0
    totalApproxPresets += m.approxPresetCount ?? 0
    totalPending += m.pendingEngineCount ?? 0
    totalValidationErrors += m.validationErrors ?? 0
  } else {
    treeTotal += lines.length
  }
  batchStats[b] = { count: lines.length, manifest: m }
}

// Mutually exclusive top 10 engine jobs (assign each pending/blocked entry to EXACTLY ONE primary job)
const exclusiveBuckets = new Map()
const assign = (job, e) => {
  if (!exclusiveBuckets.has(job)) {
    exclusiveBuckets.set(job, { job, gain: 0, sampleSpecies: e.displayName, batch: e.batch })
  }
  exclusiveBuckets.get(job).gain++
}

for (const e of allEntries) {
  if (e.mapping === 'approx' || e.mapping === 'exact') continue
  if (e.batch === '44' && e.readyWithCurrent195Cpp) {
    assign('tree_ready_195_catalog_wiring', e)
  } else if (e.batch === '43') {
    assign('australian_crown_scaffold_port', e)
  } else if (e.batch === '44') {
    const fb = e.firstBlocker ?? 'other_tree_blocker'
    assign(`tree:${fb}`, e)
  } else if (['grass', 'flower', 'shrub', 'fern'].includes(e.kind)) {
    assign(`native_expand:${e.kind}`, e)
  } else {
    assign(`new_generator:${e.kind}`, e)
  }
}

const top10EngineJobs = [...exclusiveBuckets.values()]
  .sort((a, b) => b.gain - a.gain)
  .slice(0, 10)

const audit = {
  generator,
  batch: 'Parti 45 (final audit)',
  frozenSourceIds: Object.values(frozen34.batches).flat().length,
  nonTreeTotal,
  treeTotal,
  unionTotal: seenIds.size,
  duplicateCount: duplicates.length,
  duplicates,
  collisions,
  presetSummary: {
    exactPresets: totalExactPresets,
    approxPresets: totalApproxPresets,
    pendingEngine: totalPending,
    validationErrors: totalValidationErrors,
  },
  top10MutuallyExclusiveEngineJobs: top10EngineJobs,
  checksPass:
    nonTreeTotal === 1052 &&
    treeTotal === 511 &&
    seenIds.size === 1563 &&
    duplicates.length === 0 &&
    totalValidationErrors === 0,
}

writeFileSync(join(outDir, 'audit.json'), JSON.stringify(audit, null, 2) + '\n')
writeFileSync(
  join(outDir, 'manifest.json'),
  JSON.stringify(
    {
      generator,
      batch: 'Parti 45',
      checksPass: audit.checksPass,
      nonTreeTotal,
      treeTotal,
      unionTotal: seenIds.size,
      duplicateCount: duplicates.length,
      exactPresets: totalExactPresets,
      approxPresets: totalApproxPresets,
      validationErrors: totalValidationErrors,
    },
    null,
    2,
  ) + '\n',
)

console.log(
  `PARTI 45 AUDIT: nonTree=${nonTreeTotal}, tree=${treeTotal}, union=${seenIds.size}, dupes=${duplicates.length}, approxPresets=${totalApproxPresets}, valErr=${totalValidationErrors}, PASS=${audit.checksPass}`,
)
console.log('TOP 10 MUTUALLY EXCLUSIVE ENGINE JOBS:')
for (const j of top10EngineJobs) {
  console.log(`  - ${j.job}: +${j.gain} (sample: ${j.sampleSpecies}, batch ${j.batch})`)
}
