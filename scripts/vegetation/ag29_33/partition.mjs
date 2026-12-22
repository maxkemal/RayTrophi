// Computes the disjoint priority partition of the remaining 476 species from
// historical Parti 23 missing_v2.json minus Parti 24–28 manifests.
// Does NOT modify missing_v2.json or any existing fixture directory.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures } from '../ag23_28/common.mjs'

export const priorBatches = [
  'compound_ref',
  'oval_plate_block',
  'pine_mix',
  'oval_bark',
  'frond_ringed',
]

export function computePartition() {
  const mv2 = JSON.parse(readFileSync(join(fixtures, 'missing_v2', 'missing_v2.json'), 'utf8'))
  const allMissing = mv2.species
  const allMissingNames = new Set(allMissing.map(s => s.species))

  const priorSet = new Set()
  const priorDuplicates = []
  for (const dir of priorBatches) {
    const manifest = JSON.parse(readFileSync(join(fixtures, dir, 'manifest.json'), 'utf8'))
    for (const row of manifest.exportedSpecies) {
      if (priorSet.has(row.species)) priorDuplicates.push({ dir, species: row.species })
      priorSet.add(row.species)
    }
  }

  const remaining = allMissing.filter(s => !priorSet.has(s.species))
  const ready35 = []
  const barkOnly = []
  const arrangement = []
  const customGrowth = []
  const remainingRefs = []

  for (const s of remaining) {
    const blockers = s.blockers ?? []
    if (s.ready) {
      ready35.push(s.species)
    } else if (blockers.length === 1 && blockers[0].startsWith('bark:')) {
      barkOnly.push(s.species)
    } else if (blockers.some(b => b.startsWith('arrangement:'))) {
      arrangement.push(s.species)
    } else if (blockers.includes('grow:species_custom') || s.inGrowJs) {
      customGrowth.push(s.species)
    } else {
      remainingRefs.push(s.species)
    }
  }

  const buckets = {
    ready35,
    bark_only: barkOnly,
    arrangement,
    custom_growth: customGrowth,
    remaining_refs: remainingRefs,
  }

  // Strict disjointness & completeness check
  const seen = new Set(priorSet)
  const dupes = [...priorDuplicates]
  for (const [bname, list] of Object.entries(buckets)) {
    for (const name of list) {
      if (seen.has(name)) dupes.push({ bucket: bname, species: name })
      seen.add(name)
    }
  }
  const missingFromUnion = [...allMissingNames].filter(n => !seen.has(n))
  const extraInUnion = [...seen].filter(n => !allMissingNames.has(n))

  return {
    totalMissing: allMissing.length,
    priorCount: priorSet.size,
    remainingCount: remaining.length,
    buckets,
    checks: {
      unionSize: seen.size,
      duplicates: dupes,
      missingFromUnion,
      extraInUnion,
      ok: dupes.length === 0 && missingFromUnion.length === 0 && extraInUnion.length === 0 && seen.size === allMissing.length,
    },
  }
}

if (process.argv[1]?.endsWith('partition.mjs')) {
  const p = computePartition()
  console.log(`totalMissing=${p.totalMissing}, prior=${p.priorCount}, remaining=${p.remainingCount}, ok=${p.checks.ok}`)
  for (const [k, v] of Object.entries(p.buckets)) {
    console.log(`  ${k}: ${v.length}`)
  }
  if (!p.checks.ok) {
    console.error('CHECK FAILED:', JSON.stringify(p.checks, null, 2))
    process.exit(1)
  }
}
