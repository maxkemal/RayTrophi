// Runs one Parti 29–33 batch by bucket name using the shared ag23_28 exporter.
// Usage: node scripts/vegetation/ag29_33/run_batch.mjs <ready35|bark_only|arrangement|custom_growth|remaining_refs>
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { auditSpecies, exportBatch, fixtures, generator, repo } from '../ag23_28/common.mjs'
import { computePartition } from './partition.mjs'

const bucket = process.argv[2]
const batchLabels = {
  ready35: 'Parti 29 (ready35)',
  bark_only: 'Parti 30 (bark_only)',
  arrangement: 'Parti 31 (arrangement)',
  custom_growth: 'Parti 32 (custom_growth)',
  remaining_refs: 'Parti 33 (remaining_refs)',
}
if (!bucket || !Object.hasOwn(batchLabels, bucket)) {
  console.error('Usage: node run_batch.mjs <ready35|bark_only|arrangement|custom_growth|remaining_refs>')
  process.exit(1)
}

const p = computePartition()
if (!p.checks.ok) {
  console.error('Partition invariant check failed:', JSON.stringify(p.checks))
  process.exit(1)
}

const speciesList = p.buckets[bucket]
console.log(`[${batchLabels[bucket]}] targets=${speciesList.length}`)
const manifest = exportBatch({
  batchName: batchLabels[bucket],
  outDirName: bucket,
  speciesList,
  seeds: [1, 7, 42],
  includeRngTrace: false,
})

// Parti 31 requires one RNG trace sample for opposite/whorled arrangement
if (bucket === 'arrangement' && speciesList.length > 0) {
  const sampleSpecies = speciesList[0]
  const audit = auditSpecies(sampleSpecies)
  const tmpOut = join(fixtures, 'local', `arrangement_rng_sample_${audit.slug}`)
  mkdirSync(tmpOut, { recursive: true })
  try {
    execFileSync(
      process.execPath,
      [join(repo, 'scripts', 'vegetation', 'fixture.mjs'), '--species', sampleSpecies, '--seed', '1', '--out', tmpOut],
      { stdio: 'pipe' },
    )
    const trace = JSON.parse(readFileSync(join(tmpOut, 'trace.json'), 'utf8'))
    const sampleOut = join(fixtures, bucket, audit.slug, `${audit.slug}_seed1.rng_order.json`)
    writeFileSync(
      sampleOut,
      JSON.stringify(
        {
          generator,
          species: sampleSpecies,
          seed: 1,
          arrangement: audit.arrangement,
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
    console.log(`[${batchLabels[bucket]}] RNG sample written for ${sampleSpecies}: streams=${trace.rng.length}, limbs=${trace.limbs.length}`)
  } finally {
    rmSync(tmpOut, { recursive: true, force: true })
  }
}

console.log(`[${batchLabels[bucket]}] DONE: total=${manifest.totalSpecies}, ready=${manifest.readyCount}, errors=${manifest.errorCount}`)
