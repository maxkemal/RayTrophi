// Parti 28: frond_ringed — all 25 missing frond/ringed palm species.
// Usage: node scripts/vegetation/ag23_28/part28_frond_ringed.mjs
import { auditSpecies, exportBatch, getMissingTrees } from './common.mjs'

const { missing } = getMissingTrees()
const speciesList = missing
  .map(e => auditSpecies(e.name, e))
  .filter(a => a.family === 'frond/ringed')
  .map(a => a.species)

console.log(`PARTI 28 targets: ${speciesList.length}`)
exportBatch({
  batchName: 'Parti 28 (frond_ringed)',
  outDirName: 'frond_ringed',
  speciesList,
  seeds: [1, 7, 42],
})
