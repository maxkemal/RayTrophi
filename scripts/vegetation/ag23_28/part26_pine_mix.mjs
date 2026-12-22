// Parti 26: pine_mix — missing pine/plate (14), pine/furrowed (11), pine/block (10).
// Usage: node scripts/vegetation/ag23_28/part26_pine_mix.mjs
import { auditSpecies, exportBatch, getMissingTrees } from './common.mjs'

const { missing } = getMissingTrees()
const targetFamilies = new Set(['pine/plate', 'pine/furrowed', 'pine/block'])
const speciesList = missing
  .map(e => auditSpecies(e.name, e))
  .filter(a => targetFamilies.has(a.family))
  .map(a => a.species)

console.log(`PARTI 26 targets: ${speciesList.length}`)
exportBatch({
  batchName: 'Parti 26 (pine_mix)',
  outDirName: 'pine_mix',
  speciesList,
  seeds: [1, 7, 42],
})
