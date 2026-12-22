// Parti 25: oval_plate_block — missing oval/plate (14) and oval/block (13).
// Usage: node scripts/vegetation/ag23_28/part25_oval_plate_block.mjs
import { auditSpecies, exportBatch, getMissingTrees } from './common.mjs'

const { missing } = getMissingTrees()
const speciesList = missing
  .map(e => auditSpecies(e.name, e))
  .filter(a => a.family === 'oval/plate' || a.family === 'oval/block')
  .map(a => a.species)

console.log(`PARTI 25 targets: ${speciesList.length}`)
exportBatch({
  batchName: 'Parti 25 (oval_plate_block)',
  outDirName: 'oval_plate_block',
  speciesList,
  seeds: [1, 7, 42],
})
