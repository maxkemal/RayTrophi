// Parti 27: oval_bark — missing oval/lenticel (13), oval/mottled (13), oval/fine (11).
// Usage: node scripts/vegetation/ag23_28/part27_oval_bark.mjs
import { auditSpecies, exportBatch, getMissingTrees } from './common.mjs'

const { missing } = getMissingTrees()
const targetFamilies = new Set(['oval/lenticel', 'oval/mottled', 'oval/fine'])
const speciesList = missing
  .map(e => auditSpecies(e.name, e))
  .filter(a => targetFamilies.has(a.family))
  .map(a => a.species)

console.log(`PARTI 27 targets: ${speciesList.length}`)
exportBatch({
  batchName: 'Parti 27 (oval_bark)',
  outDirName: 'oval_bark',
  speciesList,
  seeds: [1, 7, 42],
})
