// Parti 24: compound_ref — exports ALL 9 Parti 22 species despite blockers,
// including seed 1 instrumented RNG consumption order (seed1.rng_order.json).
// Usage: node scripts/vegetation/ag23_28/part24_compound_ref.mjs
import { exportBatch } from './common.mjs'

const speciesList = [
  'African Locust Bean',
  'Camel Thorn',
  'Pacara Earpod Tree',
  'Parapiptadenia rigida',
  'Velvet Mesquite',
  'Hanging Pod Tree',
  'Hymenaea stigonocarpa',
  'Kentucky Coffeetree',
  'Red Angelim',
]

exportBatch({
  batchName: 'Parti 24 (compound_ref)',
  outDirName: 'compound_ref',
  speciesList,
  seeds: [1, 7, 42],
  includeRngTrace: true,
})
