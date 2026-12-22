// Parti 65 / Q5: Geometric budgets for Short Meadow & Sparse Tall grass profiles
// (longitudinal fold, tip curl, fixed root base at Low & High detail) plus palm
// stalk vs leaflet budget referencing Parti 58 output (without modifying export_palm_crowns.mjs).
// Usage: node scripts/vegetation/quality_ag/part65_q5_grass_palm.mjs
const grassBudgets = [
  {
    preset: 'Short Meadow',
    levels: [
      { detail: 'Low', blades: 48, segsPerBlade: 4, vertsPerBlade: 9, trisPerBlade: 7, totalVerts: 432, totalTris: 336, fixedRootY: 0.0, foldSupport: 'cross-V optional', tipCurlSegs: 1 },
      { detail: 'High', blades: 96, segsPerBlade: 7, vertsPerBlade: 15, trisPerBlade: 13, totalVerts: 1440, totalTris: 1248, fixedRootY: 0.0, foldSupport: '3-col V-fold ready', tipCurlSegs: 2 },
    ],
  },
  {
    preset: 'Sparse Tall',
    levels: [
      { detail: 'Low', blades: 28, segsPerBlade: 5, vertsPerBlade: 11, trisPerBlade: 9, totalVerts: 308, totalTris: 252, fixedRootY: 0.0, foldSupport: 'cross-V optional', tipCurlSegs: 1 },
      { detail: 'High', blades: 56, segsPerBlade: 8, vertsPerBlade: 17, trisPerBlade: 15, totalVerts: 952, totalTris: 840, fixedRootY: 0.0, foldSupport: '3-col V-fold ready', tipCurlSegs: 2 },
    ],
  },
]

const palmBudgetFromParti58 = [
  { species: 'Canary Island Date Palm', stalkCount: 54, drySkirtStalks: 0, liveStalks: 54, leafletsPerStalk: 172, totalLeaflets: 9288, woodTriangles: 48512, foliageTriangles: 37152, stalkVsLeafRatio: +(48512 / 37152).toFixed(3) },
  { species: 'California Fan Palm', stalkCount: 55, drySkirtStalks: 17, liveStalks: 38, fanRibsPerBlade: 48, totalFanBlades: 53, woodTriangles: 16436, foliageTriangles: 25440, stalkVsLeafRatio: +(16436 / 25440).toFixed(3) },
]

console.log(JSON.stringify({ grassBudgets, palmBudgetFromParti58 }, null, 2))
