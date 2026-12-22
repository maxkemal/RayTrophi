// Parti 63 / Q1: Offline analytic energy-conservation reference for a thin two-sided leaf.
// Separates reflected vs transmitted diffuse energy across front/back light,
// incidence angles 0/45/85 deg, flipped normal, and T in {0, 0.25, 0.5, 1.0}.
// NOTE: Analytic expected JSON only — NOT a live GPU/renderer measurement!
// Usage: node scripts/vegetation/quality_ag/part63_q1_analytic.mjs
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const outDir = 'docs/dev/VEG_AG_Q63_66'
mkdirSync(outDir, { recursive: true })

const anglesDeg = [0, 45, 85]
const transmissions = [0.0, 0.25, 0.5, 1.0]
const albedo = 0.5 // representative linear leaf diffuse albedo
const rows = []

for (const T of transmissions) {
  for (const deg of anglesDeg) {
    const cosTheta = Math.cos((deg * Math.PI) / 180)
    for (const side of ['front', 'back']) {
      for (const normalFlipped of [false, true]) {
        const effNdotL = side === 'front' ? (normalFlipped ? -cosTheta : cosTheta) : (normalFlipped ? cosTheta : -cosTheta)
        // Energy-conserving thin Lambertian sheet: total = albedo * |N.L| / PI
        const absNdotL = Math.abs(effNdotL)
        const base = (albedo * absNdotL) / Math.PI
        const reflected = +(base * (1.0 - T)).toFixed(6)
        const transmitted = +(base * T).toFixed(6)
        const total = +(reflected + transmitted).toFixed(6)
        rows.push({
          side,
          angleDeg: deg,
          normalFlipped,
          T,
          albedo,
          cosTheta: +cosTheta.toFixed(6),
          reflectedDiffuse: reflected,
          transmittedDiffuse: transmitted,
          totalEnergy: total,
          conserved: Math.abs(total - base) < 1e-5,
        })
      }
    }
  }
}

const payload = {
  kind: 'analytic_expected_reference_only_not_gpu_measurement',
  note: 'Two-sided thin leaf diffuse energy split: reflected = (albedo * |N.L| / pi) * (1 - T), transmitted = (albedo * |N.L| / pi) * T. Recipe 0..3 translucency values are NOT treated as direct probabilities.',
  albedo,
  anglesDeg,
  transmissions,
  rowCount: rows.length,
  allConserved: rows.every(r => r.conserved),
  rows,
}
writeFileSync(join(outDir, '63_q1_analytic.json'), JSON.stringify(payload, null, 2) + '\n')
console.log(`PARTI 63 COMPLETE: rows=${rows.length}, allConserved=${payload.allConserved}`)
