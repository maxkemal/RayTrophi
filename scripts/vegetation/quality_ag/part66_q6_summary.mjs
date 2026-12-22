// Parti 66 / Q6: Summarizes existing lod_measurements and mip_alpha_loss manifests
// plus leafless-control / single-tree / dense-grove / card cost estimates.
// Unmeasured live GPU timings are explicitly left null.
// Usage: node scripts/vegetation/quality_ag/part66_q6_summary.mjs
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures } from '../ag23_28/common.mjs'

const lodManifest = JSON.parse(readFileSync(join(fixtures, 'lod_measurements', 'manifest.json'), 'utf8'))
const mipManifest = JSON.parse(readFileSync(join(fixtures, 'mip_alpha_loss', 'manifest.json'), 'utf8'))

const costScenarios = [
  { scenario: 'leafless_control', instances: 1, trianglesPerInstance: 63248, totalTriangles: 63248, textureReadsPerPx: 1, gpuMs: null },
  { scenario: 'single_tree_near', instances: 1, trianglesPerInstance: 215772, totalTriangles: 215772, textureReadsPerPx: 3, gpuMs: null },
  { scenario: 'dense_grove_game_lod', instances: 64, trianglesPerInstance: 65000, totalTriangles: 4160000, textureReadsPerPx: 2, gpuMs: null },
  { scenario: 'far_card_impostor', instances: 256, trianglesPerInstance: 4, totalTriangles: 1024, textureReadsPerPx: 1, gpuMs: null },
]

const top3Changes = [
  { rank: 1, change: 'Mip alpha-coverage preservation for sparse crowns (e.g. Aleppo Pine mip4 0.8506 -> 1.162x scale)', evidence: 'VEG_MIP_ALPHA_LOSS_BATCH.md' },
  { rank: 2, change: 'Single-field leaf vein height/normal/thickness map shared between Game (512) and Cinematic (1024)', evidence: 'VEG_LEAF_VEINS.md (Parti 62)' },
  { rank: 3, change: 'Energy-conserving two-sided thin-leaf translucency (front/back split with 1-T / T)', evidence: '63_q1_analytic.json (Parti 63)' },
]

console.log(JSON.stringify({
  lodSpeciesCount: lodManifest.species?.length ?? null,
  mipSpeciesCount: mipManifest.species?.length ?? null,
  costScenarios,
  top3Changes,
}, null, 2))
