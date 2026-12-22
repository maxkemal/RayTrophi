// Runs one non-tree batch (35, 36, 37, 38, 39, 40, 41, 42) from frozen Parti 34 manifest.
// Writes:
//   tests/vegetation_fixtures/ag34_45/<batch>/entries.jsonl
//   tests/vegetation_fixtures/ag34_45/<batch>/approx_presets.jsonl (when applicable)
//   tests/vegetation_fixtures/ag34_45/<batch>/presets.jsonl (exact mappings only)
//   tests/vegetation_fixtures/ag34_45/<batch>/manifest.json
// Usage: node scripts/vegetation/ag34_45/run_non_tree.mjs <35|36|37|38|39|40|41|42>
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  ag34Root,
  bushLeaves,
  bushes,
  catalogById,
  clamp,
  fernCover,
  frozen34,
  generator,
  nature,
  normalizeHex,
  plantCover,
  plantRowByName,
  plantVariants,
  roundNum,
  validatePreset,
} from './common.mjs'

const batchNum = process.argv[2]
if (!batchNum || !['35', '36', '37', '38', '39', '40', '41', '42'].includes(batchNum)) {
  console.error('Usage: node run_non_tree.mjs <35|36|37|38|39|40|41|42>')
  process.exit(1)
}

const items = frozen34.batches[batchNum] ?? []
const outDir = join(ag34Root, batchNum)
mkdirSync(outDir, { recursive: true })

// Upstream source file & generator function attribution by kind/origin
function dispatchInfo(item) {
  const name = item.name
  const nat = nature[name]
  const fern = fernCover[name]
  const bush = bushes[name]
  const cov = plantCover[name]
  if (fern) {
    return {
      sourceFile: 'src/plants/ferns.js',
      generatorFn: 'fernGeometry (src/plants/fern-geometry.js)',
      pathKind: 'procedural_geometry',
      unit: 'metres (frond clump)',
    }
  }
  if (bush) {
    return {
      sourceFile: 'src/plants/bushes.js',
      generatorFn: 'woodyShrub / shrub (src/plants/shrub.js)',
      pathKind: 'procedural_geometry',
      unit: 'metres (multi-stem shrub)',
    }
  }
  if (item.kind === 'grass') {
    return {
      sourceFile: cov ? 'src/plants/tussock.js / meadow.js' : 'src/plants/catalog.js',
      generatorFn: 'drawMeadow / draw (src/plants/tussock.js)',
      pathKind: cov ? 'procedural_geometry' : 'card',
      unit: 'metres (unit tuft height)',
    }
  }
  if (item.kind === 'flower') {
    return {
      sourceFile: 'src/plants/flowers.js',
      generatorFn: 'drawFlower / inflorescences.js',
      pathKind: 'procedural_geometry',
      unit: 'metres (flower stem/clump)',
    }
  }
  if (item.kind === 'crop') {
    return {
      sourceFile: 'src/plants/crops.js',
      generatorFn: 'cropGeometry (src/plants/crop-geometry.js)',
      pathKind: 'procedural_geometry',
      unit: 'metres (growth stages)',
    }
  }
  if (nat) {
    const fileByKind = {
      cactus: 'src/nature/arid.js',
      succulent: 'src/nature/arid.js',
      bamboo: 'src/nature/geometry.js',
      tropical: 'src/nature/geometry.js',
      moss: 'src/nature/carpets.js',
      liverwort: 'src/nature/carpets.js',
      marine: 'src/nature/reef.js / tideline.js',
      aquatic: 'src/nature/water.js / madagascar-water.js',
      marsh: 'src/nature/marsh.js',
      climber: 'src/nature/thicket.js',
      epiphyte: 'src/nature/epiphytes.js / ecuador-epiphytes.js',
      scrub: 'src/nature/brush.js',
      herb: 'src/nature/edible.js / garden.js',
      plantation: 'src/nature/edible.js',
      ornamental: 'src/nature/garden.js',
      carnivorous: 'src/nature/collections.js',
      berry: 'src/nature/edible.js',
    }
    return {
      sourceFile: fileByKind[item.kind] ?? 'src/nature/catalog.js',
      generatorFn: `natureDraw[${nat.form ?? item.kind}]`,
      pathKind: ['moss', 'liverwort', 'marine'].includes(item.kind) ? 'special_material' : 'procedural_geometry',
      unit: 'metres',
    }
  }
  return {
    sourceFile: 'src/plants/catalog.js',
    generatorFn: `${item.kind}Draw`,
    pathKind: 'procedural_geometry',
    unit: 'metres',
  }
}

function buildApproxPreset(item, cat, cov, bush, fern) {
  const kind = item.kind
  if (kind === 'grass') {
    const h = cov?.height ?? 0.55
    const cnt = cov?.count ?? 48
    const size = cov?.size ?? 0.03
    const leafCol = normalizeHex(cov?.leaf ?? '#5b8a3c')
    const tipCol = normalizeHex(cov?.tips ?? '#9db85c')
    const baseSpecies = h >= 0.85 ? 'Sparse Tall' : h >= 0.35 ? 'Short Meadow' : 'Flat Lawn'
    const parameters = {
      bladeCount: Math.round(clamp(cnt * 2.0, 24, 512)),
      clumpRadius: roundNum(clamp(h * 0.22, 0.05, 0.65)),
      bladeHeight: roundNum(clamp(h, 0.08, 2.5)),
      heightVariation: roundNum(clamp(0.28 + (cov?.form === 'paramo' ? 0.14 : 0.04), 0.1, 0.7)),
      bladeWidth: roundNum(clamp(size * 0.38, 0.004, 0.08)),
      widthVariation: 0.22,
      bend: roundNum(clamp((cov?.arch ?? 0.35) * 1.4, 0.12, 1.45)),
      bendVariation: 0.25,
      tilt: roundNum(clamp(0.22 + (item.id % 5) * 0.04, 0.08, 0.85)),
      tiltSpread: 0.28,
      taper: 0.82,
      rootColor: leafCol,
      tipColor: tipCol,
    }
    return {
      sourceId: item.id,
      displayName: item.name,
      baseSpecies,
      parameters,
      mapping: 'approx',
      limitations: ['seedhead/plume geometry not modeled by GrassTuft; blade clump height/width/bend/colors mapped'],
    }
  }
  if (kind === 'flower') {
    const h = cov?.height ?? 0.45
    const leafCol = normalizeHex(cov?.leaf ?? '#4e7c38')
    const tipCol = normalizeHex(cov?.tips ?? '#e8d84a')
    const baseSpecies = /poppy/i.test(item.name) ? 'Poppy'
      : /buttercup|marigold/i.test(item.name) ? 'Buttercup'
      : /lavender|lupine|salvia|spire/i.test(item.name) ? 'Lavender'
      : 'Daisy'
    const petals = baseSpecies === 'Poppy' ? 4 : baseSpecies === 'Buttercup' ? 5 : clamp(Math.round(8 + (item.id % 9)), 5, 20)
    const parameters = {
      stemCount: Math.round(clamp(cov?.count ? cov.count * 0.6 : 5 + (item.id % 7), 3, 24)),
      petalsPerHead: petals,
      basalLeafCount: Math.round(clamp(4 + (item.id % 8), 2, 18)),
      clumpRadius: roundNum(clamp(h * 0.25, 0.05, 0.55)),
      stemHeight: roundNum(clamp(h, 0.12, 1.8)),
      heightVariation: 0.24,
      stemRadius: roundNum(clamp(h * 0.012, 0.002, 0.02)),
      lean: roundNum(clamp(0.14 + (item.id % 4) * 0.04, 0.05, 0.45)),
      headRadius: roundNum(clamp(h * 0.11, 0.025, 0.18)),
      petalWidth: roundNum(clamp(h * 0.032, 0.008, 0.07)),
      petalCup: baseSpecies === 'Poppy' ? 0.35 : baseSpecies === 'Buttercup' ? 0.28 : 0.08,
      centerRadius: roundNum(clamp(h * 0.032, 0.006, 0.06)),
      leafLength: roundNum(clamp(h * 0.36, 0.05, 0.45)),
      leafWidth: roundNum(clamp(h * 0.09, 0.015, 0.12)),
      stemColor: leafCol,
      leafColor: leafCol,
      petalColor: tipCol,
      centerColor: '#d9a426',
    }
    return {
      sourceId: item.id,
      displayName: item.name,
      baseSpecies,
      parameters,
      mapping: 'approx',
      limitations: ['single-head radial flower model; multi-head spikes/umbels/asymmetric florets approximated'],
    }
  }
  if (kind === 'shrub' && bush) {
    const h = bush.height ?? 1.2
    const spread = (bush.spread ?? 0.6) * h
    const baseSpecies = bush.architecture === 'cushion' ? 'Compact Boxwood'
      : bush.architecture === 'columnar' ? 'Tall Privet'
      : bush.bloom ? 'Wild Rose'
      : 'Spreading Juniper'
    const blade = bushLeaves[item.name]
    const parameters = {
      stemCount: Math.round(clamp(bush.stems ?? 12, 3, 40)),
      branchesPerStem: Math.round(clamp(bush.forks ?? 4, 1, 8)),
      height: roundNum(clamp(h, 0.25, 5.5)),
      spread: roundNum(clamp(spread, 0.2, 4.5)),
      baseRadius: roundNum(clamp(h * 0.12, 0.04, 0.6)),
      stemRadius: roundNum(clamp(h * 0.014, 0.004, 0.09)),
      droop: bush.architecture === 'fountain' ? 0.65 : bush.architecture === 'columnar' ? 0.12 : 0.28,
      irregularity: 0.32,
      leafDensity: roundNum(clamp((bush.forks ?? 4) * 0.28, 0.6, 2.4)),
      leafSize: roundNum(clamp((bush.size ?? 0.22) * 0.25, 0.025, 0.18)),
      leafAspect: roundNum(clamp(blade?.width ? blade.width * 2.0 : 0.58, 0.25, 1.2)),
      barkColor: normalizeHex(bush.bark ?? '#655b51'),
      leafColor: normalizeHex(bush.leaf ?? '#4f623c'),
      tipColor: normalizeHex(bush.tips ?? '#8fa85a'),
    }
    return {
      sourceId: item.id,
      displayName: item.name,
      baseSpecies,
      parameters,
      mapping: 'approx',
      limitations: [
        `upstream architecture='${bush.architecture}' barkType='${bush.barkType}' bloom=${JSON.stringify(bush.bloom ?? null)} berries=${JSON.stringify(bush.berries ?? null)}`,
      ],
    }
  }
  if (kind === 'fern' && fern) {
    const baseSpecies = fern.form === 'lady' || fern.form === 'bracken' || fern.form === 'royal' ? 'Lady Fern'
      : fern.form === 'delta' || fern.form === 'pedatum' ? 'Maidenhair Fern'
      : 'Sword Fern'
    const parameters = {
      frondCount: Math.round(clamp(fern.count ?? 14, 3, 36)),
      pinnaePairs: Math.round(clamp(fern.pairs ?? 12, 2, 32)),
      clumpRadius: roundNum(clamp(fern.height * 0.08, 0.02, 0.35)),
      frondLength: roundNum(clamp(fern.height ?? 0.7, 0.15, 2.5)),
      lengthVariation: 0.22,
      frondWidth: roundNum(clamp((fern.width ?? 0.14) * (fern.height ?? 0.7) * 1.4, 0.05, 0.9)),
      pitch: fern.form === 'ostrich' ? 1.12 : fern.form === 'nest' ? 0.98 : 0.68,
      arch: fern.form === 'ostrich' ? 0.48 : fern.form === 'boston' ? 1.18 : 0.78,
      stemRadius: roundNum(clamp((fern.height ?? 0.7) * 0.006, 0.002, 0.02)),
      leafletTilt: 0.12,
      stemColor: normalizeHex(fern.leaf ?? '#3e5e2e'),
      baseColor: normalizeHex(fern.leaf ?? '#3e5e2e'),
      tipColor: normalizeHex(fern.tips ?? '#9bc152'),
    }
    return {
      sourceId: item.id,
      displayName: item.name,
      baseSpecies,
      parameters,
      mapping: 'approx',
      limitations: [
        `upstream form='${fern.form}' stipe=${fern.stipe}; bipinnate/strap/fertile fronds approximated by single-rank FernGenerator`,
      ],
    }
  }
  return null
}

// Track structural signature to guarantee NO color-only clones in approx_presets.jsonl
function geometrySignature(preset) {
  const { parameters } = preset
  const numericEntries = Object.entries(parameters)
    .filter(([, v]) => typeof v === 'number')
    .sort(([a], [b]) => a.localeCompare(b))
  return `${preset.baseSpecies}|${JSON.stringify(numericEntries)}`
}

const entries = []
const exactPresets = []
const approxPresets = []
const seenGeomSigs = new Set()
let validationErrors = 0
let colorOnlySkipped = 0

// Quota for initial delivery: 20 grass (batch 35), 24 flower (batch 36), 20 shrub (batch 38), 8 fern (batch 39)
const presetLimits = { '35': 20, '36': 24, '37': 16, '38': 20, '39': 8 }
const presetCap = presetLimits[batchNum] ?? 0

for (const item of items) {
  const cat = catalogById.get(item.id)
  const row = plantRowByName.get(item.name)
  const cov = plantCover[item.name] ?? null
  const fern = fernCover[item.name] ?? null
  const bush = bushes[item.name] ?? null
  const nat = nature[item.name] ?? null
  const disp = dispatchInfo(item)

  const requiredFeatures = []
  const blockers = []
  if (item.localNameCollision) requiredFeatures.push('collision_key_disambiguation')
  if (fern && (fern.pairs === 0 || ['lady', 'bracken', 'leather', 'royal'].includes(fern.form))) {
    requiredFeatures.push(`fern_form:${fern.form}`)
  }
  if (bush?.bloom) requiredFeatures.push(`shrub_bloom:${bush.bloom}`)
  if (bush?.berries) requiredFeatures.push('shrub_berries')
  if (item.kind === 'grass' && cov?.form === 'paramo') requiredFeatures.push('grass_tussock_seedheads')
  if (item.kind === 'flower') requiredFeatures.push('inflorescence_multi_head_parity')
  if (!['grass', 'flower', 'shrub', 'fern'].includes(item.kind)) {
    blockers.push(`missing_native_generator:${item.kind}`)
  }

  let localEquivalent = null
  let mapping = 'pending_engine'
  if (item.kind === 'grass') localEquivalent = 'GrassTuft'
  else if (item.kind === 'flower') localEquivalent = 'FlowerGenerator'
  else if (item.kind === 'shrub') localEquivalent = 'ShrubGenerator'
  else if (item.kind === 'fern') localEquivalent = 'FernGenerator'

  // Build validated approx preset when eligible (strictly non-color-clone)
  if (presetCap > 0 && approxPresets.length < presetCap && localEquivalent) {
    const canMap =
      item.kind === 'grass' ||
      item.kind === 'flower' ||
      (item.kind === 'shrub' && !!bush) ||
      (item.kind === 'fern' && !!fern && fern.pairs > 0)
    if (canMap) {
      const candidate = buildApproxPreset(item, cat, cov, bush, fern)
      if (candidate) {
        const sig = geometrySignature(candidate)
        if (seenGeomSigs.has(sig)) {
          colorOnlySkipped++
        } else {
          const errs = validatePreset(item.kind, candidate)
          if (errs.length > 0) {
            validationErrors += errs.length
            blockers.push(`preset_validation_failed:${errs.join(',')}`)
          } else {
            seenGeomSigs.add(sig)
            approxPresets.push(candidate)
            mapping = 'approx'
          }
        }
      }
    }
  }

  const tags = []
  if (row?.[3]) tags.push(...row[3].split(/\s+/).filter(Boolean))
  if (row?.[4]) tags.push(...row[4].split(/\s+/).filter(Boolean))
  if (row?.[5]) tags.push(...row[5].split(/\s+/).filter(Boolean))
  if (nat?.traits) tags.push(...nat.traits.split(/\s+/).filter(Boolean))

  entries.push({
    sourceId: item.id,
    displayName: item.name,
    botanicalName: item.botanicalName ?? '',
    kind: item.kind,
    tags: [...new Set(tags)],
    sourceFile: disp.sourceFile,
    generatorFn: disp.generatorFn,
    unit: disp.unit,
    pathKind: disp.pathKind,
    variants: plantVariants[item.kind] ?? ['natural'],
    requiredFeatures,
    localEquivalent,
    localNameCollision: !!item.localNameCollision,
    mapping,
    blockers,
    upstreamMetrics: {
      seedMeasured: [1, 7, 42],
      note: nat
        ? { height: nat.height ?? null, count: nat.count ?? null, width: nat.width ?? null, form: nat.form ?? null }
        : fern
          ? { height: fern.height, spread: fern.spread, count: fern.count, stipe: fern.stipe, pairs: fern.pairs, width: fern.width, form: fern.form }
          : bush
            ? { height: bush.height, spread: bush.spread, stems: bush.stems, forks: bush.forks, architecture: bush.architecture, barkType: bush.barkType }
            : cov
              ? { height: cov.height ?? null, count: cov.count ?? null, size: cov.size ?? null, form: cov.form ?? null }
              : null,
    },
  })
}

writeFileSync(join(outDir, 'entries.jsonl'), entries.map(e => JSON.stringify(e)).join('\n') + '\n')
writeFileSync(join(outDir, 'presets.jsonl'), exactPresets.map(p => JSON.stringify(p)).join('\n') + (exactPresets.length ? '\n' : ''))
writeFileSync(join(outDir, 'approx_presets.jsonl'), approxPresets.map(p => JSON.stringify(p)).join('\n') + (approxPresets.length ? '\n' : ''))

// Family sample matrix: LOD, wind weights, winter/summer, snow/rain support vs recommendation
const kindsPresent = [...new Set(items.map(i => i.kind))]
const sampleMatrix = kindsPresent.map(k => {
  const sample = entries.find(e => e.kind === k)
  const hasNative = ['grass', 'flower', 'shrub', 'fern'].includes(k)
  return {
    kind: k,
    sampleSpecies: sample?.displayName ?? null,
    sourceId: sample?.sourceId ?? null,
    lod: hasNative ? 'supported (ScatterLod Low/High + meshQuality)' : 'recommended (needs native generator first)',
    windWeights: hasNative ? 'supported (FoliageWindBake height-based)' : 'recommended',
    winterSummer: 'recommended (seasonDay currently wired for trees only)',
    snowRainSurface: 'recommended (world surface_field exists; non-tree material tinting unverified)',
  }
})

const manifest = {
  generator,
  batch: `Parti ${batchNum}`,
  kinds: kindsPresent,
  totalEntries: entries.length,
  exactPresetCount: exactPresets.length,
  approxPresetCount: approxPresets.length,
  pendingEngineCount: entries.length - exactPresets.length - approxPresets.length,
  colorOnlyClonesSkipped: colorOnlySkipped,
  validationErrors,
  localNameCollisions: entries.filter(e => e.localNameCollision).map(e => ({
    sourceId: e.sourceId,
    displayName: e.displayName,
    botanicalName: e.botanicalName,
    proposedKey: `${e.kind}:${e.sourceId}`,
  })),
  sampleMatrix,
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')

console.log(
  `PARTI ${batchNum} COMPLETE: total=${entries.length}, exact=${exactPresets.length}, approx=${approxPresets.length}, pending=${manifest.pendingEngineCount}, valErr=${validationErrors}, colorClonesSkipped=${colorOnlySkipped}`,
)
