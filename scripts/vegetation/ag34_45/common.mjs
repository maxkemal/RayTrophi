// Shared loader, validators (matching PlantCatalog.cpp), and upstream metadata
// for Parti 34–45 (scripts/vegetation/ag34_45/).
// Read-only against C++, shaders, UI, existing catalog, and historical fixtures.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  barkText,
  broadleaves,
  fixtures,
  foliageProfile,
  generator,
  growText,
  nativeBark,
  nonAsciiChars,
  parseLivePresets,
  repo,
  rules,
  slugOf,
  woodlandCrowns,
} from '../ag23_28/common.mjs'
import { src } from '../upstream.mjs'

export { fixtures, generator, nonAsciiChars, repo, slugOf, rules, foliageProfile, woodlandCrowns, broadleaves, nativeBark, growText, barkText }

export const ag34Root = join(fixtures, 'ag34_45')
export const frozen34 = JSON.parse(readFileSync(join(ag34Root, '34', 'manifest.json'), 'utf8'))

export const { speciesCatalog } = await import(src + 'catalog.js')
export const { plantRows, plantVariants } = await import(src + 'plants/catalog.js')
export const { nature, natureGroups, natureKinds } = await import(src + 'nature/catalog.js')
export const { fernCover } = await import(src + 'plants/ferns.js')
export const { bushes, bushLeaves } = await import(src + 'plants/bushes.js')
export const { australianCrowns, eucalypts } = await import(src + 'plants/australian-trees.js')
export const { cover: plantCover } = await import(src + 'plants/catalog.js')

export const catalogById = new Map(speciesCatalog.map(s => [s.id, s]))
export const plantRowByName = new Map(plantRows.map(r => [r[0], r]))
export const liveTrees195 = parseLivePresets()

// Live bark types parsed from PttBark.cpp (read-only)
export const liveBarkTypes = new Set([
  'furrowed', 'plate', 'reticulate', 'smooth', 'scaly', 'paper',
  'block', 'fine', 'mottled', 'scroll', 'fibrous', 'satin',
  'lenticel', 'diamond', 'cork', 'shaggy',
])

export const supportedShapes = new Set(['oak', 'pine', 'lance', 'oval', 'compound', 'needle'])
export const supportedBladeForms = new Set([
  'scalloped', 'pointed', 'deepsinus', 'lance', 'chestnut',
  'ovate', 'obovate', 'oblong', 'ellipse', 'elm', 'cordate', 'fiddle', 'beech',
  'round', 'diamond', 'triangle', 'lobed',
])

// Exact parameter bounds matching RayTrophiStudio/source/src/Vegetation/PlantCatalog.cpp
export const localParamSchemas = {
  grass: {
    baseSpecies: ['Flat Lawn', 'Short Meadow', 'Sparse Tall'],
    numbers: {
      bladeCount: [1, 1024, true],
      clumpRadius: [0.0, 2.0, false],
      bladeHeight: [0.01, 5.0, false],
      heightVariation: [0.0, 0.9, false],
      bladeWidth: [0.001, 0.5, false],
      widthVariation: [0.0, 0.8, false],
      bend: [0.0, 2.0, false],
      bendVariation: [0.0, 0.9, false],
      tilt: [0.0, 1.2, false],
      tiltSpread: [0.0, 0.8, false],
      taper: [0.0, 1.0, false],
    },
    colours: ['rootColor', 'tipColor'],
  },
  shrub: {
    baseSpecies: ['Compact Boxwood', 'Spreading Juniper', 'Wild Rose', 'Tall Privet'],
    numbers: {
      stemCount: [1, 48, true],
      branchesPerStem: [0, 8, true],
      height: [0.15, 6.0, false],
      spread: [0.1, 5.0, false],
      baseRadius: [0.0, 1.0, false],
      stemRadius: [0.002, 0.25, false],
      droop: [0.0, 1.5, false],
      irregularity: [0.0, 1.0, false],
      leafDensity: [0.1, 3.0, false],
      leafSize: [0.015, 0.45, false],
      leafAspect: [0.2, 1.5, false],
    },
    colours: ['barkColor', 'leafColor', 'tipColor'],
  },
  flower: {
    baseSpecies: ['Daisy', 'Poppy', 'Lavender', 'Buttercup'],
    numbers: {
      stemCount: [1, 32, true],
      petalsPerHead: [3, 24, true],
      basalLeafCount: [0, 32, true],
      clumpRadius: [0.0, 1.5, false],
      stemHeight: [0.05, 3.0, false],
      heightVariation: [0.0, 0.8, false],
      stemRadius: [0.001, 0.08, false],
      lean: [0.0, 0.9, false],
      headRadius: [0.01, 0.45, false],
      petalWidth: [0.003, 0.25, false],
      petalCup: [-0.6, 0.8, false],
      centerRadius: [0.002, 0.2, false],
      leafLength: [0.02, 1.2, false],
      leafWidth: [0.005, 0.35, false],
    },
    colours: ['stemColor', 'leafColor', 'petalColor', 'centerColor'],
  },
  fern: {
    baseSpecies: ['Sword Fern', 'Lady Fern', 'Maidenhair Fern'],
    numbers: {
      frondCount: [1, 36, true],
      pinnaePairs: [2, 32, true],
      clumpRadius: [0.0, 0.5, false],
      frondLength: [0.1, 3.5, false],
      lengthVariation: [0.0, 0.75, false],
      frondWidth: [0.03, 1.2, false],
      pitch: [0.15, 1.45, false],
      arch: [0.0, 2.0, false],
      stemRadius: [0.001, 0.04, false],
      leafletTilt: [-0.5, 0.8, false],
    },
    colours: ['stemColor', 'baseColor', 'tipColor'],
  },
}

const hexRe = /^#[0-9a-f]{6}$/i
export function normalizeHex(raw, fallback = '#4c733a') {
  if (typeof raw !== 'string') return fallback
  const s = raw.trim().toLowerCase()
  if (hexRe.test(s)) return s
  if (/^[0-9a-f]{6}$/.test(s)) return `#${s}`
  return fallback
}

export function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v))
}

export function roundNum(v, digits = 4) {
  const f = 10 ** digits
  return Math.round(v * f) / f
}

export function validatePreset(kind, preset) {
  const schema = localParamSchemas[kind]
  const errs = []
  if (!schema) return [`unknown kind: ${kind}`]
  if (!Number.isInteger(preset.sourceId)) errs.push('sourceId must be integer')
  if (typeof preset.displayName !== 'string' || !preset.displayName) errs.push('displayName missing')
  if (!schema.baseSpecies.includes(preset.baseSpecies)) errs.push(`invalid baseSpecies: ${preset.baseSpecies}`)
  const p = preset.parameters ?? {}
  for (const [k, v] of Object.entries(p)) {
    if (Object.hasOwn(schema.numbers, k)) {
      const [lo, hi, isInt] = schema.numbers[k]
      if (typeof v !== 'number' || !Number.isFinite(v)) errs.push(`${k}: not finite number`)
      else {
        if (v < lo || v > hi) errs.push(`${k}=${v} out of [${lo}, ${hi}]`)
        if (isInt && !Number.isInteger(v)) errs.push(`${k}=${v} must be integer`)
      }
    } else if (schema.colours.includes(k)) {
      if (typeof v !== 'string' || !hexRe.test(v)) errs.push(`${k}=${v} not #rrggbb`)
    } else {
      errs.push(`unknown parameter: ${k}`)
    }
  }
  return errs
}

export function findExistingTreeFixture(name) {
  const dirs = [
    'compound_ref', 'oval_plate_block', 'pine_mix', 'oval_bark', 'frond_ringed',
    'ready35', 'bark_only', 'arrangement', 'custom_growth', 'remaining_refs',
    'birch_wave1', 'oval_wave3', 'oval_wave4', 'compound_candidates', 'compound_wave2',
    'compound_wave3', 'compound_wave4', 'compound_wave5', 'oval_candidates', 'oval_wave2',
    'pine_candidates', 'spruce_wave2', 'broadleaf_candidates',
  ]
  const slug = slugOf(name)
  for (const d of dirs) {
    const manifestPath = join(fixtures, d, 'manifest.json')
    try {
      const m = JSON.parse(readFileSync(manifestPath, 'utf8'))
      const list = m.exportedSpecies ?? m.species ?? []
      if (list.some(r => (r.species ?? r.name) === name)) {
        return `tests/vegetation_fixtures/${d}/${slug}`
      }
    } catch {
      // ignore missing
    }
  }
  return null
}

// Re-indexes all existing tree fixture directories once for fast lookup in Parti 43 & 44
export function buildTreeFixtureIndex() {
  const dirs = [
    'compound_ref', 'oval_plate_block', 'pine_mix', 'oval_bark', 'frond_ringed',
    'ready35', 'bark_only', 'arrangement', 'custom_growth', 'remaining_refs',
    'birch_wave1', 'oval_wave3', 'oval_wave4', 'compound_candidates', 'compound_wave2',
    'compound_wave3', 'compound_wave4', 'compound_wave5', 'oval_candidates', 'oval_wave2',
    'pine_candidates', 'spruce_wave2', 'broadleaf_candidates',
  ]
  const index = new Map()
  for (const d of dirs) {
    try {
      const m = JSON.parse(readFileSync(join(fixtures, d, 'manifest.json'), 'utf8'))
      const list = m.exportedSpecies ?? m.species ?? []
      for (const r of list) {
        const sp = r.species ?? r.name
        if (sp && !index.has(sp)) {
          index.set(sp, `tests/vegetation_fixtures/${d}/${r.slug ?? slugOf(sp)}`)
        }
      }
    } catch {
      // ignore
    }
  }
  return index
}
