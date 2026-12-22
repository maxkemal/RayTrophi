// Parti 58 / P1: Measures crown geometry & structure for Canary Island Date Palm
// and California Fan Palm on fixed ProcThreeTree v2.20.0 (3f0e5cf) + three 0.187.0
// across seeds 1, 7, 42. Runs twice and verifies bit-identical JSON output.
// Does NOT modify geometry or RNG order. Leaves is NOT treated as stalk count.
// Usage: node scripts/vegetation/export_palm_crowns.mjs
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures, src } from './upstream.mjs'

const pttDir = join(fixtures, 'local', 'upstream', 'ptt')
const pin = execFileSync('git', ['-C', pttDir, 'rev-parse', 'HEAD']).toString('utf8').trim()
assert.equal(pin, '3f0e5cf63ac037567bad71b8d886efa21f92c377', `Expected pin 3f0e5cf, got ${pin}`)

const { rules } = await import(src + 'rules.js')
const { grow } = await import(src + 'grow.js')
const { fronds } = await import(src + 'plants/fronds.js')
const { foliageProfile } = await import(src + 'foliage.js')

const speciesList = ['Canary Island Date Palm', 'California Fan Palm']
const seeds = [1, 7, 42]

function measureOne(species, seed) {
  const r = rules({ species, seed })
  assert.equal(r.species, species, `rules() species mismatch for ${species}`)
  const g = grow(r)
  const fp = foliageProfile(r) ?? {}
  const feather = fronds[species] ?? null
  const isWashingtonia = species === 'California Fan Palm'

  g.wood.computeBoundingBox()
  g.foliage.computeBoundingBox()
  const wMin = g.wood.boundingBox.min.toArray()
  const wMax = g.wood.boundingBox.max.toArray()
  const fMin = g.foliage.boundingBox.min.toArray()
  const fMax = g.foliage.boundingBox.max.toArray()

  // Trunk base & tip centers approximated directly from wood attributes/bounds + recipe
  const stemHeightFrac = isWashingtonia ? 0.727 + 0.11 * r.start : null
  const woodPos = g.wood.attributes.position.array
  let baseSumX = 0, baseSumY = 0, baseSumZ = 0, baseN = 0
  let tipY = -Infinity, tipSumX = 0, tipSumZ = 0, tipN = 0
  const baseEps = 0.05
  for (let i = 0; i < woodPos.length; i += 3) {
    const y = woodPos[i + 1]
    if (y <= baseEps) {
      baseSumX += woodPos[i]; baseSumY += y; baseSumZ += woodPos[i + 2]; baseN++
    }
    if (y > tipY) tipY = y
  }
  const tipEps = 0.15
  for (let i = 0; i < woodPos.length; i += 3) {
    if (woodPos[i + 1] >= tipY - tipEps) {
      tipSumX += woodPos[i]; tipSumZ += woodPos[i + 2]; tipN++
    }
  }
  const trunkBaseCenter = baseN > 0
    ? [+(baseSumX / baseN).toFixed(4), +(baseSumY / baseN).toFixed(4), +(baseSumZ / baseN).toFixed(4)]
    : [0, 0, 0]
  const trunkTipCenter = tipN > 0
    ? [+(tipSumX / tipN).toFixed(4), +tipY.toFixed(4), +(tipSumZ / tipN).toFixed(4)]
    : null

  const crownDiameterX = +(fMax[0] - fMin[0]).toFixed(4)
  const crownDiameterZ = +(fMax[2] - fMin[2]).toFixed(4)
  const crownDiameterMax = +Math.max(crownDiameterX, crownDiameterZ).toFixed(4)

  // Stalk count derived strictly from upstream rules formula (NOT g.leaves!):
  // grow.js:1985-2025 (fanPalm: p.branches) / 2070-2072 (feather: p.branches)
  const stalkCount = r.branches
  const skirtFrac = isWashingtonia ? 0.302 : 0
  const skirtEnabled = isWashingtonia && r.habit !== 'pruned'
  const drySkirtStalks = skirtEnabled ? Math.ceil(stalkCount * skirtFrac) : 0
  const liveGreenStalks = stalkCount - drySkirtStalks

  // Exact upstream leaflet/slice counts from source formulas:
  //   Canary (fronds.js:44): count = Math.round(p.density * (41 + 2 * p.forks)) pairs -> 2*count pinnae/frond
  //   California (grow.js:1160): ribs = (rows === 3 ? 96 : 48), fingers = profile.fingers ?? 21
  const pairsPerFrond = feather ? Math.round(r.density * (41 + 2 * r.forks)) : null
  const leafletsPerFrond = pairsPerFrond !== null ? pairsPerFrond * 2 : null
  const fanRibs = isWashingtonia ? (r.resolution >= 1024 ? 96 : 48) : null
  const fanFingers = isWashingtonia ? (fp.fingers ?? 21) : null
  const fanSplit = isWashingtonia ? (fp.split ?? 0.3) : null

  return {
    species,
    seed,
    pin,
    unit: 'metres',
    sourceFunction: isWashingtonia
      ? 'src/grow.js:1156,1162,1982-2025 (fanPalm, curvedFans, fanBlade)'
      : 'src/plants/fronds.js:20,32-75 (featherFrond) + src/grow.js:2070-2072',
    shape: r.shape,
    barkType: r.barkType,
    habit: r.habit,
    recipeHeight: r.height,
    recipeSpread: r.spread,
    recipeBranches: r.branches,
    recipeDensity: r.density,
    recipeForks: r.forks,
    stemHeightFrac: stemHeightFrac !== null ? +stemHeightFrac.toFixed(4) : null,
    trunkBaseCenter,
    trunkTipCenter,
    woodBounds: { min: wMin.map(v => +v.toFixed(4)), max: wMax.map(v => +v.toFixed(4)) },
    foliageBounds: { min: fMin.map(v => +v.toFixed(4)), max: fMax.map(v => +v.toFixed(4)) },
    crownDiameter: { x: crownDiameterX, z: crownDiameterZ, max: crownDiameterMax },
    stalkCount,
    stalkStartYMinMax: null,
    stalkStartYReason: 'exact per-stalk origin/tip Y requires per-limb hook in grow.js without modifying checkout; foliage bounds Y gives overall crown Y envelope',
    stalkTipYMinMax: [+(fMin[1]).toFixed(4), +(fMax[1]).toFixed(4)],
    drySkirt: {
      fraction: skirtFrac,
      enabled: skirtEnabled,
      estimatedDryStalks: drySkirtStalks,
      estimatedLiveStalks: liveGreenStalks,
      source: 'src/grow.js:1987-1988 (skirt = washingtonia ? 0.302 : ...)',
    },
    leafStructure: feather
      ? {
          kind: 'feather_pinnate',
          pairsPerFrond,
          leafletsPerFrond,
          featherProfile: feather,
          expectedTotalPinnae: stalkCount * leafletsPerFrond,
        }
      : {
          kind: 'pleated_fan',
          fanRibs,
          fanFingers,
          fanSplit,
          rows: r.resolution >= 1024 ? 9 : 6,
          note: 'leaves counter counts blades/fan instances (53), NOT stalkCount',
        },
    geometry: {
      woodTriangles: g.wood.index.count / 3,
      woodVertices: g.wood.attributes.position.count,
      foliageTriangles: g.foliage.index.count / 3,
      foliageVertices: g.foliage.attributes.position.count,
      leavesCounterDoNotUseAsStalkCount: g.leaves,
    },
  }
}

function runAll() {
  const results = []
  for (const species of speciesList) {
    for (const seed of seeds) {
      results.push(measureOne(species, seed))
    }
  }
  return {
    pin,
    three: '0.187.0',
    seeds,
    results,
  }
}

const run1 = JSON.stringify(runAll(), null, 2)
const run2 = JSON.stringify(runAll(), null, 2)
assert.equal(run1, run2, 'Two independent runs produced different JSON!')
console.log(run1)
