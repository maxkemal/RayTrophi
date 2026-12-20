// Offline compatibility analyzer for ProcThreeTree pine/plate candidates.
// Compares upstream code paths, leaf/wood bounds, and first divergence when
// running Aleppo Pine parameters under Scots Pine (the current C++ anchor).
// Usage: node scripts/vegetation/compare_pine_profiles.mjs [--json]
import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const fixtures = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const threeUrl = pathToFileURL(join(upstream, 'three') + '/').href

registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true }
    if (specifier.startsWith('three/addons/'))
      return { url: threeUrl + 'examples/jsm/' + specifier.slice('three/addons/'.length), shortCircuit: true }
    return next(specifier, context)
  },
})

const src = pathToFileURL(join(upstream, 'ptt', 'src') + '/').href
const { speciesCatalog } = await import(src + 'catalog.js')
const { rules } = await import(src + 'rules.js')
const { grow } = await import(src + 'grow.js')
const { foliageProfile } = await import(src + 'foliage.js')
const { pineProfile } = await import(src + 'pine.js')
const { branchletProfile } = await import(src + 'branchlet.js')

const growSource = readFileSync(join(upstream, 'ptt', 'src', 'grow.js'), 'utf8')

function growBranchHits(name) {
  const hits = []
  const patterns = {
    'spruce_habit': /'Mexican Weeping Pine'/,
    'swiss_branch': /swiss = p\.species === 'Swiss Stone Pine'/,
    'patula_branch': /patula = p\.species === 'Mexican Weeping Pine'/,
    'deodar_branch': /deodar = p\.species === 'Deodar Cedar'/,
  }
  for (const [tag, re] of Object.entries(patterns)) {
    if (name === 'Mexican Weeping Pine' && (tag === 'spruce_habit' || tag === 'patula_branch')) hits.push(tag)
    if (name === 'Swiss Stone Pine' && tag === 'swiss_branch') hits.push(tag)
    if (name === 'Deodar Cedar' && tag === 'deodar_branch') hits.push(tag)
    void re
  }
  return hits
}

function classifyCandidate(name) {
  const r = rules({ species: name })
  const fp = foliageProfile(r)
  const pp = pineProfile(name, r)
  const bp = branchletProfile(name, r)
  const branchHits = growBranchHits(name)
  const hls = r.height * r.leafSize * 0.151
  const kind = fp.pine ? 'pine' : fp.branchlet ? 'branchlet' : fp.spruce ? 'spruce' : 'other'
  const needleMm = fp.pine ? Math.round(fp.pine.needle * 1000) : fp.branchlet ? Math.round(fp.branchlet.size * 1000) : null
  const clamped = fp.pine ? fp.pine.length >= 1.13 && hls > 1.13 : false
  const bent = fp.pine ? fp.pine.needle >= 0.07 : false
  const short = fp.pine ? fp.pine.needle < 0.07 : false
  const aspect = fp.pine ? fp.pine.aspect : fp.branchlet ? fp.branchlet.aspect : null
  const widthFactor = aspect != null ? +(fp.width * aspect).toFixed(6) : null

  let subgroup = 'unknown'
  if (kind === 'branchlet') {
    subgroup = 'branchlet_spur_layered'
  } else if (branchHits.includes('spruce_habit')) {
    subgroup = 'pine_bent_spruce_habit'
  } else if (branchHits.includes('swiss_branch')) {
    subgroup = 'pine_bent_swiss_grow'
  } else if (!pp && fp.pine) {
    subgroup = 'pine_short_donor_profile'
  } else if (short) {
    subgroup = 'pine_short_native'
  } else if (bent && clamped) {
    subgroup = 'pine_bent_clamped_113'
  } else if (bent) {
    subgroup = 'pine_bent_native'
  }

  return {
    name,
    botanical: speciesCatalog.find(s => s.name === name)?.botanicalName ?? '',
    subgroup,
    path: kind,
    hasPineProfile: !!pp,
    hasBranchletProfile: !!bp,
    growBranches: branchHits,
    needleMm,
    short,
    bent,
    aspect,
    width: fp.width,
    widthFactor,
    length: +(fp.pine?.length ?? fp.branchlet?.length ?? 0).toFixed(6),
    scale: +(fp.pine?.scale ?? fp.branchlet?.scale ?? 0).toFixed(6),
    hls: +hls.toFixed(6),
    clamped113: clamped,
    weep: +(fp.pine?.weep ?? 0).toFixed(6),
    rise: +fp.rise.toFixed(6),
    pairs: fp.pairs,
    tuft: fp.tuft,
    height: r.height,
    leafSize: r.leafSize,
    droop: r.droop,
    branches: r.branches,
    forks: r.forks,
    density: r.density,
    bark: r.bark,
    ridges: r.ridges,
    barkScale: +r.barkScale.toFixed(6),
    grooveScale: r.grooveScale,
    grooveDepth: r.grooveDepth,
  }
}

function bboxOf(mesh) {
  mesh.computeBoundingBox()
  return {
    min: mesh.boundingBox.min.toArray(),
    max: mesh.boundingBox.max.toArray(),
  }
}

function maxAbsDiffArr(a, b) {
  let maxD = 0
  let maxIdx = -1
  let firstDiff = -1
  const n = Math.min(a.length, b.length)
  for (let i = 0; i < n; i++) {
    const d = Math.abs(a[i] - b[i])
    if (d > 0 && firstDiff === -1) firstDiff = i
    if (d > maxD) {
      maxD = d
      maxIdx = i
    }
  }
  return { maxDiff: maxD, maxIndex: maxIdx, firstDiffIndex: firstDiff, lengthMatch: a.length === b.length }
}

function maxAxisBoxDiff(a, b) {
  let maxD = 0
  for (let i = 0; i < 3; i++) {
    maxD = Math.max(maxD, Math.abs(a.min[i] - b.min[i]), Math.abs(a.max[i] - b.max[i]))
  }
  return maxD
}

function unionBox(a, b) {
  return {
    min: [0, 1, 2].map(i => Math.min(a.min[i], b.min[i])),
    max: [0, 1, 2].map(i => Math.max(a.max[i], b.max[i])),
  }
}

function comparePair(refSpecies, controlSpecies, seed) {
  const refRecipe = rules({ species: refSpecies, seed })
  const ctrlRecipe = { ...refRecipe, species: controlSpecies }
  const refGrown = grow(refRecipe)
  const ctrlGrown = grow(ctrlRecipe)

  const refWoodBox = bboxOf(refGrown.wood)
  const ctrlWoodBox = bboxOf(ctrlGrown.wood)
  const refLeafBox = bboxOf(refGrown.foliage)
  const ctrlLeafBox = bboxOf(ctrlGrown.foliage)
  const refUnion = unionBox(refWoodBox, refLeafBox)
  const ctrlUnion = unionBox(ctrlWoodBox, ctrlLeafBox)

  const woodPos = maxAbsDiffArr(refGrown.wood.attributes.position.array, ctrlGrown.wood.attributes.position.array)
  const leafPos = maxAbsDiffArr(refGrown.foliage.attributes.position.array, ctrlGrown.foliage.attributes.position.array)
  const leafUv = maxAbsDiffArr(refGrown.foliage.attributes.uv.array, ctrlGrown.foliage.attributes.uv.array)

  const refFp = foliageProfile(refRecipe)
  const ctrlFp = foliageProfile(ctrlRecipe)

  const firstLeafVert = leafPos.firstDiffIndex >= 0 ? Math.floor(leafPos.firstDiffIndex / 3) : -1
  const firstLeafIndex = firstLeafVert >= 0 ? Math.floor(firstLeafVert / 6) : -1
  const firstLeafLocalVert = firstLeafVert >= 0 ? firstLeafVert % 6 : -1

  return {
    seed,
    counts: {
      refWoodVerts: refGrown.wood.attributes.position.count,
      ctrlWoodVerts: ctrlGrown.wood.attributes.position.count,
      refWoodTris: refGrown.wood.index.count / 3,
      ctrlWoodTris: ctrlGrown.wood.index.count / 3,
      refLeafVerts: refGrown.foliage.attributes.position.count,
      ctrlLeafVerts: ctrlGrown.foliage.attributes.position.count,
      refLeafTris: refGrown.foliage.index.count / 3,
      ctrlLeafTris: ctrlGrown.foliage.index.count / 3,
      refLeaves: refGrown.foliage.attributes.position.count / 6,
      ctrlLeaves: ctrlGrown.foliage.attributes.position.count / 6,
    },
    profiles: {
      ref: {
        width: refFp.width,
        aspect: refFp.pine?.aspect ?? null,
        widthTimesAspect: +(refFp.width * (refFp.pine?.aspect ?? 1)).toFixed(6),
        needle: refFp.pine?.needle ?? null,
        length: +(refFp.pine?.length ?? 0).toFixed(6),
        scale: +(refFp.pine?.scale ?? 0).toFixed(6),
        weep: +(refFp.pine?.weep ?? 0).toFixed(6),
        rise: refFp.rise,
        pairs: refFp.pairs,
        tuft: refFp.tuft,
      },
      ctrl: {
        width: ctrlFp.width,
        aspect: ctrlFp.pine?.aspect ?? null,
        widthTimesAspect: +(ctrlFp.width * (ctrlFp.pine?.aspect ?? 1)).toFixed(6),
        needle: ctrlFp.pine?.needle ?? null,
        length: +(ctrlFp.pine?.length ?? 0).toFixed(6),
        scale: +(ctrlFp.pine?.scale ?? 0).toFixed(6),
        weep: +(ctrlFp.pine?.weep ?? 0).toFixed(6),
        rise: ctrlFp.rise,
        pairs: ctrlFp.pairs,
        tuft: ctrlFp.tuft,
      },
    },
    woodBoxMaxAxisDiff: +maxAxisBoxDiff(refWoodBox, ctrlWoodBox).toFixed(6),
    leafBoxMaxAxisDiff: +maxAxisBoxDiff(refLeafBox, ctrlLeafBox).toFixed(6),
    unionBoxMaxAxisDiff: +maxAxisBoxDiff(refUnion, ctrlUnion).toFixed(6),
    woodPosDiff: woodPos,
    leafPosDiff: leafPos,
    leafUvDiff: leafUv,
    firstLeafDivergence: {
      vertex: firstLeafVert,
      leaf: firstLeafIndex,
      localVertexInBlade: firstLeafLocalVert,
    },
    refWoodBox,
    ctrlWoodBox,
    refLeafBox,
    ctrlLeafBox,
    refUnion,
    ctrlUnion,
  }
}

const pineNames = speciesCatalog
  .filter(x => x.isTree && x.name !== 'Scots Pine')
  .map(x => x.name)
  .filter(n => {
    const r = rules({ species: n })
    return r.shape === 'pine' && r.barkType === 'plate'
  })
  .sort((a, b) => a.localeCompare(b, 'en'))

const anchor = classifyCandidate('Scots Pine')
const candidates = pineNames.map(classifyCandidate)
const subgroups = {}
for (const c of candidates) {
  subgroups[c.subgroup] ??= []
  subgroups[c.subgroup].push(c.name)
}

const scotsControl = comparePair('Scots Pine', 'Scots Pine', 1)
const aleppoVsScots = [1, 7, 42].map(seed => comparePair('Aleppo Pine', 'Scots Pine', seed))

const result = {
  generator: '3f0e5cf63ac037567bad71b8d886efa21f92c377',
  pinePlateCount: candidates.length,
  anchor,
  subgroups,
  candidates,
  scotsControl,
  aleppoVsScots,
  notes: {
    growHasExplicitAleppo: /Aleppo/.test(growSource),
  },
}

if (process.argv.includes('--json')) {
  console.log(JSON.stringify(result, null, 2))
} else {
  console.log(`pine/plate candidates: ${candidates.length}`)
  console.log('Subgroups:')
  for (const [k, v] of Object.entries(subgroups)) console.log(`  ${k} (${v.length}): ${v.join(', ')}`)
  console.log('\nScots Pine control (seed 1):')
  console.log(`  woodPosDiff=${scotsControl.woodPosDiff.maxDiff}, leafPosDiff=${scotsControl.leafPosDiff.maxDiff}, unionDiff=${scotsControl.unionBoxMaxAxisDiff}`)
  console.log('\nAleppo Pine vs Aleppo-params-on-Scots-Pine:')
  for (const c of aleppoVsScots) {
    console.log(`  seed ${c.seed}: woodBoxDiff=${c.woodBoxMaxAxisDiff} m, leafBoxDiff=${c.leafBoxMaxAxisDiff} m, unionBoxDiff=${c.unionBoxMaxAxisDiff} m, woodPosMax=${c.woodPosDiff.maxDiff}, leafPosMax=${c.leafPosDiff.maxDiff}, firstLeaf=${c.firstLeafDivergence.leaf} localVert=${c.firstLeafDivergence.localVertexInBlade}`)
  }
}
