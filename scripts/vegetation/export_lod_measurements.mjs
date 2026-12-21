// Exports upstream planTreeLODs + createMeshLOD measurements (factors,
// physical scale, triangle counts, and deterministic 2D silhouette IoU inputs)
// for the 3 core species (English Oak, Scots Pine, Weeping Willow) and
// representative supported pilots across seeds 1, 7, 42.
// Does not touch C++, .inl, UI, or catalog files.
// Usage: node scripts/vegetation/export_lod_measurements.mjs
import { mkdirSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'lod_measurements')
const threeUrl = pathToFileURL(join(upstream, 'three') + '/').href

registerHooks({
  resolve(specifier, context, next) {
    if (specifier === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true }
    if (specifier.startsWith('three/addons/'))
      return { url: threeUrl + 'examples/jsm/' + specifier.slice('three/addons/'.length), shortCircuit: true }
    return next(specifier, context)
  },
})

const T = await import('three')
const src = pathToFileURL(join(upstream, 'ptt', 'src') + '/').href
const { rules } = await import(src + 'rules.js')
const { grow } = await import(src + 'grow.js')
const { createMeshLOD, planTreeLODs } = await import(src + 'lod.js')

const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const seeds = [1, 7, 42]
const profiles = ['full', 'game', 'mobile']
const speciesList = [
  // Core 3 reference species
  { name: 'English Oak', group: 'core' },
  { name: 'Scots Pine', group: 'core' },
  { name: 'Weeping Willow', group: 'core' },
  // Representative supported pilots across families
  { name: 'Aleppo Pine', group: 'pilot' },
  { name: 'Gray Pine', group: 'pilot' },
  { name: 'Carob', group: 'pilot' },
  { name: 'Chinese Pistache', group: 'pilot' },
  { name: 'American Basswood', group: 'pilot' },
  { name: 'Japanese Beech', group: 'pilot' },
  { name: 'Chestnut Oak', group: 'pilot' },
  { name: 'Southern Live Oak', group: 'pilot' },
  { name: 'Queen Palm', group: 'pilot' },
]

const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
const round4 = v => +v.toFixed(4)

function computeCombinedBounds(barkGeo, leafGeo) {
  barkGeo.computeBoundingBox()
  leafGeo.computeBoundingBox()
  const box = new T.Box3()
  if (barkGeo.boundingBox) box.union(barkGeo.boundingBox)
  if (leafGeo.boundingBox) box.union(leafGeo.boundingBox)
  const size = new T.Vector3()
  box.getSize(size)
  const rx = Math.max(Math.abs(box.min.x), Math.abs(box.max.x))
  const rz = Math.max(Math.abs(box.min.z), Math.abs(box.max.z))
  return {
    min: [round4(box.min.x), round4(box.min.y), round4(box.min.z)],
    max: [round4(box.max.x), round4(box.max.y), round4(box.max.z)],
    size: [round4(size.x), round4(size.y), round4(size.z)],
    height: round4(size.y),
    width: round4(size.x),
    depth: round4(size.z),
    crownRadiusXZ: round4(Math.hypot(rx, rz)),
    aspectRatio: size.y > 1e-6 ? round4(Math.max(size.x, size.z) / size.y) : 0,
  }
}

// Rasterizes triangle centroids/vertices into a deterministic grid in reference
// bounds space so LOD silhouette IoU can be compared without a GPU.
function silhouetteGrid(barkGeo, leafGeo, refBounds, axisA, axisB, res = 32) {
  const bits = new Uint8Array(res * res)
  const minA = refBounds.min[axisA]
  const minB = refBounds.min[axisB]
  const spanA = Math.max(refBounds.max[axisA] - minA, 1e-5)
  const spanB = Math.max(refBounds.max[axisB] - minB, 1e-5)

  for (const geo of [barkGeo, leafGeo]) {
    const pos = geo.attributes.position
    const arr = pos.array
    const count = pos.count
    for (let i = 0; i < count; i++) {
      const a = arr[i * 3 + axisA]
      const b = arr[i * 3 + axisB]
      const gx = Math.min(res - 1, Math.max(0, Math.floor(((a - minA) / spanA) * res)))
      const gy = Math.min(res - 1, Math.max(0, Math.floor(((b - minB) / spanB) * res)))
      bits[gy * res + gx] = 1
    }
  }
  return bits
}

function gridMetrics(ref, test) {
  let inter = 0
  let union = 0
  let refOn = 0
  let testOn = 0
  for (let i = 0; i < ref.length; i++) {
    const r = ref[i]
    const t = test[i]
    if (r) refOn++
    if (t) testOn++
    if (r && t) inter++
    if (r || t) union++
  }
  return {
    iou: union > 0 ? round4(inter / union) : 1,
    refCoverage: round4(refOn / ref.length),
    lodCoverage: round4(testOn / ref.length),
  }
}

function makeHeadlessTree(recipe, grown) {
  const barkMat = new T.MeshStandardMaterial()
  const leafMat = new T.MeshStandardMaterial()
  const barkMesh = new T.Mesh(grown.wood, barkMat)
  barkMesh.name = 'bark'
  const leafMesh = new T.Mesh(grown.foliage, leafMat)
  leafMesh.name = 'leaf'

  const barkTris = grown.wood.index.count / 3
  const leafTris = grown.foliage.index.count / 3
  const tree = new T.Group()
  tree.name = recipe.species
  tree.recipe = recipe
  tree.parameters = recipe
  tree.maps = {}
  tree.stats = {
    vertices: grown.wood.attributes.position.count + grown.foliage.attributes.position.count,
    triangles: barkTris + leafTris,
    barkTriangles: barkTris,
    leafTriangles: leafTris,
    leaves: grown.leaves,
  }
  tree.add(barkMesh, leafMesh)
  return tree
}

mkdirSync(outRoot, { recursive: true })

const manifest = {
  generator,
  three: '0.187.0',
  profiles,
  seeds,
  silhouetteGridRes: 32,
  species: [],
}

for (const entry of speciesList) {
  const slug = slugOf(entry.name)
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })
  const seedSummary = {}

  for (const seed of seeds) {
    const recipe = rules({ species: entry.name, seed })
    const grown = grow(recipe)
    const tree = makeHeadlessTree(recipe, grown)
    const lod0Bounds = computeCombinedBounds(grown.wood, grown.foliage)
    const refXY = silhouetteGrid(grown.wood, grown.foliage, lod0Bounds, 0, 1, 32)
    const refZY = silhouetteGrid(grown.wood, grown.foliage, lod0Bounds, 2, 1, 32)

    const lod0 = {
      barkVertices: grown.wood.attributes.position.count,
      barkTriangles: grown.wood.index.count / 3,
      leafVertices: grown.foliage.attributes.position.count,
      leafTriangles: grown.foliage.index.count / 3,
      totalTriangles: grown.wood.index.count / 3 + grown.foliage.index.count / 3,
      leaves: grown.leaves,
      bounds: lod0Bounds,
    }

    const profileResults = {}
    for (const profile of profiles) {
      const plan = planTreeLODs(tree, { profile, count: 3, system: 'depth' })
      const measuredLevels = []
      for (const lvl of plan.levels) {
        if (lvl.impostor) {
          measuredLevels.push({
            level: lvl.level,
            belowPercent: lvl.below ?? null,
            impostor: lvl.impostor,
            triangles: lvl.triangles,
          })
          continue
        }
        const factor = lvl.factor
        if (factor === 1) {
          measuredLevels.push({
            level: lvl.level,
            belowPercent: lvl.below ?? null,
            factor: 1,
            barkTriangles: lod0.barkTriangles,
            leafTriangles: lod0.leafTriangles,
            totalTriangles: lod0.totalTriangles,
            leaves: lod0.leaves,
            triangleRatio: 1,
            leafRatio: 1,
            silhouetteXY: { iou: 1, refCoverage: gridMetrics(refXY, refXY).refCoverage, lodCoverage: gridMetrics(refXY, refXY).lodCoverage },
            silhouetteZY: { iou: 1, refCoverage: gridMetrics(refZY, refZY).refCoverage, lodCoverage: gridMetrics(refZY, refZY).lodCoverage },
            bounds: lod0Bounds,
          })
          continue
        }
        const lodGroup = createMeshLOD(tree, factor)
        const bGeo = lodGroup.children[0].geometry
        const lGeo = lodGroup.children[1].geometry
        const bTris = bGeo.index.count / 3
        const lTris = lGeo.index.count / 3
        const totalTris = bTris + lTris
        const bBounds = computeCombinedBounds(bGeo, lGeo)
        const xy = gridMetrics(refXY, silhouetteGrid(bGeo, lGeo, lod0Bounds, 0, 1, 32))
        const zy = gridMetrics(refZY, silhouetteGrid(bGeo, lGeo, lod0Bounds, 2, 1, 32))
        measuredLevels.push({
          level: lvl.level,
          belowPercent: lvl.below ?? null,
          factor: round4(factor),
          barkTriangles: bTris,
          leafTriangles: lTris,
          totalTriangles: totalTris,
          leaves: lodGroup.stats.leaves,
          triangleRatio: lod0.totalTriangles > 0 ? round4(totalTris / lod0.totalTriangles) : 0,
          leafRatio: lod0.leaves > 0 ? round4(lodGroup.stats.leaves / lod0.leaves) : 0,
          heightRatio: lod0Bounds.height > 1e-6 ? round4(bBounds.height / lod0Bounds.height) : 1,
          widthRatio: lod0Bounds.width > 1e-6 ? round4(bBounds.width / lod0Bounds.width) : 1,
          depthRatio: lod0Bounds.depth > 1e-6 ? round4(bBounds.depth / lod0Bounds.depth) : 1,
          silhouetteXY: xy,
          silhouetteZY: zy,
          bounds: bBounds,
        })
        lodGroup.dispose()
      }
      profileResults[profile] = {
        thresholdsPercent: plan.thresholds,
        hysteresis: plan.hysteresis,
        levels: measuredLevels,
      }
    }

    const payload = {
      generator,
      species: entry.name,
      slug,
      group: entry.group,
      family: `${recipe.shape}/${recipe.barkType}`,
      seed,
      physicalScale: lod0Bounds,
      lod0,
      profiles: profileResults,
    }
    writeFileSync(join(speciesDir, `${slug}_seed${seed}.lod.json`), JSON.stringify(payload, null, 2) + '\n')

    if (seed === 1) {
      seedSummary.heightM = lod0Bounds.height
      seedSummary.lod0Triangles = lod0.totalTriangles
      seedSummary.fullLod1 = {
        factor: profileResults.full.levels[1].factor,
        triangles: profileResults.full.levels[1].totalTriangles,
        iouXY: profileResults.full.levels[1].silhouetteXY.iou,
      }
      seedSummary.fullLod2 = {
        factor: profileResults.full.levels[2].factor,
        triangles: profileResults.full.levels[2].totalTriangles,
        iouXY: profileResults.full.levels[2].silhouetteXY.iou,
      }
      seedSummary.gameLod0 = {
        factor: profileResults.game.levels[0].factor,
        triangles: profileResults.game.levels[0].totalTriangles,
        iouXY: profileResults.game.levels[0].silhouetteXY.iou,
      }
      seedSummary.mobileLod0 = {
        factor: profileResults.mobile.levels[0].factor,
        triangles: profileResults.mobile.levels[0].totalTriangles,
        iouXY: profileResults.mobile.levels[0].silhouetteXY.iou,
      }
    }
    grown.wood.dispose()
    grown.foliage.dispose()
    tree.children[0].material.dispose()
    tree.children[1].material.dispose()
  }

  manifest.species.push({
    species: entry.name,
    slug,
    group: entry.group,
    seed1: seedSummary,
  })
  console.log(
    `MEASURED ${entry.name} (${entry.group}): H=${seedSummary.heightM}m, LOD0=${seedSummary.lod0Triangles}, fullL1=${seedSummary.fullLod1.triangles}(IoU=${seedSummary.fullLod1.iouXY}), fullL2=${seedSummary.fullLod2.triangles}(IoU=${seedSummary.fullLod2.iouXY}), gameL0=${seedSummary.gameLod0.triangles}`,
  )
}

writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.species.length} species x ${seeds.length} seeds exported to tests/vegetation_fixtures/lod_measurements/`)
