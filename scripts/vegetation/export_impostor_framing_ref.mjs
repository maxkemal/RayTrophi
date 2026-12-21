// Researches and exports 8-direction orthographic alpha coverage and exact
// upstream physical framing reference for English Oak, Scots Pine, and
// Weeping Willow (seeds 1, 7, 42).
//
// Why pure-CPU software rasterization instead of bakeImpostor():
//   Upstream ptt/src/impostor.js bakeImpostor() requires a live WebGL2
//   renderer (WebGLRenderTarget MRT + GLSL3 ShaderMaterial). Headless Node
//   has no WebGL2 context, and no pre-baked 8-view impostor atlas images exist
//   in tests/vegetation_fixtures/. This script reproduces the exact framing math
//   (impostor.js:111-130) and samples the real generateMaps(recipe, 'leaf')
//   alpha channel across all 8 azimuth views (yaw = 0..315 step 45, pitch = 0).
//
// Does not touch C++, .inl, UI, catalog, or runtime files.
// Usage: node scripts/vegetation/export_impostor_framing_ref.mjs
import { mkdirSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'impostor_framing_ref')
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
const { generateMaps } = await import(src + 'maps.js')
const { impostorDefaults } = await import(src + 'impostor-settings.js')

const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const speciesList = ['English Oak', 'Scots Pine', 'Weeping Willow']
const seeds = [1, 7, 42]
const tile = impostorDefaults.tile // 192
const padding = impostorDefaults.padding // 2
const captureCutoff = impostorDefaults.captureCutoff // 0.43
const engineCutoff = 0.5
const viewCount = 8

const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
const round4 = v => +v.toFixed(4)
const round6 = v => +v.toFixed(6)

function computeFraming(barkGeo, leafGeo, pivotMode) {
  barkGeo.computeBoundingBox()
  leafGeo.computeBoundingBox()
  const box = new T.Box3()
  if (barkGeo.boundingBox) box.union(barkGeo.boundingBox)
  if (leafGeo.boundingBox) box.union(leafGeo.boundingBox)
  const center = box.getCenter(new T.Vector3())
  if (pivotMode === 'trunk') center.set(0, center.y, 0)

  const pos = new T.Vector3()
  let maxDistSq = 0
  for (const geo of [barkGeo, leafGeo]) {
    const attr = geo.attributes.position
    for (let i = 0; i < attr.count; i++) {
      pos.fromBufferAttribute(attr, i)
      const d2 = center.distanceToSquared(pos)
      if (d2 > maxDistSq) maxDistSq = d2
    }
  }
  const sphereRadius = Math.sqrt(maxDistSq)
  const paddedRadius = (sphereRadius * tile) / (tile - 2 * padding)
  const size = new T.Vector3()
  box.getSize(size)
  return {
    pivotMode,
    tile,
    padding,
    boundsMin: [round4(box.min.x), round4(box.min.y), round4(box.min.z)],
    boundsMax: [round4(box.max.x), round4(box.max.y), round4(box.max.z)],
    boundsSize: [round4(size.x), round4(size.y), round4(size.z)],
    center: [round4(center.x), round4(center.y), round4(center.z)],
    boundingSphereRadius: round4(sphereRadius),
    paddedOrthoRadius: round4(paddedRadius),
    planeSize: round4(2 * paddedRadius),
    cameraDistance: round4(2 * paddedRadius),
    near: round4(paddedRadius),
    far: round4(3 * paddedRadius),
  }
}

function measureLeafAtlasAlpha(imageData) {
  const { data, width, height } = imageData
  const pixels = width * height
  let pass043 = 0
  let pass050 = 0
  for (let i = 0; i < pixels; i++) {
    const a = data[i * 4 + 3] / 255
    if (a >= captureCutoff) pass043++
    if (a >= engineCutoff) pass050++
  }
  return {
    width,
    height,
    coverageAt043: round6(pass043 / pixels),
    coverageAt050: round6(pass050 / pixels),
    delta043To050: round6((pass043 - pass050) / pixels),
  }
}

function sampleAlphaNearest(atlasData, w, h, u, v) {
  const uu = Math.min(1, Math.max(0, u))
  const vv = Math.min(1, Math.max(0, v))
  const px = Math.min(w - 1, Math.max(0, Math.floor(uu * w)))
  const py = Math.min(h - 1, Math.max(0, Math.floor((1 - vv) * h)))
  return atlasData[(py * w + px) * 4 + 3] / 255
}

// Pure-CPU orthographic triangle rasterizer producing binary occupancy masks
// for bark, leaf>=0.43, and leaf>=0.50 at exact impostor tile resolution.
function rasterizeView(barkGeo, leafGeo, leafAtlas, framing, yawDeg) {
  const rad = (yawDeg * Math.PI) / 180
  const dx = Math.sin(rad)
  const dz = Math.cos(rad)
  // Camera right = normalize(cross(up, dir)) = (cos a, 0, -sin a), up = (0, 1, 0)
  const rx = Math.cos(rad)
  const rz = -Math.sin(rad)
  const cx = framing.center[0]
  const cy = framing.center[1]
  const cz = framing.center[2]
  const invSpan = 0.5 / framing.paddedOrthoRadius

  const pixels = tile * tile
  const barkMask = new Uint8Array(pixels)
  const leafMask043 = new Uint8Array(pixels)
  const leafMask050 = new Uint8Array(pixels)
  const atlasData = leafAtlas.data
  const aw = leafAtlas.width
  const ah = leafAtlas.height

  function rasterPart(geo, isLeaf) {
    const pos = geo.attributes.position.array
    const uv = isLeaf ? geo.attributes.uv.array : null
    const idx = geo.index.array
    for (let t = 0; t < idx.length; t += 3) {
      const i0 = idx[t]
      const i1 = idx[t + 1]
      const i2 = idx[t + 2]

      const x0 = ((pos[i0 * 3] - cx) * rx + (pos[i0 * 3 + 2] - cz) * rz) * invSpan * tile + tile * 0.5
      const y0 = (-(pos[i0 * 3 + 1] - cy)) * invSpan * tile + tile * 0.5
      const x1 = ((pos[i1 * 3] - cx) * rx + (pos[i1 * 3 + 2] - cz) * rz) * invSpan * tile + tile * 0.5
      const y1 = (-(pos[i1 * 3 + 1] - cy)) * invSpan * tile + tile * 0.5
      const x2 = ((pos[i2 * 3] - cx) * rx + (pos[i2 * 3 + 2] - cz) * rz) * invSpan * tile + tile * 0.5
      const y2 = (-(pos[i2 * 3 + 1] - cy)) * invSpan * tile + tile * 0.5

      const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)))
      const maxX = Math.min(tile - 1, Math.ceil(Math.max(x0, x1, x2)))
      const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)))
      const maxY = Math.min(tile - 1, Math.ceil(Math.max(y0, y1, y2)))
      if (minX > maxX || minY > maxY) continue

      const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
      if (Math.abs(area) < 1e-6) continue
      const invArea = 1 / area

      let u0 = 0, v0 = 0, u1 = 0, v1 = 0, u2 = 0, v2 = 0
      if (isLeaf) {
        u0 = uv[i0 * 2]; v0 = uv[i0 * 2 + 1]
        u1 = uv[i1 * 2]; v1 = uv[i1 * 2 + 1]
        u2 = uv[i2 * 2]; v2 = uv[i2 * 2 + 1]
      }

      for (let py = minY; py <= maxY; py++) {
        const sy = py + 0.5
        const row = py * tile
        for (let px = minX; px <= maxX; px++) {
          const sx = px + 0.5
          const w0 = ((x1 - sx) * (y2 - sy) - (x2 - sx) * (y1 - sy)) * invArea
          if (w0 < 0) continue
          const w1 = ((x2 - sx) * (y0 - sy) - (x0 - sx) * (y2 - sy)) * invArea
          if (w1 < 0) continue
          const w2 = 1 - w0 - w1
          if (w2 < 0) continue
          const p = row + px
          if (!isLeaf) {
            barkMask[p] = 1
          } else {
            if (leafMask050[p]) continue
            const a = sampleAlphaNearest(
              atlasData, aw, ah,
              w0 * u0 + w1 * u1 + w2 * u2,
              w0 * v0 + w1 * v1 + w2 * v2,
            )
            if (a >= captureCutoff) {
              leafMask043[p] = 1
              if (a >= engineCutoff) leafMask050[p] = 1
            }
          }
        }
      }
    }
  }

  rasterPart(barkGeo, false)
  rasterPart(leafGeo, true)

  let barkPx = 0
  let leaf043Px = 0
  let leaf050Px = 0
  let comb043Px = 0
  let comb050Px = 0
  let minPxX = tile, maxPxX = -1, minPxY = tile, maxPxY = -1
  for (let py = 0; py < tile; py++) {
    const row = py * tile
    for (let px = 0; px < tile; px++) {
      const p = row + px
      const b = barkMask[p]
      const l43 = leafMask043[p]
      const l50 = leafMask050[p]
      if (b) barkPx++
      if (l43) leaf043Px++
      if (l50) leaf050Px++
      if (b || l43) {
        comb043Px++
        if (px < minPxX) minPxX = px
        if (px > maxPxX) maxPxX = px
        if (py < minPxY) minPxY = py
        if (py > maxPxY) maxPxY = py
      }
      if (b || l50) comb050Px++
    }
  }

  return {
    yawDeg,
    direction: [round4(dx), 0, round4(dz)],
    barkCoverage: round6(barkPx / pixels),
    leafCoverage043: round6(leaf043Px / pixels),
    leafCoverage050: round6(leaf050Px / pixels),
    combinedAlphaCoverage043: round6(comb043Px / pixels),
    combinedAlphaCoverage050: round6(comb050Px / pixels),
    cutoffDiffFraction: round6((comb043Px - comb050Px) / pixels),
    occupiedBoundsPx: maxPxX >= 0 ? [minPxX, minPxY, maxPxX, maxPxY] : null,
    fillRatioX: maxPxX >= 0 ? round4((maxPxX - minPxX + 1) / tile) : 0,
    fillRatioY: maxPxY >= 0 ? round4((maxPxY - minPxY + 1) / tile) : 0,
  }
}

mkdirSync(outRoot, { recursive: true })

const manifest = {
  generator,
  three: '0.187.0',
  method: 'pure-cpu-orthographic-software-rasterizer',
  upstreamWebGlBakeSupportedInNode: false,
  reason: 'Upstream ptt/src/impostor.js bakeImpostor() requires a live WebGL2 renderer (WebGLRenderTarget MRT + GLSL3 ShaderMaterial). No pre-rendered 8-view impostor atlas images exist in tests/vegetation_fixtures/.',
  tile,
  padding,
  captureCutoff,
  engineCutoff,
  viewCount,
  seeds,
  species: [],
}

for (const name of speciesList) {
  const slug = slugOf(name)
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })
  let seed1Summary = null

  for (const seed of seeds) {
    const recipe = rules({ species: name, seed })
    const grown = grow(recipe)
    const leafMaps = generateMaps(recipe, 'leaf')
    const leafAtlasImage = leafMaps.albedo.image
    const leafAtlasAlpha = measureLeafAtlasAlpha(leafAtlasImage)

    const framingBounds = computeFraming(grown.wood, grown.foliage, 'bounds')
    const framingTrunk = computeFraming(grown.wood, grown.foliage, 'trunk')

    const views = []
    for (let v = 0; v < viewCount; v++) {
      views.push(rasterizeView(grown.wood, grown.foliage, leafAtlasImage, framingBounds, v * (360 / viewCount)))
    }

    const cov043List = views.map(v => v.combinedAlphaCoverage043)
    const cov050List = views.map(v => v.combinedAlphaCoverage050)
    const stats = {
      meanCoverage043: round6(cov043List.reduce((a, b) => a + b, 0) / viewCount),
      minCoverage043: round6(Math.min(...cov043List)),
      maxCoverage043: round6(Math.max(...cov043List)),
      meanCoverage050: round6(cov050List.reduce((a, b) => a + b, 0) / viewCount),
      minCoverage050: round6(Math.min(...cov050List)),
      maxCoverage050: round6(Math.max(...cov050List)),
      meanCutoffDiff: round6(views.reduce((a, v) => a + v.cutoffDiffFraction, 0) / viewCount),
      maxFillRatioX: round4(Math.max(...views.map(v => v.fillRatioX))),
      maxFillRatioY: round4(Math.max(...views.map(v => v.fillRatioY))),
    }

    const payload = {
      generator,
      species: name,
      slug,
      family: `${recipe.shape}/${recipe.barkType}`,
      seed,
      upstreamWebGlBakeSupportedInNode: false,
      leafAtlasAlpha,
      framingBounds,
      framingTrunk,
      summary: stats,
      views,
    }
    writeFileSync(join(speciesDir, `${slug}_seed${seed}.framing.json`), JSON.stringify(payload, null, 2) + '\n')

    if (seed === 1) {
      seed1Summary = {
        paddedOrthoRadiusM: framingBounds.paddedOrthoRadius,
        planeSizeM: framingBounds.planeSize,
        heightM: framingBounds.boundsSize[1],
        meanCoverage043: stats.meanCoverage043,
        meanCoverage050: stats.meanCoverage050,
        meanCutoffDiff: stats.meanCutoffDiff,
        leafAtlas043: leafAtlasAlpha.coverageAt043,
        leafAtlas050: leafAtlasAlpha.coverageAt050,
        maxFillRatioX: stats.maxFillRatioX,
        maxFillRatioY: stats.maxFillRatioY,
      }
    }

    grown.wood.dispose()
    grown.foliage.dispose()
    for (const tex of Object.values(leafMaps)) tex.dispose()
  }

  manifest.species.push({ species: name, slug, seed1: seed1Summary })
  console.log(
    `FRAMED ${name}: R=${seed1Summary.paddedOrthoRadiusM}m, plane=${seed1Summary.planeSizeM}m, cov043=${seed1Summary.meanCoverage043}, cov050=${seed1Summary.meanCoverage050}, fill=${seed1Summary.maxFillRatioX}x${seed1Summary.maxFillRatioY}`,
  )
}

writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.species.length} species x ${seeds.length} seeds exported to tests/vegetation_fixtures/impostor_framing_ref/`)
