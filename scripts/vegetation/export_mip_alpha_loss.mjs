// Measures mip-level alpha coverage loss across sparse-crown and wide-crown
// species using 8-direction orthographic projections (192->96->48->24->12->6->3)
// and raw leaf atlases, comparing standard linear mip downsampling at cutoffs
// 0.43 (upstream) and 0.50 (RayTrophi MASK), plus the alpha multiplier needed
// to preserve mip0 coverage (simulating foliage-mips.js).
//
// Does not touch C++, shader, UI, catalog, or runtime files.
// Usage: node scripts/vegetation/export_mip_alpha_loss.mjs
import { mkdirSync, writeFileSync } from 'node:fs'
import { registerHooks } from 'node:module'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '..', '..', 'tests', 'vegetation_fixtures')
const upstream = join(fixtures, 'local', 'upstream')
const outRoot = join(fixtures, 'mip_alpha_loss')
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
const tile = impostorDefaults.tile // 192
const padding = impostorDefaults.padding // 2
const cutoffUp = impostorDefaults.captureCutoff // 0.43
const cutoffEng = 0.5
const viewCount = 8
const seeds = [1, 7, 42]
const maxViewMips = 7 // 192, 96, 48, 24, 12, 6, 3

const targets = [
  { name: 'Scots Pine', crownClass: 'sparse' },
  { name: 'Aleppo Pine', crownClass: 'sparse' },
  { name: 'Gray Pine', crownClass: 'sparse' },
  { name: 'English Oak', crownClass: 'wide' },
  { name: 'Weeping Willow', crownClass: 'wide' },
  { name: 'American Basswood', crownClass: 'wide' },
]

const slugOf = name => name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '')
const round4 = v => +v.toFixed(4)
const round6 = v => +v.toFixed(6)

function computeFraming(barkGeo, leafGeo) {
  barkGeo.computeBoundingBox()
  leafGeo.computeBoundingBox()
  const box = new T.Box3()
  if (barkGeo.boundingBox) box.union(barkGeo.boundingBox)
  if (leafGeo.boundingBox) box.union(leafGeo.boundingBox)
  const center = box.getCenter(new T.Vector3())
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
    center: [center.x, center.y, center.z],
    paddedOrthoRadius: paddedRadius,
    heightM: round4(size.y),
    aspectXZOverY: size.y > 1e-6 ? round4(Math.max(size.x, size.z) / size.y) : 0,
  }
}

function sampleAlphaNearest(atlasData, w, h, u, v) {
  const uu = Math.min(1, Math.max(0, u))
  const vv = Math.min(1, Math.max(0, v))
  const px = Math.min(w - 1, Math.max(0, Math.floor(uu * w)))
  const py = Math.min(h - 1, Math.max(0, Math.floor((1 - vv) * h)))
  return atlasData[(py * w + px) * 4 + 3] / 255
}

// Rasterizes continuous [0,1] alpha mask at 192x192 (bark=1, leaf=real atlas alpha >= 0.43).
function rasterizeViewAlpha(barkGeo, leafGeo, leafAtlas, framing, yawDeg) {
  const rad = (yawDeg * Math.PI) / 180
  const rx = Math.cos(rad)
  const rz = -Math.sin(rad)
  const [cx, cy, cz] = framing.center
  const invSpan = 0.5 / framing.paddedOrthoRadius

  const alpha = new Float32Array(tile * tile)
  const aw = leafAtlas.width
  const ah = leafAtlas.height
  const atlasData = leafAtlas.data

  function draw(geo, isLeaf) {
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
            alpha[p] = 1
          } else if (alpha[p] < 1) {
            const a = sampleAlphaNearest(
              atlasData, aw, ah,
              w0 * u0 + w1 * u1 + w2 * u2,
              w0 * v0 + w1 * v1 + w2 * v2,
            )
            if (a > alpha[p]) alpha[p] = a
          }
        }
      }
    }
  }

  draw(barkGeo, false)
  draw(leafGeo, true)
  return alpha
}

function downsampleBox2x(srcBuf, w, h) {
  const nw = Math.max(1, w >> 1)
  const nh = Math.max(1, h >> 1)
  const out = new Float32Array(nw * nh)
  for (let y = 0; y < nh; y++) {
    const sy0 = Math.min(h - 1, y * 2)
    const sy1 = Math.min(h - 1, y * 2 + 1)
    for (let x = 0; x < nw; x++) {
      const sx0 = Math.min(w - 1, x * 2)
      const sx1 = Math.min(w - 1, x * 2 + 1)
      out[y * nw + x] =
        0.25 * (srcBuf[sy0 * w + sx0] + srcBuf[sy0 * w + sx1] + srcBuf[sy1 * w + sx0] + srcBuf[sy1 * w + sx1])
    }
  }
  return { buf: out, w: nw, h: nh }
}

function coverageAt(buf, cutoff, scale = 1) {
  let hit = 0
  for (let i = 0; i < buf.length; i++) {
    if (Math.min(1, buf[i] * scale) >= cutoff) hit++
  }
  return hit / buf.length
}

// Binary search for alpha multiplier restoring target coverage at cutoff.
function solveScaleForCoverage(buf, cutoff, targetCov) {
  if (targetCov <= 0) return 1
  if (coverageAt(buf, cutoff, 1) >= targetCov) return 1
  let lo = 1
  let hi = 16
  for (let iter = 0; iter < 20; iter++) {
    const mid = 0.5 * (lo + hi)
    if (coverageAt(buf, cutoff, mid) >= targetCov) hi = mid
    else lo = mid
  }
  return round4(hi)
}

function analyzeMipChain(baseBuf, baseW, baseH, maxLevels) {
  const levels = []
  let buf = baseBuf
  let w = baseW
  let h = baseH
  let ref043 = 0
  let ref050 = 0
  for (let lvl = 0; lvl < maxLevels; lvl++) {
    const c43 = coverageAt(buf, cutoffUp)
    const c50 = coverageAt(buf, cutoffEng)
    if (lvl === 0) {
      ref043 = c43
      ref050 = c50
    }
    levels.push({
      mip: lvl,
      size: `${w}x${h}`,
      cov043: round6(c43),
      cov050: round6(c50),
      retention043: ref043 > 0 ? round4(c43 / ref043) : 1,
      retention050: ref050 > 0 ? round4(c50 / ref050) : 1,
      lossPercent050: ref050 > 0 ? round4((1 - c50 / ref050) * 100) : 0,
      restoreScale050: solveScaleForCoverage(buf, cutoffEng, ref050),
    })
    if (w <= 1 && h <= 1) break
    const next = downsampleBox2x(buf, w, h)
    buf = next.buf
    w = next.w
    h = next.h
  }
  return levels
}

mkdirSync(outRoot, { recursive: true })

const manifest = {
  generator,
  three: '0.187.0',
  tile,
  viewCount,
  seeds,
  cutoffUpstream: cutoffUp,
  cutoffEngine: cutoffEng,
  species: [],
}

for (const target of targets) {
  const slug = slugOf(target.name)
  const speciesDir = join(outRoot, slug)
  mkdirSync(speciesDir, { recursive: true })
  let seed1Summary = null

  for (const seed of seeds) {
    const recipe = rules({ species: target.name, seed })
    const grown = grow(recipe)
    const leafMaps = generateMaps(recipe, 'leaf')
    const leafAtlas = leafMaps.albedo.image
    const framing = computeFraming(grown.wood, grown.foliage)

    // Raw leaf atlas mip chain
    const atlasAlpha = new Float32Array(leafAtlas.width * leafAtlas.height)
    for (let i = 0; i < atlasAlpha.length; i++) atlasAlpha[i] = leafAtlas.data[i * 4 + 3] / 255
    const leafAtlasMips = analyzeMipChain(atlasAlpha, leafAtlas.width, leafAtlas.height, 7)

    // 8-direction projected view mip chains
    const perViewMips = []
    for (let v = 0; v < viewCount; v++) {
      const yawDeg = v * (360 / viewCount)
      const viewBuf = rasterizeViewAlpha(grown.wood, grown.foliage, leafAtlas, framing, yawDeg)
      perViewMips.push({ yawDeg, mips: analyzeMipChain(viewBuf, tile, tile, maxViewMips) })
    }

    // Average across the 8 directions per mip level
    const avgViews = []
    for (let lvl = 0; lvl < maxViewMips; lvl++) {
      const entries = perViewMips.map(v => v.mips[lvl]).filter(Boolean)
      if (!entries.length) break
      const avg = fn => entries.reduce((a, e) => a + fn(e), 0) / entries.length
      avgViews.push({
        mip: lvl,
        size: entries[0].size,
        meanCov043: round6(avg(e => e.cov043)),
        meanCov050: round6(avg(e => e.cov050)),
        meanRetention043: round4(avg(e => e.retention043)),
        meanRetention050: round4(avg(e => e.retention050)),
        minRetention050: round4(Math.min(...entries.map(e => e.retention050))),
        maxLossPercent050: round4(Math.max(...entries.map(e => e.lossPercent050))),
        meanRestoreScale050: round4(avg(e => e.restoreScale050)),
      })
    }

    const payload = {
      generator,
      species: target.name,
      slug,
      crownClass: target.crownClass,
      family: `${recipe.shape}/${recipe.barkType}`,
      seed,
      heightM: framing.heightM,
      aspectXZOverY: framing.aspectXZOverY,
      leafAtlasMips,
      viewMeanMips: avgViews,
      views: perViewMips,
    }
    writeFileSync(join(speciesDir, `${slug}_seed${seed}.mip.json`), JSON.stringify(payload, null, 2) + '\n')

    if (seed === 1) {
      seed1Summary = {
        crownClass: target.crownClass,
        heightM: framing.heightM,
        aspectXZOverY: framing.aspectXZOverY,
        atlasMip0: leafAtlasMips[0].cov050,
        atlasMip3Ret050: leafAtlasMips[3]?.retention050 ?? null,
        atlasMip4Ret050: leafAtlasMips[4]?.retention050 ?? null,
        viewMip0: avgViews[0].meanCov050,
        viewMip2Ret050: avgViews[2]?.meanRetention050 ?? null,
        viewMip3Ret050: avgViews[3]?.meanRetention050 ?? null,
        viewMip4Ret050: avgViews[4]?.meanRetention050 ?? null,
        viewMip3RestoreScale: avgViews[3]?.meanRestoreScale050 ?? null,
      }
    }

    grown.wood.dispose()
    grown.foliage.dispose()
    for (const tex of Object.values(leafMaps)) tex.dispose()
  }

  manifest.species.push({ species: target.name, slug, seed1: seed1Summary })
  console.log(
    `MIP ${target.name} (${target.crownClass}): atlasM0=${seed1Summary.atlasMip0} M3=${seed1Summary.atlasMip3Ret050} | viewM0=${seed1Summary.viewMip0} M2=${seed1Summary.viewMip2Ret050} M3=${seed1Summary.viewMip3Ret050} M4=${seed1Summary.viewMip4Ret050} (scale@M3=${seed1Summary.viewMip3RestoreScale})`,
  )
}

writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`DONE: ${manifest.species.length} species x ${seeds.length} seeds exported to tests/vegetation_fixtures/mip_alpha_loss/`)
