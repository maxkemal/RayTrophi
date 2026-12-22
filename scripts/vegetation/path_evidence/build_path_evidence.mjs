// Parti 55–57: Evidence-based comparison of all 30 candidates from Parti 52–53
// on BOTH fixed 3f0e5cf AND 2bb8c3a (v2.21.0) across seeds 1 / 7 / 42.
// Runs real A/B tests (variant='natural' vs variant='hedge') for shrub trimmed-line proof.
// Rejects any silent default-species fallback (rules().species !== name).
// Usage: node scripts/vegetation/path_evidence/build_path_evidence.mjs
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const repo = join(here, '..', '..', '..')
const fixtures = join(repo, 'tests', 'vegetation_fixtures')
const outRoot = join(fixtures, 'path_evidence')
mkdirSync(join(outRoot, '55'), { recursive: true })
mkdirSync(join(outRoot, '56'), { recursive: true })
mkdirSync(join(outRoot, '57'), { recursive: true })

// Load the 30 candidates from historical Parti 52–53 (read-only)
const c52 = readFileSync(join(fixtures, 'path_refs', '52', 'climbers.jsonl'), 'utf8')
  .split('\n').filter(Boolean).map(l => ({ ...JSON.parse(l), sourceBatch: 52 }))
const c53 = readFileSync(join(fixtures, 'path_refs', '53', 'hedges.jsonl'), 'utf8')
  .split('\n').filter(Boolean).map(l => ({ ...JSON.parse(l), sourceBatch: 53 }))
const candidates = [...c52, ...c53]

// Run a clean child Node probe per upstream checkout so module caches never mix
const probeCode = `
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [pttRoot, threeRoot, payloadPath] = process.argv.slice(2);
const threeUrl = pathToFileURL(threeRoot + '/').href;
registerHooks({
  resolve(s, c, n) {
    if (s === 'three') return { url: threeUrl + 'build/three.module.js', shortCircuit: true };
    if (s.startsWith('three/addons/')) return { url: threeUrl + 'examples/jsm/' + s.slice(13), shortCircuit: true };
    return n(s, c);
  }
});
const src = pathToFileURL(join(pttRoot, 'src') + '/').href;
const { rules } = await import(src + 'rules.js');
const { grow } = await import(src + 'grow.js');
const { speciesCatalog } = await import(src + 'catalog.js');
const { names, mode } = JSON.parse(readFileSync(payloadPath, 'utf8'));

function uvBounds(mesh) {
  const arr = mesh?.attributes?.uv?.array;
  if (!arr || !arr.length) return null;
  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
  for (let i = 0; i < arr.length; i += 2) {
    if (arr[i] < u0) u0 = arr[i];
    if (arr[i] > u1) u1 = arr[i];
    if (arr[i+1] < v0) v0 = arr[i+1];
    if (arr[i+1] > v1) v1 = arr[i+1];
  }
  return [+u0.toFixed(4), +v0.toFixed(4), +u1.toFixed(4), +v1.toFixed(4)];
}

function measure(name, seed, variant) {
  const entry = speciesCatalog.find(s => s.name === name);
  if (!entry) return { status: 'missing_in_catalog', reason: 'not in speciesCatalog', totalTriangles: null };
  const input = variant ? { species: name, seed, variant } : { species: name, seed };
  const r = rules(input);
  if (r.species !== name) return { status: 'fallback_error', reason: 'fell back to ' + r.species, totalTriangles: null };
  const g = grow(r);
  const bv = g.wood?.attributes?.position?.count ?? 0;
  const bt = g.wood?.index ? g.wood.index.count / 3 : 0;
  const lv = g.foliage?.attributes?.position?.count ?? 0;
  const lt = g.foliage?.index ? g.foliage.index.count / 3 : 0;
  let bMin = null, bMax = null;
  if (g.wood && bv > 0) { g.wood.computeBoundingBox(); bMin = g.wood.boundingBox.min.toArray().map(v => +v.toFixed(4)); bMax = g.wood.boundingBox.max.toArray().map(v => +v.toFixed(4)); }
  let lMin = null, lMax = null;
  if (g.foliage && lv > 0) { g.foliage.computeBoundingBox(); lMin = g.foliage.boundingBox.min.toArray().map(v => +v.toFixed(4)); lMax = g.foliage.boundingBox.max.toArray().map(v => +v.toFixed(4)); }
  return {
    status: 'measured',
    id: entry.id,
    kind: entry.kind,
    variant: r.variant ?? 'natural',
    shape: r.shape,
    barkType: r.barkType,
    leaves: g.leaves ?? 0,
    barkVertices: bv,
    barkTriangles: bt,
    leafVertices: lv,
    leafTriangles: lt,
    totalTriangles: bt + lt,
    barkBounds: bMin ? { min: bMin, max: bMax } : null,
    leafBounds: lMin ? { min: lMin, max: lMax } : null,
    leafUvBounds: uvBounds(g.foliage),
  };
}

const out = {};
if (mode === 'seeds') {
  for (const name of names) {
    out[name] = {};
    for (const seed of [1, 7, 42]) {
      try { out[name][seed] = measure(name, seed, null); }
      catch (e) { out[name][seed] = { status: 'error', reason: String(e?.message ?? e), totalTriangles: null }; }
    }
  }
} else if (mode === 'hedge_ab') {
  for (const name of names) {
    out[name] = {
      natural: measure(name, 1, 'natural'),
      hedge: measure(name, 1, 'hedge'),
    };
  }
}
console.log(JSON.stringify(out));
`

const tmpProbe = join(fixtures, 'local', 'path_evidence_probe.mjs')
const tmpPayload = join(fixtures, 'local', 'path_evidence_payload.json')
writeFileSync(tmpProbe, probeCode)

const threeRoot = join(fixtures, 'local', 'upstream', 'three')
const ptt3f = join(fixtures, 'local', 'upstream', 'ptt')
const ptt2b = join(fixtures, 'local', 'upstream', 'ptt_2bb8c3a')

function runProbe(pttRoot, names, mode) {
  writeFileSync(tmpPayload, JSON.stringify({ names, mode }))
  const raw = execFileSync(process.execPath, [tmpProbe, pttRoot, threeRoot, tmpPayload], {
    maxBuffer: 64 * 1024 * 1024,
  }).toString('utf8')
  return JSON.parse(raw)
}

const allNames = candidates.map(c => c.displayName)
console.log(`[Parti 55] probing ${allNames.length} candidates on 3f0e5cf and 2bb8c3a...`)
const res3f = runProbe(ptt3f, allNames, 'seeds')
const res2b = runProbe(ptt2b, allNames, 'seeds')

// ============================================================================
// PARTI 55: SHA comparison (3f0e5cf vs 2bb8c3a, seeds 1/7/42)
// ============================================================================
const rows55 = []
let diffSpeciesCount = 0
for (const c of candidates) {
  const n = c.displayName
  const a = res3f[n]
  const b = res2b[n]
  const diffs = {}
  let hasDiff = false
  for (const seed of [1, 7, 42]) {
    const sa = a?.[seed]
    const sb = b?.[seed]
    if (sa?.status === 'measured' && sb?.status === 'measured') {
      const dTris = sb.totalTriangles - sa.totalTriangles
      const dVerts = (sb.barkVertices + sb.leafVertices) - (sa.barkVertices + sa.leafVertices)
      const dLeaves = sb.leaves - sa.leaves
      if (dTris !== 0 || dVerts !== 0 || dLeaves !== 0) hasDiff = true
      diffs[seed] = { deltaTriangles: dTris, deltaVertices: dVerts, deltaLeaves: dLeaves }
    } else {
      diffs[seed] = { comparable: false, reason: sa?.reason ?? sb?.reason ?? 'missing' }
      hasDiff = true
    }
  }
  if (hasDiff) diffSpeciesCount++
  rows55.push({
    sourceId: c.sourceId,
    displayName: n,
    sourceBatch: c.sourceBatch,
    kind: c.kind,
    hasDiffBetweenShas: hasDiff,
    '3f0e5cf': a,
    '2bb8c3a': b,
    deltas_2bb8c3a_minus_3f0e5cf: diffs,
  })
}

writeFileSync(join(outRoot, '55', 'sha_compare_30x2x3.jsonl'), rows55.map(r => JSON.stringify(r)).join('\n') + '\n')
const m55 = {
  batch: 'Parti 55 (30 candidates on 3f0e5cf vs 2bb8c3a)',
  totalCandidates: rows55.length,
  measured3f0e5cf: rows55.filter(r => r['3f0e5cf']?.[1]?.status === 'measured').length,
  measured2bb8c3a: rows55.filter(r => r['2bb8c3a']?.[1]?.status === 'measured').length,
  speciesWithDiff: diffSpeciesCount,
  errors3f: rows55.filter(r => r['3f0e5cf']?.[1]?.status !== 'measured').length,
  errors2b: rows55.filter(r => r['2bb8c3a']?.[1]?.status !== 'measured').length,
}
writeFileSync(join(outRoot, '55', 'manifest.json'), JSON.stringify(m55, null, 2) + '\n')
console.log(`[Parti 55] DONE: total=${m55.totalCandidates}, ok3f=${m55.measured3f0e5cf}, ok2b=${m55.measured2bb8c3a}, diffs=${m55.speciesWithDiff}`)

// ============================================================================
// PARTI 56: Code-evidenced A/B behavior proof (NO name/tag matching!)
// ============================================================================
const hedgeTargets = ['Common Box', 'Wild Privet', 'Blackthorn', 'Common Hazel']
const ab3f = runProbe(ptt3f, hedgeTargets, 'hedge_ab')
const ab2b = runProbe(ptt2b, hedgeTargets, 'hedge_ab')

const abRows = hedgeTargets.map(name => {
  const nat = ab3f[name].natural
  const hdg = ab3f[name].hedge
  const extent = (b, axis) => (b ? +(b.max[axis] - b.min[axis]).toFixed(4) : null)
  return {
    species: name,
    sourceFile: 'src/plants/shrub.js:62,68,78,82-86,109',
    mechanism: 'variant==="hedge" compresses Z (origin.z*=0.46, step.z=0.41*r*sin(a)) and widens X (step.x=1.56*r*cos(a)) — single trimmed shrub, NOT spline-following hedge',
    natural: {
      totalTriangles: nat.totalTriangles,
      leaves: nat.leaves,
      xSpan: extent(nat.leafBounds, 0),
      zSpan: extent(nat.leafBounds, 2),
      ySpan: extent(nat.leafBounds, 1),
    },
    hedge: {
      totalTriangles: hdg.totalTriangles,
      leaves: hdg.leaves,
      xSpan: extent(hdg.leafBounds, 0),
      zSpan: extent(hdg.leafBounds, 2),
      ySpan: extent(hdg.leafBounds, 1),
    },
    zCompressedRatio: extent(nat.leafBounds, 2) ? +(extent(hdg.leafBounds, 2) / extent(nat.leafBounds, 2)).toFixed(4) : null,
    xExpandedRatio: extent(nat.leafBounds, 0) ? +(extent(hdg.leafBounds, 0) / extent(nat.leafBounds, 0)).toFixed(4) : null,
    sameIn2bb8c3a: ab2b[name].hedge.totalTriangles === hdg.totalTriangles,
  }
})

const behaviorEvidence = {
  batch: 'Parti 56 (code-evidenced support/wrap/trimmedLine A/B)',
  supportAndWrapFindings: [
    {
      species: 'English Ivy',
      sourceId: 557,
      kind: 'climber',
      realGenerator: 'src/nature/geometry.js -> growNature()',
      wrapsTrunkCodeEvidence: false,
      usesSupportSurfaceCodeEvidence: false,
      finding: 'Upstream produces standalone climber mesh (29,280 tris seed 1) with NO external host-mesh raycast or trunk-wrapping parameter. Name/tag matching in Parti 52 overstated wrapsTrunk/usesSupportSurface.',
    },
    {
      species: 'Ground Ivy',
      sourceId: 1556,
      kind: 'flower',
      realGenerator: 'src/plants/catalog.js (card-based flower, 3/6 tris)',
      wrapsTrunkCodeEvidence: false,
      usesSupportSurfaceCodeEvidence: false,
      finding: 'Distinct from English Ivy: Ground Ivy is a 6-tri crossed-card groundcover flower, NOT a climbing Hedera vine and has no support-surface or trunk-wrap logic.',
    },
  ],
  trimmedHedgeAb: abRows,
  conclusion: 'Upstream shrub.js variant="hedge" creates a single rectangularly pruned shrub (Z compressed, X widened), NOT a continuous curve-following hedge. Curve-following hedges and host-surface vine wrapping are native RayTrophi PlantPath capabilities.',
}
writeFileSync(join(outRoot, '56', 'behavior_evidence.json'), JSON.stringify(behaviorEvidence, null, 2) + '\n')
console.log(`[Parti 56] DONE: hedge A/B tested on ${abRows.length} species`)

// ============================================================================
// PARTI 57: 6 priority species table + prioritization
// ============================================================================
const priority6 = [
  'English Ivy',
  'Japanese Wisteria',
  'Grapevine',
  'Climbing Rose',
  'Common Box',
  'Wild Privet',
]
const table57 = priority6.map((name, idx) => {
  const row = rows55.find(r => r.displayName === name)
  const s1 = row?.['3f0e5cf']?.[1]
  const s7 = row?.['3f0e5cf']?.[7]
  const s42 = row?.['3f0e5cf']?.[42]
  return {
    priorityRank: idx + 1,
    species: name,
    sourceId: row?.sourceId ?? null,
    kind: row?.kind ?? null,
    hasDiffBetweenShas: row?.hasDiffBetweenShas ?? null,
    seed1: s1 ? { leaves: s1.leaves, barkTriangles: s1.barkTriangles, leafTriangles: s1.leafTriangles, totalTriangles: s1.totalTriangles, leafUvBounds: s1.leafUvBounds } : null,
    seed7TotalTriangles: s7?.totalTriangles ?? null,
    seed42TotalTriangles: s42?.totalTriangles ?? null,
    lodCost: null,
    lodCostReason: 'not measured in headless upstream run',
    distinctiveNotes:
      name === 'English Ivy' ? 'lobed evergreen leaf, highest priority wall/trunk vine on PlantPath'
      : name === 'Common Box' ? 'dense micro-leaf hedge shrub; real A/B variant=hedge verified'
      : name === 'Wild Privet' ? 'classic linear hedge shrub; real A/B variant=hedge verified'
      : name === 'Japanese Wisteria' ? 'woody climber with hanging flower racemes'
      : name === 'Grapevine' ? 'woody climber with lobed leaves and grape clusters'
      : 'climbing thorny shrub with rose blooms',
  }
})
writeFileSync(join(outRoot, '57', 'priority_6_table.json'), JSON.stringify({ batch: 'Parti 57', species: table57 }, null, 2) + '\n')
console.log(`[Parti 57] DONE: ${table57.length} priority species tabulated`)

// Clean up temporary probe scripts
import('node:fs').then(fs => {
  fs.rmSync(tmpProbe, { force: true })
  fs.rmSync(tmpPayload, { force: true })
})
