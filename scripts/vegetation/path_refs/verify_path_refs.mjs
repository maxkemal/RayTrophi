// Single offline verifier for Parti 52–54 (path_refs).
// Usage: node scripts/vegetation/path_refs/verify_path_refs.mjs
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures } from '../ag23_28/common.mjs'

const root = join(fixtures, 'path_refs')
const readJson = p => JSON.parse(readFileSync(join(root, p), 'utf8'))
const readJsonl = p => readFileSync(join(root, p), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))

// 52
const m52 = readJson('52/manifest.json')
const r52 = readJsonl('52/climbers.jsonl')
assert.equal(r52.length, m52.totalCandidates)
assert.equal(m52.fallbackErrors, 0, 'Parti 52 contains silent default-species fallback errors')

// 53
const m53 = readJson('53/manifest.json')
const r53 = readJsonl('53/hedges.jsonl')
assert.equal(r53.length, m53.totalCandidates)
assert.equal(m53.fallbackErrors, 0, 'Parti 53 contains silent default-species fallback errors')

// 54
const p54 = readJson('54/reference_paths.json')
assert.equal(p54.unit, 'metres')
assert.equal(p54.paths.length, 8)
const dist = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
for (const p of p54.paths) {
  // Normal must be unit length
  const nLen = Math.hypot(p.normal[0], p.normal[1], p.normal[2])
  assert.ok(Math.abs(nLen - 1.0) < 1e-3, `${p.id}: normal not unit length (${nLen})`)
  // Spacing > 0
  assert.ok(p.spacingMeters > 0, `${p.id}: spacing must be positive`)
  // Recompute total arc length
  let len = 0
  for (let i = 1; i < p.points.length; i++) len += dist(p.points[i - 1], p.points[i])
  if (p.closed) len += dist(p.points[p.points.length - 1], p.points[0])
  assert.ok(Math.abs(len - p.totalLengthMeters) < 1e-4, `${p.id}: length mismatch ${len} vs ${p.totalLengthMeters}`)
  // Expected rejection test for gap_reject
  if (p.id === 'gap_reject') {
    const maxSeg = Math.max(...p.segmentLengthsMeters)
    assert.equal(p.expectedAccepted, false)
    assert.ok(maxSeg > p.maxSegmentStepMeters, 'gap_reject should exceed maxSegmentStepMeters')
  } else {
    assert.equal(p.expectedAccepted, true)
  }
}

console.log('VERIFY PATH_REFS PASS:')
console.log(`  52 (climbers): total=${r52.length}, measured=${m52.measuredOk}, cardOnly=${m52.cardOnlyCount}, fallbackErr=${m52.fallbackErrors}`)
console.log(`  53 (hedges):   total=${r53.length}, measured=${m53.measuredOk}, trimmed=${m53.trimmedLineEligible}, fallbackErr=${m53.fallbackErrors}`)
console.log(`  54 (paths):    total=${p54.paths.length}, accepted=${p54.paths.filter(p => p.expectedAccepted).length}, rejected=${p54.paths.filter(p => !p.expectedAccepted).length}`)
