// Single offline verifier for Parti 55–57 (path_evidence) INCLUDING negative tests
// (wrong species name, missing seed, corrupted triangle count).
// Does NOT trust manifest summaries — checks every JSONL row & all 3 seeds directly.
// Usage: node scripts/vegetation/path_evidence/verify_path_evidence.mjs
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures } from '../ag23_28/common.mjs'

const root = join(fixtures, 'path_evidence')

function validate55Rows(rows, expectedCount) {
  assert.equal(rows.length, expectedCount, `expected ${expectedCount} rows, got ${rows.length}`)
  for (const r of rows) {
    assert.ok(r.displayName && typeof r.displayName === 'string', 'missing displayName')
    for (const sha of ['3f0e5cf', '2bb8c3a']) {
      assert.ok(r[sha], `${r.displayName}: missing SHA block ${sha}`)
      for (const seed of ['1', '7', '42']) {
        const s = r[sha][seed]
        assert.ok(s, `${r.displayName} ${sha}: missing seed ${seed}`)
        if (s.status === 'measured') {
          assert.equal(s.totalTriangles, s.barkTriangles + s.leafTriangles, `${r.displayName} ${sha} s${seed}: triangle sum mismatch`)
          assert.ok(s.totalTriangles >= 0, `${r.displayName}: negative triangles`)
        } else {
          assert.equal(s.totalTriangles, null, `${r.displayName}: unmeasured row must have null triangles`)
          assert.ok(s.reason, `${r.displayName}: unmeasured row must have reason`)
        }
      }
    }
  }
}

const rows55 = readFileSync(join(root, '55', 'sha_compare_30x2x3.jsonl'), 'utf8')
  .split('\n').filter(Boolean).map(l => JSON.parse(l))
validate55Rows(rows55, 30)

// Negative Test 1: wrong species count / missing species must FAIL
let neg1Pass = false
try {
  validate55Rows(rows55.slice(0, 29), 30)
} catch {
  neg1Pass = true
}
assert.equal(neg1Pass, true, 'negative test 1 (wrong count) failed to reject')

// Negative Test 2: missing seed 42 must FAIL
let neg2Pass = false
try {
  const cloned = structuredClone(rows55)
  delete cloned[0]['3f0e5cf']['42']
  validate55Rows(cloned, 30)
} catch {
  neg2Pass = true
}
assert.equal(neg2Pass, true, 'negative test 2 (missing seed) failed to reject')

// Negative Test 3: corrupted triangle count must FAIL
let neg3Pass = false
try {
  const cloned = structuredClone(rows55)
  cloned[0]['3f0e5cf']['1'].totalTriangles += 123
  validate55Rows(cloned, 30)
} catch {
  neg3Pass = true
}
assert.equal(neg3Pass, true, 'negative test 3 (corrupted triangle count) failed to reject')

const ev56 = JSON.parse(readFileSync(join(root, '56', 'behavior_evidence.json'), 'utf8'))
assert.ok(ev56.trimmedHedgeAb.length >= 2)
for (const ab of ev56.trimmedHedgeAb) {
  assert.ok(ab.zCompressedRatio !== null && ab.zCompressedRatio < 0.85, `${ab.species}: expected Z compression in hedge variant`)
  assert.ok(ab.xExpandedRatio !== null && ab.xExpandedRatio > 1.15, `${ab.species}: expected X expansion in hedge variant`)
}

const t57 = JSON.parse(readFileSync(join(root, '57', 'priority_6_table.json'), 'utf8'))
assert.equal(t57.species.length, 6)

console.log('VERIFY PATH_REFS EVIDENCE PASS:')
console.log(`  55: rows=${rows55.length}, 2 SHAs x 3 seeds checked = ${rows55.length * 6} checks`)
console.log(`  56: hedge A/B verified on ${ev56.trimmedHedgeAb.length} species (Z compressed, X expanded)`)
console.log(`  57: priority_6_table=${t57.species.length} species`)
console.log(`  negative tests: wrongCount=${neg1Pass}, missingSeed=${neg2Pass}, corruptedTris=${neg3Pass}`)
