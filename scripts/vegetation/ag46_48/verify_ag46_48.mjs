// Independent offline verifier for Parti 46–48 (ag46_48).
// Usage: node scripts/vegetation/ag46_48/verify_ag46_48.mjs
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures } from '../ag23_28/common.mjs'

const root = join(fixtures, 'ag46_48')
const readJson = p => JSON.parse(readFileSync(join(root, p), 'utf8'))
const readJsonl = p => readFileSync(join(root, p), 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))

const m46 = readJson('46/manifest.json')
const r46a = readJsonl('46/approx_88_measured.jsonl')
const r46b = readJsonl('46/remaining_964_measured.jsonl')
assert.equal(r46a.length, 88)
assert.equal(r46b.length, 964)
assert.equal(r46a.length + r46b.length, 1052)
assert.equal(m46.allReproducible, true)

const m47 = readJson('47/manifest.json')
const r47 = readJsonl('47/traces_20x3.jsonl')
assert.equal(m47.totalAustralianLinked, 66)
assert.equal(m47.distinctModels, 19)
assert.equal(m47.blackwoodCountedIn66, false)
assert.equal(r47.length, 60)
assert.equal(m47.errorCount, 0)

const m48 = readJson('48/manifest.json')
const s7 = readJsonl('48/special_7_leaves.jsonl')
const rem = readJsonl('48/remaining_477.jsonl')
assert.equal(s7.length, 21)
assert.equal(m48.liveBaselineTrees, 229)
assert.equal(rem.length, 477)
assert.equal(new Set(rem.map(r => r.sourceId)).size, 477)
const jobSum = m48.rankedMutuallyExclusiveJobs.reduce((a, b) => a + b.gain, 0)
assert.ok(jobSum <= 477)

console.log('VERIFY AG46_48 PASS:')
console.log(`  46: approx88=${r46a.length}, remaining964=${r46b.length}, repro=${m46.allReproducible}`)
console.log(`  47: linked=${m47.totalAustralianLinked}, models=${m47.distinctModels}, traces=${r47.length}, err=${m47.errorCount}`)
console.log(`  48: special7Runs=${s7.length}, live=${m48.liveBaselineTrees}, remaining=${rem.length}, linked=${m48.withExistingFixture}`)
