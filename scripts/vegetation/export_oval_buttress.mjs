// ProcThreeTree v2.20.0 references for the three buttressed trees held from oval waves 3–4.
import { execFileSync } from 'node:child_process'
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmdirSync,
  unlinkSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'

const here = dirname(fileURLToPath(import.meta.url))
const fixtures = join(here, '../../tests/vegetation_fixtures')
const root = join(fixtures, 'oval_buttress')
const generator = '3f0e5cf63ac037567bad71b8d886efa21f92c377'
const repo = join(fixtures, 'local/upstream/ptt')
assert.equal(execFileSync('git', ['-C', repo, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim(), generator)
const seeds = [1, 7, 42]
const exportedSpecies = ['Giant Yellow Fig', 'Wild Fig', 'Cariniana legalis'].map(name =>
  ({ species: name, slug: name.toLowerCase().replaceAll(' ', '_') }))

for (const { species: name, slug } of exportedSpecies) {
  const dir = join(root, slug)
  mkdirSync(dir, { recursive: true })
  for (const seed of seeds) {
    const temp = mkdtempSync(join(dir, '.reference-'))
    try {
      execFileSync(process.execPath, [join(here, 'fixture.mjs'), '--species', name,
        '--seed', String(seed), '--plain', '--out', temp])
      const summary = JSON.parse(readFileSync(join(temp, 'summary.json'), 'utf8'))
      assert.equal(summary.species, name)
      assert.equal(summary.seed, seed)
      assert.ok(summary.leaves > 0 && summary.geometry.bark.triangles > 0)
      for (const key of ['recipe', 'summary']) {
        copyFileSync(join(temp, key + '.json'), join(dir, slug + '_seed' + seed + '.' + key + '.json'))
      }
      console.log(name, seed, summary.leaves)
    } finally {
      for (const file of readdirSync(temp)) unlinkSync(join(temp, file))
      rmdirSync(temp)
    }
  }
}
writeFileSync(join(root, 'manifest.json'), JSON.stringify({ generator, seeds, exportedSpecies }, null, 2) + '\n')
