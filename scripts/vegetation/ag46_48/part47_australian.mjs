// Parti 47: Links all 66 Australian crown trees to the 19 crown models and runs
// instrumented upstream fixture.mjs for 1 representative per model (19) + Blackwood (audit)
// across seeds 1 / 7 / 42. Records leaders, branch attach ratios, RNG order, boleRadius
// metadata, and gumSkin info.
// Usage: node scripts/vegetation/ag46_48/part47_australian.mjs
import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fixtures, generator, repo, rules, slugOf } from '../ag23_28/common.mjs'
import { src } from '../upstream.mjs'

const { australianCrowns, eucalypts } = await import(src + 'plants/australian-trees.js')
const outDir = join(fixtures, 'ag46_48', '47')
const tmpRoot = join(fixtures, 'local', 'ag47_tmp')
mkdirSync(outDir, { recursive: true })
mkdirSync(tmpRoot, { recursive: true })

const models = JSON.parse(readFileSync(join(fixtures, 'ag34_45', '43', 'crown_models.json'), 'utf8'))
const entries66 = readFileSync(join(fixtures, 'ag34_45', '43', 'entries.jsonl'), 'utf8')
  .split('\n').filter(Boolean).map(l => JSON.parse(l))

// Save 66 -> 19 link map
writeFileSync(
  join(outDir, 'crown_models_66_linked.json'),
  JSON.stringify(
    {
      generator,
      totalTrees: entries66.length,
      distinctModels: models.length,
      blackwoodCountedIn66: false,
      models,
    },
    null,
    2,
  ) + '\n',
)

const targets = [
  ...models.map(m => ({ modelId: m.modelId, species: m.sampleSpecies, isAuditOnly: false })),
  { modelId: 'audit_blackwood', species: 'Blackwood', isAuditOnly: true },
]

const seeds = [1, 7, 42]
const traceRows = []
let errors = 0

for (const t of targets) {
  const slug = slugOf(t.species)
  const cw = australianCrowns[t.species]
  const isEucalypt = !!eucalypts[t.species]
  for (const seed of seeds) {
    const tmpOut = join(tmpRoot, `${slug}_s${seed}`)
    mkdirSync(tmpOut, { recursive: true })
    try {
      execFileSync(
        process.execPath,
        [join(repo, 'scripts', 'vegetation', 'fixture.mjs'), '--species', t.species, '--seed', String(seed), '--wood', '--out', tmpOut],
        { stdio: 'pipe' },
      )
      const recipe = JSON.parse(readFileSync(join(tmpOut, 'recipe.json'), 'utf8'))
      const trace = JSON.parse(readFileSync(join(tmpOut, 'trace.json'), 'utf8'))
      const sum = JSON.parse(readFileSync(join(tmpOut, 'summary.json'), 'utf8'))

      const levelCounts = {}
      const level1Radii = []
      let trunkLimb = null
      for (const l of trace.limbs) {
        levelCounts[l.level] = (levelCounts[l.level] ?? 0) + 1
        if (l.level === 0 && !trunkLimb) trunkLimb = l
        if (l.level === 1) level1Radii.push(+(l.radius / (recipe.radius || 1)).toFixed(4))
      }

      traceRows.push({
        modelId: t.modelId,
        species: t.species,
        isAuditOnly: t.isAuditOnly,
        seed,
        status: 'ok',
        family: `${recipe.shape}/${recipe.barkType}`,
        isEucalypt,
        usesGumScaffold: isEucalypt,
        usesGumSkin: isEucalypt && ['smooth', 'spotted', 'scribbly', 'ribbon', 'mottled'].includes(recipe.barkType),
        crownParams: cw,
        adultLength: cw?.adultLength ?? null,
        boleRadiusBase: recipe.radius,
        trunkVertexCount: trunkLimb?.woodVertices ?? null,
        leadersLevel1Count: levelCounts['1'] ?? 0,
        limbsByLevel: levelCounts,
        totalLimbs: trace.limbs.length,
        level1RadiusRatios: level1Radii.slice(0, 12),
        rngStreamCount: trace.rng.length,
        rngDrawsPerStream: trace.rng.map(s => s.draws),
        barkVertices: sum.geometry.bark.vertices,
        barkTriangles: sum.geometry.bark.triangles,
        leaves: sum.leaves,
      })
    } catch (err) {
      errors++
      traceRows.push({
        modelId: t.modelId,
        species: t.species,
        isAuditOnly: t.isAuditOnly,
        seed,
        status: 'error',
        error: String(err?.message ?? err),
      })
    } finally {
      rmSync(tmpOut, { recursive: true, force: true })
    }
  }
  console.log(`[Parti 47] traced ${t.modelId}: ${t.species} (seeds 1/7/42)`)
}

rmSync(tmpRoot, { recursive: true, force: true })
writeFileSync(join(outDir, 'traces_20x3.jsonl'), traceRows.map(r => JSON.stringify(r)).join('\n') + '\n')
writeFileSync(
  join(outDir, 'blackwood_3seed.json'),
  JSON.stringify(traceRows.filter(r => r.isAuditOnly), null, 2) + '\n',
)

const manifest = {
  generator,
  batch: 'Parti 47 (Australian crown traces)',
  totalAustralianLinked: entries66.length,
  distinctModels: models.length,
  tracedTargets: targets.length,
  seeds,
  totalTraceRuns: traceRows.length,
  okCount: traceRows.filter(r => r.status === 'ok').length,
  errorCount: errors,
  blackwoodCountedIn66: false,
}
writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(`[Parti 47] DONE: ok=${manifest.okCount}/${manifest.totalTraceRuns}, errors=${errors}`)
