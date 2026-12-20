// Offline triage only. A similar recipe does not establish native geometry parity.
// node scripts/vegetation/group_catalog.mjs [--json]
import { src } from './upstream.mjs'

const { speciesCatalog } = await import(src + 'catalog.js')
const { rules } = await import(src + 'rules.js')
const anchors = ['English Oak', 'Scots Pine', 'Weeping Willow']
const families = new Map()
const kinds = {}
const deferred = {}
const signature = p => p.shape + '/' + p.barkType

for (const name of anchors) {
  const base = rules({ species: name })
  families.set(signature(base), { base, candidates: [] })
}

for (const item of speciesCatalog) {
  kinds[item.kind] = (kinds[item.kind] ?? 0) + 1
  if (!item.isTree || anchors.includes(item.name)) continue
  const recipe = rules({ species: item.name })
  if (recipe.species !== item.name) throw new Error('Unresolved tree: ' + item.name)
  const family = families.get(signature(recipe))
  if (!family) {
    const key = signature(recipe)
    deferred[key] = (deferred[key] ?? 0) + 1
    continue
  }
  // Mirror the non-species gates in PttGrow and PttLeaves for triage only.
  const blocked = []
  for (const [field, accepted] of Object.entries({
    habit: ['natural'], organ: ['native', 'none'], branchCards: ['off'],
    detail: ['balanced'], leafForm: ['native'], pinnae: [null, 0],
  })) {
    if (!accepted.includes(recipe[field])) blocked.push(field)
  }
  const changed = Object.keys(recipe).filter(k => k !== 'species' &&
    JSON.stringify(recipe[k]) !== JSON.stringify(family.base[k]))
  family.candidates.push({ name: item.name, botanical: item.botanicalName, blocked, changed })
}

const batches = Array.from(families, ([pair, { base, candidates }]) => {
  candidates.sort((a, b) => a.blocked.length - b.blocked.length ||
    a.changed.length - b.changed.length || a.name.localeCompare(b.name, 'en'))
  return { pair, reference: base.species, candidates }
})
const trees = speciesCatalog.filter(item => item.isTree).length
const related = batches.flatMap(b => b.candidates)
const other = Object.values(deferred).reduce((a, b) => a + b, 0)
if (trees !== other + related.length + anchors.length) throw new Error('Catalog mismatch')
const summary = { total: speciesCatalog.length, trees, anchors: anchors.length,
  related: related.length, blocked: related.filter(c => c.blocked.length).length, other }
if (process.argv.includes('--json')) {
  console.log(JSON.stringify({ summary, kinds, batches, deferred }, null, 2))
} else {
  console.log(summary)
  for (const { reference, pair, candidates } of batches) {
    console.log(reference, pair, candidates.length)
    for (const c of candidates) {
      console.log(' ', c.name, c.changed.length, c.blocked.join(',') || 'needs verification')
    }
  }
}
