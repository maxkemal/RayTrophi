// Generates include/Vegetation/PttRecipeFields.inl from upstream rules().
// Presets and limits are converted by this script, never typed by hand.
// node recipe_table.mjs  (all VEG1 presets)
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { repo, src } from './upstream.mjs'

const { rules, plantLimits, options } = await import(src + 'rules.js')
const { integers, profileKeys } = await import(src + 'designer.js')

const checkOnly = process.argv[2] === '--check'
const speciesList = process.argv.slice(checkOnly ? 3 : 2)
const defaults = !speciesList.length
const spruces = ['Sitka Spruce', 'White Spruce', 'Blue Spruce', 'Norway Spruce',
  'West Himalayan Spruce', 'Red Spruce',
  'Engelmann Spruce', 'Serbian Spruce', 'Oriental Spruce']
const pines = ['Chinese Pine', 'Slash Pine', 'Japanese Red Pine', 'Japanese White Pine',
  'Limber Pine', 'Virginia Pine', 'Gray Pine', 'Two-needle Pinyon',
  'Chir Pine', 'Rocky Mountain Bristlecone Pine', 'Mountain Pine']
const broadleaves = ['Black Oak', 'Mongolian Oak', 'Southern Red Oak', 'Turkey Oak',
  'Humboldt Willow', 'Sweet Chestnut', 'White Willow', 'Pin Oak',
  'American Basswood', 'Siberian Elm', 'Chestnut Oak', 'Kermes Oak',
  'Portuguese Oak', 'Southern Live Oak', 'Japanese Beech', 'American Beech',
  'Sawtooth Oak', 'Fiddle-leaf Fig', 'Balsam Poplar', 'White Poplar', 'European Aspen', 'Wych Elm',
  'English Holly', 'Red Alder', 'American Hornbeam', 'Sacred Fig',
  'Carob', 'Neem', 'African Blackwood', 'Chinese Pistache',
  'Mopane', 'Sweet Thorn', 'Indian Rosewood', 'Wild Plum',
  'Honey Locust', 'Magonia pubescens', 'Crabwood', 'Tamarind',
  'Schinopsis brasiliensis', 'Mockernut Hickory',
  'Myracrodruon urundeuva', 'Tonka Bean Tree', 'African Mahogany', 'Bigleaf Mahogany',
  'Andean Cedar', 'Longan', 'Spanish Cedar', 'South American Cedar', 'Loxopterygium huasango',
  'Silver Birch', 'Paper Birch', 'Downy Birch', 'River Birch', 'Gray Birch',
  'Erman’s Birch', 'Heart-leaved Paper Birch',
  'Breadfruit', 'Grey Alder', 'Japanese Blue Oak', 'Japanese Hornbeam',
  'Karaka', 'Oriental Hackberry', 'South American Sapote', 'White Alder',
  'White Beam', 'White Stinkwood',
  'Camphor Tree', 'Chinese Tallow Tree', 'Fremont Cottonwood', 'Grey Willow',
  'Japanese Elm', 'Japanese Linden', 'Large-leaved Lime', 'Lombardy', 'Sal',
  'Silver Lime', 'Water Tupelo', 'Giant Yellow Fig', 'Wild Fig', 'Cariniana legalis',
  'Cashew', 'Durian', 'Mexican White Oak', 'Ombu', 'Roble Beech', 'Sandpaper Tree']
// Parti 29 and 31. Keep custom growth, flowers and unported blade forms out.
broadleaves.push(
  'American Elm', 'Andean Podocarp', 'Andean Walnut', 'Baru Tree',
  'Basket Willow', 'Black Walnut', 'Black Willow', 'Blackwood',
  'Blue Oak', 'Brazilian Rosewood', 'Crack Willow', 'Gambel Oak',
  'Garry Oak', 'Kiaat', 'Konara Oak', 'Msasa',
  'Overcup Oak', 'Scarlet Oak', 'Sessile Oak', 'Shumard Oak',
  'Slippery Elm', 'Sugar Apple', 'Willow Oak', 'Arjun Tree',
  'Black Ash', 'Boxelder', 'Chilean Laurel', 'Narrow-leaved Ash',
  'Sausage Tree')
const bark30 = JSON.parse(readFileSync(join(repo, 'scripts/vegetation/bark30.json'), 'utf8'))
const { australianCrowns } = await import(src + 'plants/australian-trees.js')
const { evergreenPresets } = await import(src + 'plants/evergreens.js')
const { gumSkin } = await import(src + 'plants/gum-bark.js')
const addedBark = new Set(['block', 'cork', 'diamond', 'shaggy', 'scroll', 'fibrous',
  'fine', 'mottled', 'satin', 'lenticel'])
const trees44 = JSON.parse(readFileSync(join(repo, 'scripts/vegetation/trees44.json'), 'utf8'))
const families44 = new Set(['oval/diamond', 'oval/lenticel', 'oval/fine', 'oval/block',
  'oval/mottled', 'lance/furrowed', 'lance/plate', 'compound/reticulate', 'pine/block'])
const trees48 = JSON.parse(readFileSync(join(repo, 'scripts/vegetation/trees48.json'), 'utf8'))
const australian = ['Blackwood', ...trees48]
for (const name of [...bark30, ...trees44, ...trees48]) {
  const r = rules({ species: name })
  const supported = trees44.includes(name) ? families44.has(r.shape + '/' + r.barkType)
    : trees48.includes(name) ? ['lance/scroll', 'lance/plate', 'lance/paper', 'oval/mottled', 'oval/cork']
      .includes(r.shape + '/' + r.barkType) : addedBark.has(r.barkType)
  if (!supported || evergreenPresets[name] || gumSkin(r.barkType, name) ||
      !['oak', 'oval', 'lance', 'compound', 'pine'].includes(r.shape))
    throw Error('Unsupported bark or shape: ' + name)
  if (r.shape === 'pine') pines.push(name)
  else broadleaves.push(name)
}
if (defaults) speciesList.push('English Oak', 'Scots Pine', 'Weeping Willow', 'Aleppo Pine',
  ...pines, ...broadleaves, ...spruces)
const recipes = speciesList.map((name) => {
  const recipe = rules({ species: name })
  if (australianCrowns[name] && !australian.includes(name))
    throw Error('Australian scaffold required: ' + name)
  if (recipe.species !== name) throw Error('Unknown species: ' + name)
  return recipe
})
const keys = Object.keys(recipes[0])
for (const recipe of recipes)
  if (Object.keys(recipe).join() !== keys.join()) throw Error('Species use different recipe fields: ' + recipe.species)

// The project compiles without /utf-8, so non-ASCII species names need an explicit decision first.
function quote(text) {
  if (text === 'Erman’s Birch') return '"Erman\\xe2\\x80\\x99s Birch"'
  if (/[^ -~]/.test(text)) throw Error('Non-ASCII text in a generated C++ literal: ' + text)
  return JSON.stringify(text)
}
const lines = []
for (const key of keys) {
  const value = recipes[0][key]
  if (key === 'species') lines.push('VEG_SPECIES(species)')
  else if (key === 'leafSource' || key === 'barkSource') lines.push(`VEG_SOURCE(${key})`)
  else if (Object.hasOwn(options, key)) {
    const choices = options[key]
    if (typeof choices[0] === 'number') lines.push(`VEG_NUMBER_CHOICE(${key}, ${choices.join(', ')})`)
    else lines.push(`VEG_CHOICE(${key}, ${choices.map(quote).join(', ')})`)
  } else if (plantLimits(speciesList[0], key)) {
    const [lo, hi] = plantLimits(speciesList[0], key)
    for (const name of speciesList)
      if (plantLimits(name, key).join() !== [lo, hi].join()) throw Error('Species use different limits: ' + key)
    const macro = Object.hasOwn(profileKeys, key) ? 'VEG_OPTIONAL' : 'VEG_NUMBER'
    lines.push(`${macro}(${key}, ${lo}, ${hi}, ${integers.has(key)})`)
  } else if (/^#[0-9a-f]{6}$/i.test(value)) lines.push(`VEG_COLOUR(${key})`)
  else throw Error('Unclassified recipe field: ' + key)
}

const out = []
const header = [
  '// Generated by scripts/vegetation/recipe_table.mjs. Do not edit.',
  '// Ported from ProcThreeTree src/rules.js and src/designer.js (rules(), limits, options, integers),',
  '// commit 3f0e5cf63ac037567bad71b8d886efa21f92c377, MIT, Copyright (c) 2026 SamG-Coder and contributors.',
  '',
]
const fieldsPath = join(repo, 'RayTrophiStudio/source/include/Vegetation/PttRecipeFields.inl')
const fields = [...header, '// Field order is the JSON order of the upstream recipe.',
    '// Define the VEG_ macros before including; they are undefined at the end.', ...lines,
    ...['NUMBER', 'OPTIONAL', 'NUMBER_CHOICE', 'CHOICE', 'COLOUR', 'SOURCE', 'SPECIES'].map((m) => '#undef VEG_' + m), ''].join('\n')
if (checkOnly && readFileSync(fieldsPath, 'utf8').replaceAll('\r\n', '\n') !== fields)
  throw Error('Generated fields differ from PttRecipeFields.inl')

out.push(...header)
for (const recipe of recipes) {
  out.push(`VEG_PRESET_BEGIN(${quote(recipe.species)})`)
  for (const key of keys) {
    const value = recipe[key]
    if (value === null) out.push(`    r.${key} = std::nullopt;`)
    else out.push(`    r.${key} = ${typeof value === 'number' ? value + (Number.isInteger(value) ? '.0' : '') : quote(value)};`)
  }
  out.push('VEG_PRESET_END')
}
const presetsPath = join(repo, 'RayTrophiStudio/source/src/Vegetation/PttRecipePresets.inl')
const presets = [...out, ''].join('\n')
if (checkOnly && defaults && readFileSync(presetsPath, 'utf8').replaceAll('\r\n', '\n') !== presets)
  throw Error('Generated presets differ from PttRecipePresets.inl')
if (defaults) {
  const { speciesCatalog } = await import(src + 'catalog.js')
  const trees = new Map(speciesCatalog.filter(t => t.isTree).map(t => [t.name, t]))
  const details = [...header, '// Catalog height (metres) and tags from src/catalog.js.']
  for (const { species } of recipes) {
    const { botanicalName, height, tags } = trees.get(species)
    if (!Number.isFinite(height) || !Array.isArray(tags)) throw Error('Missing metadata: ' + species)
    details.push('    {' + [quote(species), quote(botanicalName), height,
      '{' + tags.map(quote).join(', ') + '}'].join(', ') + '},')
  }
  const detailsPath = join(repo, 'RayTrophiStudio/source/src/Vegetation/PlantCatalogData.inl')
  const data = [...details, ''].join('\n')
  if (checkOnly && readFileSync(detailsPath, 'utf8').replaceAll('\r\n', '\n') !== data)
    throw Error('Generated catalog differs from PlantCatalogData.inl')
  if (!checkOnly) writeFileSync(detailsPath, data)
  const { foliageProfile } = await import(src + 'foliage.js')
  const { woodlandCrowns } = await import(src + 'plants/woodlands.js')
  const rows = [...header, '// Pine profiles from foliageProfile and woodlandCrowns.']
  for (const species of pines) {
    const r = rules({ species })
    const f = foliageProfile(r)
    const c = woodlandCrowns[species]
    if (!c || c.widths.length !== 5 || c.spire || f.branchlet || f.tipSpray ||
        r.shape !== 'pine' || !['plate', 'furrowed', 'scaly', 'shaggy', 'block'].includes(r.barkType)) throw Error('Unsupported pine: ' + species)
    const id = species.toLowerCase().replace(/[ -]/g, '_')
    rows.push(
      'inline constexpr CrownForm ' + id + '_crown{',
      '    ' + c.stem + ', {' + c.widths.join(', ') + '},',
      '    ' + [c.arch, c.forkStart ?? 'std::nullopt', c.forkLift, false, c.tiers ?? 0,
        c.lowerDrop ?? 0].join(', ') + '};',
      'inline constexpr TreeProfile ' + id + '{',
      '    ' + quote(species) + ', GrowthForm::Conifer, "pine", ' + quote(r.barkType) + ',',
      '    6, 0.97, 0.76, 1.0, 1.0, 0.0, ' + f.width + ',',
      '    pineShoot(' + [f.pine.needle, f.pine.length, r.leafSize, f.width].join(', ') + ',',
      '              ' + [f.pine.weep, f.rise, f.pairs, f.tuft].join(', ') + '),',
      '    &' + id + '_crown};', '')
  }
  for (const species of spruces) {
    const r = rules({ species })
    const f = foliageProfile(r)
    const c = woodlandCrowns[species]
    const s = f.spruce
    if (!s || !c?.spire || c.widths.length !== 5 || c.bole || c.buttress ||
        f.branchlet || f.tipSpray ||
        r.shape !== 'needle' || r.barkType !== 'scaly')
      throw Error('Unsupported spruce: ' + species)
    const id = species.toLowerCase().replaceAll(' ', '_')
    rows.push(
      'inline constexpr SpruceShootProfile ' + id + '_shoot{',
      '    ' + [s.min, s.max, s.length, s.sweep, s.depth, s.aspect, s.scale, f.rise,
        f.pairs, f.tuft].join(', ') + '};',
      'inline constexpr CrownForm ' + id + '_crown{',
      '    ' + c.stem + ', {' + c.widths.join(', ') + '},',
      '    ' + [c.arch, c.forkStart ?? 'std::nullopt', c.forkLift, true, c.tiers ?? 0,
        c.lowerDrop ?? 0].join(', ') + '};',
      'inline constexpr TreeProfile ' + id + '{',
      '    ' + quote(species) + ', GrowthForm::Conifer, "needle", "scaly",',
      '    4, 1.0, 0.76, 1.0, 1.0, 0.0, ' + f.width + ',',
      '    {}, &' + id + '_crown, false, nullptr, 1.0, &' + id + '_shoot};', '')
  }
  const path = join(repo, 'RayTrophiStudio/source/src/Vegetation/PttPineCandidates.inl')
  const content = rows.join('\n')
  if (checkOnly && readFileSync(path, 'utf8').replaceAll('\r\n', '\n') !== content)
    throw Error('Generated pine profiles differ from PttPineCandidates.inl')
  if (!checkOnly) writeFileSync(path, content)
  const { broadleaves: habits } = await import(src + 'plants/broadleaves.js')
  const blades = [...header, '// Broadleaf profiles from foliageProfile, woodlandCrowns and broadleaves.']
  for (const species of broadleaves) {
    const habit = habits[species]?.crown
    const r = rules({ species })
    const f = foliageProfile(r)
    const c = woodlandCrowns[species]
    // Lombardy has no woodland crown, so grow.js uses the ordinary oval reach.
    const noCrown = ['Silver Birch', 'Paper Birch', 'Lombardy', 'Mulga'].includes(species)
    if ((!noCrown && c?.widths.length !== 5) || c?.bole || f.gumBlade || f.secondary ||
        f.terminalTeeth || f.juvenile || f.oak || !['native', 'none'].includes(r.organ) ||
        r.habit !== 'natural' || r.branchCards !== 'off' ||
        !bark30.includes(species) && !trees44.includes(species) && !trees48.includes(species) &&
        !['oak/furrowed', 'lance/reticulate', 'oval/furrowed', 'oval/smooth',
          'oak/plate', 'oak/reticulate', 'oval/reticulate', 'compound/reticulate',
          'lance/plate', 'lance/furrowed', 'lance/smooth',
          'oval/plate', 'oval/block', 'oval/paper', 'compound/furrowed', 'compound/plate',
          'maple/lenticel', 'round/lenticel'].includes(r.shape + '/' + r.barkType))
      throw Error('Unsupported broadleaf: ' + species)
    const id = species.toLowerCase().replaceAll('’', '').replace(/[ -]/g, '_')
    const compound = r.shape === 'compound'
    if (compound) {
      const spray = !!(f.blade || f.slender || f.divided)
      if (!Number.isInteger(f.pairs) || f.pairs < 1 || f.equalPairs || f.largeUpperPair ||
          (f.bifoliate && !f.butterfly) || f.lobedPinnae || f.finePinnules || f.alternatePinnules ||
          (f.pinnae && (!spray || f.pairs !== 4)) || (!spray && f.pairs === 1))
        throw Error('Unsupported leaflet layout: ' + species)
      blades.push(
        'inline constexpr CompoundProfile ' + id + '_leaflets{',
        '    ' + [f.pairs, f.pinnae ?? 0, f.terminal ?? true, spray, !!f.butterfly].join(', ') + ',',
        '    ' + [f.firstPair ?? 0.117, f.lastPair ?? 0, f.rise ?? 0.145, f.stagger ?? 0, f.curve ?? 0, f.tooth ?? 0].join(', ') + ',',
        '    ' + [f.slender ?? (f.butterfly ? 0.62 : 0.427), f.terminalWidth ?? 0,
          f.petiolule ?? 0, f.petiolule ?? 0.014].join(', ') + '};')
    }
    const customBlade = { 'Silver Birch': 'SilverBirch', 'River Birch': 'RiverBirch',
      'Paper Birch': 'PaperBirch', 'Old Man Banksia': 'Banksia' }[f.blade]
    const kind = compound ? 'Compound' : r.shape === 'oval' || r.shape === 'lance' ? customBlade ?? ({
      lance: 'Lance', strap: 'Strap',
      triangle: 'Triangular',
      cordate: 'Cordate', ellipse: 'Ellipse', ovate: 'Ovate', obovate: 'Obovate',
      oblong: 'Oblong', elm: 'Elm', chestnut: 'Chestnut', fiddle: 'Fiddle',
      pointed: species === 'American Beech' ? 'Beech' : 'OvalPointed',
      lobed: 'Lobed', diamond: 'Diamond'
    })[f.form] : f.waist ? 'Waist' : f.deepSinus ? 'DeepSinus' : f.pointed ? 'Pointed' :
      f.form === 'chestnut' ? 'Chestnut' : f.form === 'lance' ? 'Lance' : 'Scalloped'
    if (!kind) throw Error('Unknown blade: ' + species + ' ' + f.form)
    if (c) blades.push(
      'inline constexpr CrownForm ' + id + '_crown{',
      '    ' + c.stem + ', {' + c.widths.join(', ') + '},',
      '    ' + [c.arch, c.forkStart ?? 'std::nullopt', c.forkLift, !!c.spire, c.tiers ?? 0,
        c.lowerDrop ?? 0].join(', ') + (c.buttress ? ', true' : '') + '};')
    blades.push(
      'inline constexpr BroadleafProfile ' + id + '_blade{',
      '    BladeKind::' + kind + ', ' + [f.depth ?? (f.waist ? 0.288 : 0), f.lobes ?? 0, f.ribs ?? 8, f.teeth ?? 0,
        f.bend ?? 0, f.petiole ?? 0, f.sweep ?? 0, f.acuminate ?? 0, !!f.pointedHeart].join(', ') +
        (compound ? ', &' + id + '_leaflets' : f.arcuate ? ', nullptr, true' : '') + '};',
      'inline constexpr TreeProfile ' + id + '{',
      '    ' + quote(species) + ', GrowthForm::Spreading, ' + quote(r.shape) + ', ' + quote(r.barkType) + ',',
      '    ' + [c?.spire ? 4 : 6, c?.stem ?? 0.97, 0.76, habit?.lower ?? 1, habit?.upper ?? 1,
        habit?.tip ?? 0, f.width].join(', ') + ',',
      '    {}, ' + (c ? '&' + id + '_crown' : 'nullptr') + ', false, &' + id + '_blade, ' + (habit?.fork ?? 1) + '};', '')
  }
  const bladePath = join(repo, 'RayTrophiStudio/source/src/Vegetation/PttBroadleafProfiles.inl')
  const bladeContent = blades.join('\n')
  if (checkOnly && readFileSync(bladePath, 'utf8').replaceAll('\r\n', '\n') !== bladeContent)
    throw Error('Generated broadleaf profiles differ from PttBroadleafProfiles.inl')
  if (!checkOnly) writeFileSync(bladePath, bladeContent)
  const forms = australian.map(name => {
    const f = australianCrowns[name]
    if (!f || f.adultLength || f.arms > 5 || f.arms < 1 || gumSkin(rules({ species: name }).barkType, name))
      throw Error('Unsupported Australian crown: ' + name)
    const fields = [f.arms, f.height, f.reach, f.drop, f.bend, !!f.basal, !!f.fill]
    return '    {' + quote(name) + ', ' + fields.join(', ') + '},'
  })
  const formsPath = join(repo, 'RayTrophiStudio/source/src/Vegetation/PttAustralianForms.inl')
  const formData = [...header, ...forms, ''].join('\n')
  if (checkOnly && readFileSync(formsPath, 'utf8').replaceAll('\r\n', '\n') !== formData)
    throw Error('Generated Australian forms differ')
  if (!checkOnly) writeFileSync(formsPath, formData)
  for (const [file, names] of [['PttBark30.inl', bark30], ['PttTrees44.inl', trees44],
    ['PttTrees48.inl', trees48]]) {
    const registryPath = join(repo, 'RayTrophiStudio/source/src/Vegetation', file)
    const registry = [...header, ...names.map(n => '    ' + n.toLowerCase().replace(/[ -]/g, '_') + ','), ''].join('\n')
    if (checkOnly && readFileSync(registryPath, 'utf8').replaceAll('\r\n', '\n') !== registry)
      throw Error('Generated registry differs from ' + file)
    if (!checkOnly) writeFileSync(registryPath, registry)
  }
}
if (!checkOnly) {
  if (readFileSync(fieldsPath, 'utf8').replaceAll('\r\n', '\n') !== fields)
    writeFileSync(fieldsPath, fields)
  writeFileSync(presetsPath, presets)
}
console.log(`${keys.length} fields, ${recipes.length} species`)
