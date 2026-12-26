# Animal Species Parameter Sources (H3)

All values are starting approximations for game/simulation authoring:

- **`hare.json` (European Hare / *Lepus europaeus*):**
  - Body mass ~3.5–5.0 kg, length ~55–68 cm, shoulder ~30 cm.
  - Sprint/escape speed up to ~12–15 m/s in short bursts; crepuscular/nocturnal (`diurnal: false`).
  - Daily dry/fresh forage intake ~0.25–0.45 kg.
- **`red_deer.json` (Red Deer / *Cervus elaphus*):**
  - Body mass ~100–190 kg (mixed herd average ~140 kg), shoulder ~1.05–1.25 m, length ~1.7–2.2 m.
  - Typical herd size 4–12; walk ~1.2–1.5 m/s, trot ~4 m/s, flee ~11–13 m/s.
  - Daily browse/forage intake ~3.5–5.5 kg.

## Model: `../models/red_deer.glb`

- Mesh, skeleton and base textures: "Realistic Deer 3D Model 2.0 (Demo Free Download)" by WildMesh 3D, CC-BY-4.0,
  https://sketchfab.com/3d-models/realistic-deer-3d-model-20-demo-free-download-30bd8d8458c54b0cb2d66cc12471f1d0
  Changed: recoloured to red deer, normal map derived from the colour, skeleton rebuilt, animations replaced. **Credit is required wherever it ships.**
- Motions (walk, gallop, eating, idle): retargeted from the user's archive `animals/Stag.fbx`. See "Origin of the archive FBX files" below. The lying pose is our own.

## Models: `../models/wolf.glb`, `../models/fox.glb`

- Body, skeleton and motions start from the user's archive `animals/Wolf.fbx` and `animals/Fox.fbx`. See the next section.
- Our own: smoothed body, withers, eyes, coat and normal textures (generated), fur lengths, lying pose.

## Origin of the archive FBX files (Stag, Wolf, Fox)

- The archive folder holds exactly the 12 animals of the Quaternius "Ultimate Animated Animals" pack (Alpaca, Bull, Cow, Deer, Donkey, Fox, Horse,
  Horse_White, Husky, ShibaInu, Stag, Wolf). Mirrors list it as CC0: https://poly.pizza/bundle/Animated-Animal-Pack-ILAPXeUYiS
- Checked 2026-12-23 by file names and clip names only, not against the maker's page (quaternius.com/packs/ultimateanimatedanimals.html).
  The user remembers downloading free models mostly from CGTrader, so the download page of these files is not known.
