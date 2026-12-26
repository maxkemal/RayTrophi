# Fauna model authoring (Blender 5, headless)

Run from one empty work folder that holds copies of these scripts:

1. `python deer_textures.py` : extracts the deer's textures, writes `deer_color.png`, `deer_normal.png`.
2. `blender -b --factory-startup -P deer_retarget.py -- deer.blend` : clean skeleton, clips of the low poly stag moved onto it.
3. `blender -b --factory-startup deer.blend -P deer_export.py -- red_deer.glb`

`fur_preview.py` draws the shell fur (needs `shot.py`). Source paths are at the top of the scripts.
In the GLB the second UV set holds the fur length in metres (u), 0 = no fur.

## Wolf and fox

1. `blender -b --factory-startup -P canid.py -- wolf out_dir` (or `fox`): smooths the low poly body, paints the coat, writes the clips and `out_dir/wolf.blend`. The colours, shoulder height and fur lengths are in `SPEC`.
2. `blender -b --factory-startup out_dir/wolf.blend -P canid_export.py -- wolf.glb`

## Butterfly (small tortoiseshell, made from scratch)

1. `python butterfly_textures.py atlas.png` (about 1 minute)
2. `blender -b --factory-startup -P butterfly.py -- atlas.png out_dir` : three details and seven clips
3. `blender -b out_dir/butterfly.blend -P butterfly_shot.py -- out rest:0:80:12:6:0` : preview (clip:time:azimuth:elevation:zoom in cm:detail)

`butterfly_shape.py` holds the outlines, veins and atlas layout. UV set 2 = (hair length in metres, light through the wing).
`fly` is one wing beat; the game sets its speed.

## Bee, ladybug, dragonfly, grasshopper (made from scratch)

1. `python insect_textures.py bee bee.png`
2. `blender -b --factory-startup -P insects.py -- bee bee.png out_dir`
3. `blender -b out_dir/bee.blend -P insect_shot.py -- out idle:0.1:35:28:1.9:0` : preview

`insect_shape.py`: wing outlines, veins, atlas layout. `insect_kit.py`: meshes, leg solver, export. `insects.py`: bodies and clips.
`fbx6_ascii.py` opens old ASCII FBX files that Blender refuses.

## Sparrow (bought body, our wings, tail, texture, skeleton)

1. `fbx6_ascii.py` opens the source FBX; `sparrow_source.py` keeps the body, turns it to face -y and saves `body.blend` (also in the archive).
2. `blender -b body.blend -P sparrow.py -- out_dir` : `sparrow.glb`, `_lod1`, `_lod2` (`--draft` skips the GLB files).

`sparrow_paint.py` paints by position on the body, so there are no seams. The rest pose has closed wings; every flight feather has its own bone.

`fur_shells.py` draws the fur of any of these models in a pose (`CLIPS=walk N=2 ZOOM=2.2 CZ=.4`, needs `shot.py`).
