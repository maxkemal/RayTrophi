# Character Texture Sources

All textures in this directory were generated with Nano Banana (`image-generator`) and formatted to exact target PNG dimensions.

## Generated Assets

| File | Resolution | Format | Status | Prompt Summary |
|---|---|---|---|---|
| `strip_medium.png` | 1024x1024 | RGBA PNG | Approved (cols 1, 3, 4; col 2 excluded in code) | 4 vertical medium-length mammal fur strip variants in 4 equal columns on pure `#000000` background; grayscale/white hair strands, dense root at top, tapered frayed tips at bottom, flat orthographic |
| `strip_long.png` | 1024x1024 | RGBA PNG | Ready for review | 4 vertical long shaggy mammal fur / mane / tail strip variants in 4 equal columns on pure `#000000` background; grayscale/white long hair strands, dense solid root at top, tapered wispy frayed tips at bottom, flat orthographic |
| `fur_tile_short.png` | 512x512 | RGBA PNG | Ready for review | Seamless tileable 1:1 top-down orthographic neutral grayscale texture of short dense mammal coat fur flowing uniformly downward, even lighting, no tint |
| `fur_tile_long.png` | 512x512 | RGBA PNG | Ready for review | Seamless tileable 1:1 top-down orthographic neutral grayscale texture of long layered mammal guard hairs flowing uniformly downward, even lighting, no tint |
| `iris_wolf.png` | 512x512 | RGBA PNG | Approved | Seamless circular wolf iris texture in realistic amber-gold and warm ochre tones with fine radial fibers, dark limbal ring on outer edge, crisp round black pupil in center, flat orthographic without highlights |
| `iris_ungulate.png` | 512x512 | RGBA PNG | Ready for review | Seamless circular ungulate (deer / horse) iris texture in deep warm chestnut-brown with fine radial fibers, subtle dark limbal ring, horizontal rectangular-oval black pupil on `#000000` background |
| `iris_cat.png` | 512x512 | RGBA PNG | Ready for review | Seamless circular feline (cat / lynx) iris texture in luminous amber-green / golden-yellow with fine radial fibers, dark limbal ring, crisp vertical slit black pupil on `#000000` background |
| `paint_horse_head_color.png` | 1400x1398 | RGBA PNG | Generated from `templates/horse_head_side.png` | Bay horse head orthographic side-view diffuse skin/coat texture matching `horse_head_side.png` |
| `paint_horse_head_height.png` | 1400x1398 | RGBA PNG | Generated from `paint_horse_head_color.png` | Grayscale height map (mid-grey `#808080` base, raised veins, sunken nostril/lip/eye wrinkles, fine hair grain) |
| `iris_hawk.png` | 512x512 | RGB PNG | Approved (`iris_hawk_1798397099984.jpg`) | Circular hawk eye iris (0.96 radius, pale silver-grey with warm straw near pupil, dense radial fibres, 42% pupil, pure `#000000` background) |
| `iris_crow.png` | 512x512 | RGB PNG | Generated (`crow_eye_iris_final_1798402199030.jpg`) | Circular crow eye iris (0.96 radius, very dark brown almost black, barely visible radial fibres, ~42-48% round pupil, pure `#000000` background) |
| `feathers_hawk.png` | 2048x2048 | RGB PNG | Generated (`hawk_feathers_painted_1798402229150.jpg`) | 4x4 hawk feather atlas packed from Nano Banana 4x2 sheet (`CELL` order, full-bleed barbs & shafts, flat diffuse lighting) |
| `feathers_crow.png` | 2048x2048 | RGB PNG | Generated (`crow_feathers_painted_1798402255162.jpg`) | 4x4 crow feather atlas packed from Nano Banana 4x2 sheet (`CELL` order, dark charcoal with blue-violet sheen, glossy black shafts) |
| `iris_fox.png` | 512x512 | RGBA PNG | Derived in code from `iris_wolf.png`, NOT a new Nano Banana image | Amber tint, upright slit pupil (.15 x .66 of the iris radius), matched by eye to a red fox photo |
| `paint_{hawk,crow}_head_color.png`, `paint_{hawk,crow}_head_height.png` | 2048x2048 | PNG | Painted in code, NOT Nano Banana | `python scripts/character/paint_bird_head.py HAWK OUT_DIR` (or CROW); frame of `templates/birds.json`; above and below the outline it continues the crown and throat (`Bird.unroll`), so a replacement picture must extend its edge colours there |
| `paint_{owl,duck,gull}_head_color.png`, `paint_{owl,duck,gull}_head_height.png` | 2048x2048 | PNG | Painted in code, NOT Nano Banana | `python scripts/character/paint_bird_head.py {owl,duck,gull} OUT_DIR`; square `head_rect` frames match `bodies/{owl,duck,gull}.json` and `templates/birds.json`; full-bleed feather barbs continue past the outline (`Bird.unroll`) |
| `iris_{owl,duck,gull}.png` | 512x512 | RGB PNG | Generated in code (`paint_bird_iris.py`), NOT Nano Banana | Circular irises (0.96 radius on pure `#000000`): owl warm amber (50% pupil), duck dark chestnut-brown (46% pupil), gull pale lemon-yellow (36% pupil) |

## Boyama resimleri (yandan izdüşüm, UV gerekmez)

Şablon: `templates/horse_head_side.png`, `templates/horse_body_side.png`; ölçüleri `templates/horse.json` (metre, dinlenme pozu). Üretilen resim şablonla aynı çerçevede olmalı.

`paint_horse_head_color.png` (şablon girdi olarak verilir):
> Use the attached grey horse head as the exact template. Keep the outline, size, position, eye, nostril, mouth and ear exactly where they are, same framing. Paint it as a realistic bay horse skin texture: rich reddish-brown short glossy coat with fine hairs following the face, dark grey velvety muzzle with fine wrinkles around the nostril and lips, thin dark skin around the eye, subtle veins on the cheek and below the eye, darker ear edges. No mane, no forelock, no halter. Flat even diffuse lighting, no shadows, no highlights, no shine, plain white background, orthographic side view, sharp, no text.

`paint_horse_head_height.png` (renkli resim girdi olarak verilir):
> Convert the attached horse head into a grayscale height map with exactly the same framing. Mid grey is the skin surface, lighter is raised, darker is sunken. Show only fine relief: veins raised, wrinkles around the nostril, lips and eye sunken, fine short hair grain. Remove all color and coat brightness differences, no lighting, no shadows. Background pure mid grey.

## Kuş resimleri (şahin ve karga)

Şablonlar: `templates/{hawk,crow}_head_side.png` (yandan izdüşüm, sol taraf ön), `templates/{hawk,crow}_feathers.png` (4 x 2 göz, kök üstte, uç altta, ortadaki çizgi tüy sapı). Ölçüler `templates/birds.json`. Üretilen resim şablonla aynı çerçevede ve kare olmalı. Şablondaki ağız çizgisi yalnız yer gösterir: sarı ağız kenarı, gaga dibinin sarısı ve göz kapağı kenarı geometri DEĞİL, bu resimde boyanan deri rengidir.

`iris_hawk.png` (512x512, `iris_wolf.png` ile aynı yarıçap oranı 0,96):
> Seamless circular hawk eye iris, realistic macro photograph, pale silver grey with a faint warm straw tint near the pupil, very fine dense radial fibres, slightly darker mottled ring, thin dark limbal ring at the outer edge, large perfectly round black pupil in the centre taking 42 percent of the diameter, flat orthographic, no highlights, no reflections, no eyelid, pure black background.

`iris_crow.png` (aynı ölçü):
> Seamless circular crow eye iris, realistic macro photograph, very dark brown, almost black, fine radial fibres barely visible, thin black limbal ring, large perfectly round black pupil in the centre taking 48 percent of the diameter, flat orthographic, no highlights, no reflections, no eyelid, pure black background.

`paint_hawk_head_color.png` (`hawk_head_side.png` girdi olarak verilir):
> Use the attached grey hawk head as the exact template. Keep the outline, size, position, beak, eye and mouth line exactly where they are, same framing. Paint it as a realistic ferruginous hawk head. Very fine, soft, hair-like feathers that follow the head from the beak backwards, thin dark shafts, no scales, no large overlapping plates. Crown and nape rufous brown with thin dark streaks, pale stripe above the eye, dark smoky line behind the eye, pale grey bristly feathers between eye and beak, cheek grey brown, chin and throat cream white with fine rust streaks. Bare yellow skin: a waxy yellow cere covering the base of the upper beak with an oval dark nostril, continuing as a thin soft yellow lip along the mouth line to below the eye, fading softly into the feathers, and a very thin dull yellow eyelid edge. Beak slate blue grey at the base turning glossy black at the hooked tip, fine growth lines, lower beak grey with a yellow base. Leave the eyeball plain dark. Flat even diffuse lighting, no shadows, no highlights, plain white background, orthographic side view, sharp, no text.

`paint_crow_head_color.png` (`crow_head_side.png` girdi olarak verilir):
> Use the attached grey crow head as the exact template. Keep the outline, size, position, beak, eye and mouth line exactly where they are, same framing. Paint it as a realistic carrion crow head: very fine, soft, hair-like black feathers with a subtle blue violet sheen following the head backwards, stiff bristles lying over the base of the upper beak and covering the nostril, slightly shaggy throat feathers, thin dark grey eyelid edge, matte black beak with fine growth lines and worn paler edges. Dark charcoal tones, not pure black, so the feather detail stays visible. Leave the eyeball plain dark. Flat even diffuse lighting, no shadows, no highlights, plain white background, orthographic side view, sharp, no text.

`paint_{hawk,crow}_head_height.png` (renkli resim girdi olarak verilir):
> Convert the attached bird head into a grayscale height map with exactly the same framing. Mid grey is the surface, lighter is raised, darker is sunken. Show only fine relief: feather barbs and layered feather edges, wrinkles of the cere and eyelid, the nostril sunken, growth lines of the beak. Remove all color and plumage brightness differences, no lighting, no shadows. Background pure mid grey.

`feathers_hawk.png` (`hawk_feathers.png` girdi olarak verilir, 2048x2048):
> Use the attached sheet of 8 grey feather shapes as the exact template: 4 columns, 2 rows, root at the top, tip at the bottom, dark line is the shaft. Keep every outline, position and size exactly, same framing. Paint each one as a realistic single ferruginous hawk feather with fine parallel barbs angled towards the tip, a few natural small splits at the edge and soft down at the root. Top row: 1 primary seen from above, dark slate grey with faint darker bars and a paler inner web; 2 the same primary seen from below, almost white with a dark tip; 3 secondary, grey brown with narrow dark bars and a pale edge; 4 tail feather, whitish grey washed with pale rust towards the tip. Bottom row: 5 large wing covert, rufous with a dark shaft stripe; 6 small wing covert, bright rufous with a black drop at the tip and a thin pale edge; 7 breast feather, cream white with a narrow rust drop along the shaft and loose soft edges; 8 leg feather, rufous with thin dark cross bars. Flat even diffuse lighting, no shadows, pure white background, no text.

`feathers_crow.png` (`crow_feathers.png` girdi olarak verilir, 2048x2048):
> Use the attached sheet of 8 grey feather shapes as the exact template: 4 columns, 2 rows, root at the top, tip at the bottom, dark line is the shaft. Keep every outline, position and size exactly, same framing. Paint each one as a realistic single carrion crow feather, dark charcoal with a subtle blue violet sheen, glossy black shaft, fine parallel barbs angled towards the tip, a few natural small splits at the edge and soft grey down at the root. Feather 2 is the under side, duller and greyer. Feathers 7 and 8 are looser and softer. Dark grey, not pure black, so the barbs stay visible. Flat even diffuse lighting, no shadows, pure white background, no text.
