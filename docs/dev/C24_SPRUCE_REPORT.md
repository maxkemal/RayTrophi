# C24 — Ladin Tepesi, Blue Spruce Rengi ve Uzak Kart Parlaklık Raporu

**Yama:** [`docs/dev/SPRUCE_CROWN.patch`](SPRUCE_CROWN.patch)  
**Doğrulama:** `git apply --check` PASS · Kaynak ağacı ve `x64/Release` değiştirilmedi · Shader/ABI/push-constant değişmedi.

## 1. Ladin Tepe Profili (Sivri Tek Sürgün)

`RayTrophiStudio/source/src/Vegetation/PttPineCandidates.inl` içindeki `CrownForm::widths[5]` dizisi (`u = 0.0, 0.25, 0.50, 0.75, 1.00`) üst yarıda fazla geniş kalıyordu (`0.40–0.42 @ u=0.75`, `0.05–0.06 @ u=1.00`), bu da tepeyi küt/silindirik gösteriyordu:

| Tür | Önce (`widths`) | Sonra (`widths`) | Tepe oranı (`u=1.0`) |
|---|---|---|---|
| **Blue Spruce** | `{0.95, 1.00, 0.78, 0.42, 0.060}` | `{0.95, 0.96, 0.62, 0.26, 0.020}` | `%6.0 → %2.0` (sivri) |
| **Norway Spruce** | `{0.96, 1.00, 0.76, 0.40, 0.050}` | `{0.96, 0.96, 0.62, 0.26, 0.020}` | `%5.0 → %2.0` (sivri) |
| **White Spruce** | `{0.965, 1.036, 0.71, 0.395, 0.056}` | `{0.965, 1.00, 0.64, 0.28, 0.024}` | `%5.6 → %2.4` (sivri) |
| **Sitka Spruce** | `{0.89, 0.96, 0.66, 0.35, 0.052}` | `{0.89, 0.94, 0.60, 0.27, 0.022}` | `%5.2 → %2.2` (sivri) |

## 2. Blue Spruce İğne Rengi

`RayTrophiStudio/source/src/Vegetation/PttRecipePresets.inl`:
- Önce: `leaf = "#508678"`, `tips = "#b2d1bc"` (fazla turkuaz/doygun yeşil-camgöbeği).
- Sonra: `leaf = "#4d6d6e"`, `tips = "#8ea7a4"` (gerçek *Picea pungens* gümüşi mavi-yeşil tonu).

## 3. Uzak Kart / Yakın Ağaç Renk Farkının Kök Nedeni (Koddan)

1. **Albedoda malzeme çarpanının atlanması (`TreeCardBake.h::appendMaterial`):** `auto value = color ? sample(color) : solid;` — doku varsa `m->albedoProperty.color` çarpanı hiç uygulanmıyordu; ham parlak doku fırınlanıyordu.
2. **Dış kabuk (tip) yanlılığı (`tree_card_bake.comp:53`):** `atomicMax(hits[pixel], key)` yalnız en dıştaki yüzey pikselini tutuyor. `Norway Spruce` tarifinde (`PttRecipePresets.inl:23102`) iç iğneler koyu yeşil `#163e26`, uç sürgünler ise parlak sarı-yeşil `#6a9636` olduğu için kart, koyu iç hacmi atıp sarı-yeşil uçları temsil ediyor.
3. **İç gölgelemenin kalkması (`plant_card_lighting.glsl:40-47`):** `plantShadowPoint` alıcı noktayı ışığa dönük düzleme iterek kendi tacının gölgesini atlıyor; `plantDiffuse(cosine) = max(cosine, 0.0) - 0.25 * cosine` ise gölge tarafında bile `0.25` doğrudan güneş bırakıyor.

### Uygulanan Yama Çözümü (`TreeCardBake.h`)
- `appendMaterial`: doku varsa `m->albedoProperty.color` RGB çarpanı lineer-benzeri biçimde uygulanır.
- `resolve`: lineer ortalamaya radyal/dikey yumuşak iç taç AO'su (`0.72 → 1.0`) uygulanır. **Shader derlemesi gerekmez.**
