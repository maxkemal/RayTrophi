# Yaprak Geometrisi Denetimi — Parti 61 (`VEG_LEAF_GEOMETRY`)

> **Durum:** Tamamlandı — `EXIT=0`, determinizm `PASS` (2026-12-22).
> **Sabit Upstream:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (`v2.20.0`, `three 0.187.0`).
> **Not (`92e229d`):** `92e229d` yerel sabit checkout'ta yok (`fatal: Not a valid object name 92e229d`); kural gereği `fetch` yapılmadı.
> **Betik:** [part61_leaf_geometry.mjs](../../scripts/vegetation/leaf_quality/part61_leaf_geometry.mjs)

## Sonuç Tablosu (`seed 1 / 7 / 42`, Game `512` ↔ Sinematik `1024`)

| Tür | Tohum | Yaprak | Köşe | Üçgen | `zeroArea` | `inverted*` | `nonUnitNormals` | UV Sınırları |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `English Oak` | 1 | 38131 | 228786 | 152524 | 0 | 22402 | 0 | `[0.0025..0.9975]` |
| `English Oak` | 7 | 38065 | 228390 | 152260 | 0 | 22928 | 0 | `[0.0025..0.9975]` |
| `English Oak` | 42 | 38299 | 229794 | 153196 | 0 | 22117 | 0 | `[0.0025..0.9975]` |
| `Silver Birch` | 1 | 15175 | 91050 | 60700 | 0 | 15949 | 0 | `[0.0025..0.9975]` |
| `Silver Birch` | 7 | 15261 | 91566 | 61044 | 0 | 15818 | 0 | `[0.0025..0.9975]` |
| `Silver Birch` | 42 | 15213 | 91278 | 60852 | 0 | 15795 | 0 | `[0.0025..0.9975]` |

## Önemli Bulgular
1. **Çözünürlük bağımsızlığı:** `resolution=512` (Game) ve `resolution=1024` (Sinematik) yaprak mesh topolojisini değiştirmez (`posSha16` birebir aynı); `resolution` yalnız doku atlas boyutunu belirler.
2. **Temiz geometri:** Tüm 12 koşuda `zeroAreaTris = 0`, `nonUnitNormals = 0` (`normalLenRange = [1, 1]`), çift koşu SHA-16 eşleşmesi `true`.
3. **Neden `invertedTris > 0`?** Upstream yaprak kartları kıvrımlı çift-taraflı yüzeylerdir ve taç gölgelemesi için normaller yukarı doğru eğilir — bu durum **Parti 63 / Q1 iki yüzlü yaprak ışığı** gereksinimini doğrudan doğrular.
