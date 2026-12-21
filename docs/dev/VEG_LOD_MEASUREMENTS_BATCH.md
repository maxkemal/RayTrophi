# Upstream `createMeshLOD` / `planTreeLODs` Ölçüm Paketi (Parti 8)

> **Durum:** Çevrimdışı referans ölçüm paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, `three@0.187.0`).
> **Kapsam:** 3 çekirdek tür (**English Oak**, **Scots Pine**, **Weeping Willow**) + 9 temsilci pilot = **12 tür × 3 seed (`1/7/42`) × 3 profil (`full`, `game`, `mobile`)**. Ortak katalog, UI, runtime ve çekirdek dosyalara dokunulmadı.
> **Üretim betiği:** [export_lod_measurements.mjs](../../scripts/vegetation/export_lod_measurements.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/lod_measurements/manifest.json)

---

## 1. Kaydedilen Girdiler (`<slug>_seed{1,7,42}.lod.json`)

Her tür ve seed için:
- **`physicalScale`:** `min`, `max`, `size`, `height`, `width`, `depth`, `crownRadiusXZ`, `aspectRatio` (metre, birleşik kabuk + yaprak AABB).
- **`lod0`:** `barkVertices`, `barkTriangles`, `leafVertices`, `leafTriangles`, `totalTriangles`, `leaves`, `bounds`.
- **`profiles.{full,game,mobile}`:** `planTreeLODs(tree, { profile, count: 3, system: 'depth' })` çıktısı (`thresholdsPercent`, `hysteresis`, `levels[]`).
  - Her mesh seviyesi için: `factor`, `barkTriangles`, `leafTriangles`, `totalTriangles`, `leaves`, `triangleRatio`, `leafRatio`, `heightRatio`, `widthRatio`, `depthRatio`, `bounds`.
  - **Deterministik 2B siluet IoU:** `32×32` `XY` (ön) ve `ZY` (yan) doluluk ızgarası üzerinden LOD0'a karşı `iou`, `refCoverage`, `lodCoverage`.

## 2. Seed 1 Özet Tablosu

| Tür | Grup | Yükseklik (m) | LOD0 Üçgen | `full` L1 (`factor` / üçgen / XY IoU) | `full` L2 (`factor` / üçgen / XY IoU) | `game` L0 (`0.12` / üçgen / XY IoU) | `mobile` L0 (`0.028` / üçgen / XY IoU) |
|---|---|---:|---:|---|---|---|---|
| **English Oak** | core | 9.9177 | 215772 | `0.2095` / 52578 / 0.9801 | `0.0439` / 24570 / 0.9447 | 38934 / 0.9719 | 11456 / 0.9273 |
| **Scots Pine** | core | 16.0844 | 144976 | `0.2189` / 35944 / 0.9468 | `0.0479` / 17550 / 0.8966 | 26260 / 0.9257 | 7264 / 0.8816 |
| **Weeping Willow** | core | 11.9664 | 178860 | `0.2139` / 51364 / 0.9674 | `0.0458` / 20996 / 0.9286 | 36040 / 0.9499 | 8540 / 0.8854 |
| **Aleppo Pine** | pilot | 17.0526 | 158056 | `0.2168` / 38570 / 0.9392 | `0.0470` / 16300 / 0.8275 | 27026 / 0.9020 | 9006 / 0.8394 |
| **Gray Pine** | pilot | 16.1298 | 76476 | `0.2349` / 19598 / 0.9368 | `0.0552` / 9350 / 0.8992 | 13536 / 0.9205 | 3718 / 0.8560 |
| **Carob** | pilot | 7.6007 | 117384 | `0.2240` / 29418 / 0.9535 | `0.0502` / 13566 / 0.9267 | 20702 / 0.9472 | 6104 / 0.8859 |
| **Chinese Pistache** | pilot | 11.1282 | 108752 | `0.2259` / 27382 / 0.9497 | `0.0510` / 12828 / 0.9056 | 19288 / 0.9361 | 5554 / 0.8852 |
| **American Basswood** | pilot | 22.9989 | 123568 | `0.2228` / 31016 / 0.9648 | `0.0496` / 14638 / 0.9251 | 22060 / 0.9476 | 6298 / 0.9072 |
| **Japanese Beech** | pilot | 20.7739 | 137624 | `0.2202` / 34374 / 0.9564 | `0.0485` / 16064 / 0.9195 | 24544 / 0.9433 | 7144 / 0.9064 |
| **Chestnut Oak** | pilot | 22.7980 | 115780 | `0.2244` / 29040 / 0.9611 | `0.0504` / 13430 / 0.9236 | 20438 / 0.9451 | 6000 / 0.9094 |
| **Southern Live Oak** | pilot | 13.9329 | 126628 | `0.2222` / 31684 / 0.9738 | `0.0494` / 14712 / 0.9497 | 22446 / 0.9610 | 6558 / 0.9143 |
| **Queen Palm** | pilot | 11.4907 | 27900 | `0.2624` / 10628 / 1.0000 | `0.0689` / 6564 / 0.9395 | 8176 / 0.9742 | 4408 / 0.8763 |

## 3. Dikkat Çeken Gözlemler

- **`full` L1** (~`0.21–0.26` faktör) üçgen sayısını **~%75–76** düşürürken ön siluet `XY IoU` değerini **`0.9368–1.0000`** aralığında koruyor.
- **Aleppo Pine** `full` L2'de en düşük `XY IoU` (`0.8275`) ve `mobile` L0'da (`0.8394`) değerini verdi — seyrek çam tacı için LOD eşiği/siluet kontrolünde öncelikli test adayı.
- **Queen Palm** (`frond/ringed`) `full` L1'de `1.0000` `XY IoU` ile silueti birebir korudu; `mobile` L0'da `4408` üçgene indi.
- Tüm 36 JSON dosyasında (`seed 1/7/42`) `heightRatio`, `widthRatio`, `depthRatio`, `ZY IoU`, `thresholdsPercent` ve `impostor` geçiş seviyeleri eksiksiz kayıtlı.
