# Çekirdek 3 Tür: 8 Yön Alfa Kapsamı ve Fiziksel Kadraj Referansı (Parti 9)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, `three@0.187.0`).
> **Kapsam:** **English Oak**, **Scots Pine**, **Weeping Willow** × seed `1/7/42` × **8 azimut yön** (`0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°`, `pitch=0°`). Çekirdek, UI, katalog ve runtime dosyalarına dokunulmadı.
> **Üretim betiği:** [export_impostor_framing_ref.mjs](../../scripts/vegetation/export_impostor_framing_ref.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/impostor_framing_ref/manifest.json)

---

## 1. Upstream `bakeImpostor()` Neden Doğrudan Çalıştırılamadı?

- Upstream [impostor.js](../../tests/vegetation_fixtures/local/upstream/ptt/src/impostor.js) içindeki `bakeImpostor()` / `beginBake()` canlı bir **WebGL2 `WebGLRenderer`** (`WebGLRenderTarget` MRT `count: 2` + `GLSL3` `ShaderMaterial`) gerektirir; headless Node ortamında WebGL2 bağlamı yoktur.
- `tests/vegetation_fixtures/` altında önceden pişirilmiş 8 yönlü impostor atlas görseli de bulunmamaktadır (yalnız ham kabuk/yaprak `.bin` haritaları vardır).
- **Çözüm:** `impostor.js:111-130` içindeki **birebir fiziksel kadraj formülü** (`tile=192`, `padding=2`, `pivot='bounds'` ve `pivot='trunk'`) ve **gerçek `generateMaps(recipe, 'leaf').albedo` alfa kanalını** örnekleyen saf-CPU ortografik yazılım rasterizer ile 8 yönde deterministik referans ölçümleri üretildi.

## 2. Seed 1 Özet Tablosu (`tile=192`, `padding=2`)

| Tür | Yükseklik (m) | `paddedOrthoRadius` (m) | `planeSize` (m) | 8-Yön Ort. Kapsam (`0.43` / `0.50`) | Ham Yaprak Atlası (`0.43` / `0.50`) | Maks. Kadraj Doluluğu (`X × Y`) |
|---|---:|---:|---:|---:|---:|---|
| **English Oak** | 9.9177 | 8.3234 | 16.6468 | 0.189066 / 0.189066 | 0.547550 / 0.547550 | `0.9271 × 0.5938` |
| **Scots Pine** | 16.0844 | 9.2365 | 18.4729 | 0.194695 / 0.194695 | 0.254482 / 0.254482 | `0.6979 × 0.8646` |
| **Weeping Willow** | 11.9664 | 7.5417 | 15.0833 | 0.224555 / 0.224555 | 0.518959 / 0.518959 | `0.7760 × 0.7917` |

## 3. Öne Çıkan Bulgular

1. **Taban mip'te `0.43` ↔ `0.50` farkı `0.0`:** Üç çekirdek türde hem ham yaprak atlasında hem de 8 yönlü ortografik projeksiyonda `cutoffDiffFraction = 0.0` çıktı. Yani taban seviye alfa maskesi keskin (`0/255`); `0.43` vs `0.50` ayrışması yalnızca mip zinciri/lineer filtrelemede ortaya çıkıyor.
2. **Geniş taç vs dikey gövde doluluğu:** `English Oak` küresel kadrajda yatayda `%92.71`, dikeyde `%59.38` kaplarken `Scots Pine` yatayda `%69.79`, dikeyde `%86.46` kaplıyor (`Weeping Willow` dengeli: `%77.60 × %79.17`).
3. **Eksiksiz seed kayıtları:** Her `<slug>_seed{1,7,42}.framing.json` dosyasında `framingBounds`, `framingTrunk`, `leafAtlasAlpha`, `summary` ve 8 yönün her biri için `barkCoverage`, `leafCoverage043`, `leafCoverage050`, `combinedAlphaCoverage043`, `combinedAlphaCoverage050`, `occupiedBoundsPx`, `fillRatioX/Y` yer alır.
