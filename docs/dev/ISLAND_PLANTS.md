# Ada Bitki Kuşakları (A1)

> **Durum:** AKTİF — 2026-12-23 · Veri dosyası: [`scripts/island/plants.json`](../../scripts/island/plants.json).
> **İklim:** Ilıman-kuzey (tropik tür yok). Yükseklikler deniz üstü (`island.json`: `sea_level_m = 40`).

## Seçim İlkeleri

- Önce Studio'nun kendi ön ayarları (`assets/vegetation/presets/`, MIT ProcThreeTree) ve 100 bin üçgen altındaki ağaç GLB'leri seçildi.
- Studio'da bulunmayan yer örtüsü, çayır otu, kıyı otu, eğrelti otu ve sazlıklar için `E:/bridgeKlasoru/Downloaded/3dplant/` varlıkları eklendi (her birinin gerekçesi `plants.json` içinde).
- **Elenenler (> 100 bin üçgen veya tropik/iç mekân):**
  - `PTT_English_Oak.glb` (215.772), `PTT_Weeping_Willow.glb` (178.860), `PTT_Scots_Pine.glb` (144.976) → doğrudan GLB yerine prosedürel preset'ten ≤ 100k üçgen / LOD'lu pişirilecek.
  - `pine_jeffreyi.glb` (170.356), `Taxodium_distichum.glb` (347.006), `Quercus_Rubra.glb` (302.619), `silver-birch-6132.glb` (274.956), `Boxwood` (216.936).
  - Tropik/saksı: `Bauhinia_blakeana.glb` (119.813), `Spineless Yucca`, `Dragon Tree`, `Amaryllis`, `Taro`, `Lemongrass`, `Bigleaf Hydrangea`.
- **Lisans işaretleri:** `E:/bridgeKlasoru/Downloaded/3dplant/*/json` dosyalarının hiçbirinde lisans alanı yok (`MISSING`). `White_Fir.glb` ve `Pinus ponderosa.glb` sidecar dosyalarında `license: unknown` (`UNKNOWN`). Yalnız Studio ProcThreeTree preset'leri `MIT` olarak kayıtlı.

## Kuşak Bazında Toplam Örnek ve Üçgen Tahmini (LOD0 tabanlı üst sınır)

> Not: Gerçek kare maliyeti LOD1/LOD2/kart ve frustum/Hi-Z elemesiyle bu toplamın çok altında olur. Preset ağaçlarda (Scots Pine, Oak, Willow) 45.000 üçgen/örnek bütçe varsayılmıştır.

| Kuşak (`island.json`) | Tahmini Alan (ha) | Tür Sayısı | Tahmini Örnek | Tahmini Üçgen (LOD0, milyon) |
|---|---:|---:|---:|---:|
| Kumsal kenarı (`sand`, 0,5–6 m) | 14 | 5 | 15.960 | 22,2 M |
| Dere boyu (`grass`, 0–175 m) | 8 | 6 | 10.360 | 23,3 M |
| Orman (`grass`, 4–190 m) | 140 | 6 | 87.220 | 1.174,8 M *(ağaçlar 1.132 M)* |
| Çayır (`grass`, ~90 m, 45–130 m) | 32 | 6 | 61.120 | 78,2 M |
| Yamaç (`heath`, 195–320 m) | 38 | 6 | 47.576 | 93,1 M |
| **Toplam** | **232** | **29** *(26 benzersiz)* | **222.236** | **~1.391,6 M (LOD0 ham)** |

## İndirilecekler (Quixel Bridge)

Eldeki kütüphane beş kuşağı temel olarak karşılıyor; ancak Kuzey Denizi yamaç/çayır görünümünü gerçekçi kılmak için 2K + LOD'lu şu eksikler önerilir (hedef: `E:/bridgeKlasoru/Downloaded`, satın alma/hesap ayarı yok):

| Ad | Asset Kimliği / Arama | Çözünürlük | Gerekçe |
|---|---|---|---|
| Heather / Calluna (Funda) | Bridge arama: `heather` / `calluna` (Nordic/Heath) | 2K + LOD | 195 m+ `heath` kuşağında gerçek mor-kahve funda örtüsü yok |
| Dwarf Juniper / Coastal Shrub | Bridge arama: `juniper` / `dwarf shrub` | 2K + LOD | Ağaç sınırı üstünde bodur çalı eksik |
| Marram Grass (Kumul Otu) | Bridge arama: `marram grass` / `beach grass` | 2K + LOD | Kumsal kenarı rüzgârda eğilen gerçek kumul otu |
| Dead Wood / Mossy Log | Bridge arama: `mossy log` / `branch` | 2K + LOD | Dere boyu ve orman içi doğal zemin detayı |
