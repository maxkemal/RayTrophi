# Ada Dere ve Patika Çevresi Varlık Seti (A4)

> **Durum:** AKTİF — 2026-12-23 · Veri dosyası: [`scripts/island/dressing.json`](../../scripts/island/dressing.json).
> Dağıtım maskeleri: dere `mask.gravel`, patika `mask.worn`. Tüm yollar doğrulandı; yerel Bridge / Fab dosyalarında lisans alanı yok (`MISSING`).

## Kategori Özeti

| Kategori | Maske | Çeşit | Öne Çıkan Kaynaklar |
|---|---|---:|---|
| Dere içi taş (0,1–0,5 m) | `mask.gravel` | 4 | `rock_granite_phyhg`, `rock_sandstone_rkhtq`, `nature_rock_vimrfjsaw`, `tree_log_tjrtcibda` |
| Kıyı kayası (0,5–2 m) | `mask.gravel` | 4 | `nature_rock_vimrfjsaw`, `nature_rock_vivrbfeaw`, `nature_rock_vimnba1aw`, `mossy_beach_boulder_photoscan.glb` |
| Şelale dibi büyük kaya | `mask.gravel` | 4 | `nature_rock_vktudjsaw`, `nature_embankment_vi5nachmw`, `beach_rock_formation_wfkiddlva_mid.glb`, `moss_covered_rock_pile.glb` |
| Su kıyısı bitkisi | `mask.gravel` | 5 | `Softstem Bulrush`, `Swamp Grass`, `Ribbon Grass`, `Dense Flat-Sedge`, `Lady Fern` |
| Patika kenarı ot ve çakıl | `mask.worn` | 6 | `Rocky Forest Path`, `Tundra Rocky Ground`, `Cocksfoot Grass`, `Tufted Grass`, `Clovers`, `Oak Branch` |

*Not:* `mossy_beach_boulder_photoscan.glb` (72.600 üçgen) ve `moss_covered_rock_pile.glb` (187.134 üçgen) LOD'suz oldukları için **A5 (`make_lods.py`)** kapsamında 3 kademeli LOD üretimine dahil edilmiştir.

## İndirilecekler (Quixel Bridge)

| Ad | Bridge Arama Adı | Çözünürlük | Gerekçe |
|---|---|---|---|
| Wet River Pebbles Cluster | `river pebbles` / `stream stones` | 2K + LOD | Dere içi yuvarlak çakıl kümesi (şu anki taşların çoğu köşeli orman/tundra taşı) |
| Trail Edge Gravel Scatter | `scattered gravel` / `small rocks pack` | 2K + LOD | Patika kenarında ince kırık çakıl geçişi |
| Wet Mossy Stream Boulder | `wet river boulder` | 2K + LOD | Şelale spreyi altındaki ıslak, yosunlu pürüzsüz kaya çeşidi |

## A8 · Yol Kenarı Bitki Seti (`bake_cover.py` — 19 tür, 65 GLB, hepsi ≤ 1.500 üçgen)

`scripts/island/island.json` içindeki `cover_assets` genişletildi ve `bake_cover.py` ile `x64/Release/assets/vegetation/island/` altına üretildi (`Cap1500` DECIMATE ile tüm modeller `≤ 1.480` üçgen, 1K RGBA atlas, repoya girmez).

| Grup | Tür (`cover_assets`) | Asset | LOD | Varyant | Üçgen Aralığı | Gerçek Boy (m) | Önerilen Yoğunluk (adet/m²) | Öbek Aralığı (m) |
|---|---|---|---|---:|---:|---:|---:|---:|
| Çim (6) | `wildgrass` | `vlkhcbxia` | 2 | 4 | 176–1.234 | 0,12–0,39 | 2,5 | 1,8 |
| Çim | `tundra` | `wk2oaeyqx` | 4 | 4 | 582–1.037 | 0,19–0,32 | 2,2 | 2,4 |
| Çim | `cocksfoot` | `tcfoejcr` | 2 | 4 | 56–1.290 | 0,02–1,16 | 1,6 | 2,2 |
| Çim | `swampgrass` | `tefocd1r` | 3 | 4 | 44–870 | 0,34–1,01 | 1,8 | 2,5 |
| Çim | `ribbongrass` | `tbdpec3r` | 2 | 3 | 928–1.380 | 0,29–0,54 | 1,2 | 3,0 |
| Çim | `wheatgrass` | `tdcrdbur` | 2 | 3 | 88–1.126 | 0,67–1,32 | 1,4 | 2,8 |
| Çiçek (8) | `herbrobert` | `wcwmbjqia` | 2 | 4 | 256–928 | 0,08–0,18 | 1,1 | 3,2 |
| Çiçek | `goldenrod` | `xg1lbfxia` | 4 | 4 | 1.047–1.480 | 0,88–1,74 | 0,4 | 6,0 |
| Çiçek | `seathrift` | `vkbgaihha` | 0 | 3 | 1.479–1.480 | 0,18–0,22 | 0,9 | 4,0 |
| Çiçek | `poppy` | `vmcobd0ja` | 0 | 3 | 1.479 | 0,66–0,75 | 0,5 | 5,5 |
| Çiçek | `woodsorrel` | `wcwmchzja` | 3 | 4 | 24–33 | 0,00–0,01 | 2,0 | 2,5 |
| Çiçek | `violet_sorrel` | `uchkajuia` | 0 | 3 | 295–875 | 0,06–0,15 | 0,8 | 4,0 |
| Çiçek | `sowthistle` | `tgdqciyr` | 0 | 3 | 1.352–1.479 | 0,65–1,46 | 0,4 | 5,0 |
| Çiçek | `periwinkle` | `tfclbger` | 0 | 3 | 772–1.480 | 0,65–1,44 | 0,5 | 4,8 |
| Eğrelti (3) | `fern` | `vmkpdbeia` | 2 | 4 | 4–808 | 0,04–0,24 | 1,0 | 3,5 |
| Eğrelti | `ladyfern` | `wdvlditia` | 0 | 3 | 1.479–1.480 | 0,24–0,50 | 0,6 | 4,5 |
| Eğrelti | `sedge` | `tgcnee1r` | 2 | 3 | 98–236 | 0,19–0,60 | 1,5 | 2,6 |
| Yonca (2) | `clover` | `rbDjZ` | 0 | 3 | 576–944 | 0,14–0,16 | 1,8 | 2,4 |
| Yonca | `clover_var` | `rbpof` | 0 | 3 | 662–1.480 | 0,12–0,15 | 1,4 | 2,8 |

## A9 · Yaşayan Ada İçin Katı Cisim Seti (`scripts/island/models/` + Studio Kütüphanesi)

Kaynak sırası: **(1)** Studio `model.*` kütüphanesi (86 model), **(2)** yeni `.model` tarifi (`scripts/island/models/`), **(3)** eksikler (bu sette Megascans/Fab indirmesi gerekmedi). Tüm yeni tariflerde 3 yıpranma düzeyi (`yeni`, `kullanilmis`, `terk_edilmis`) ve deniz tarafı tuz/pas notu (`coastal_salt_rust`) tanımlıdır. Yan yana tekrar etkisini kırmak için `wear.seed` döndürülür, 90°/180° dönüş ve küçük ölçek farkı kullanılır. *(Üçgen sayıları çevrimdışı tahminlerdir; canlı `model.build` sonrası güncellenecek.)*

| Parça | Kaynak | Ölçü (m) | Tahmini Üçgen | Yıpranma (`wear`) | Deniz Tuz/Pas Notu |
|---|---|---|---:|---|---|
| İskele (`island_jetty_pier`) | `models/jetty_pier.json` | 10,0 × 2,4 × 1,45 | ~680 | `wood` (0,20 / 0,65 / 0,92) | Kazıklarda yosun, tahtalarda tuz beyazı, cıvata pası |
| Bağlama babası (`island_mooring_bollard`) | `models/mooring_bollard.json` (+ `exterior/bollard`) | 0,46 × 0,46 × 0,82 | ~320 | `painted_metal` (0,18 / 0,68 / 0,95) | Döküm gövdede yoğun pas (`rust +0.45`), halat bandında aşınma |
| Sandal (`island_rowboat`) | `models/rowboat.json` | 4,2 × 1,5 × 0,64 | ~260 | `wood` (0,20 / 0,62 / 0,90) | Alt bordada boya soyulması ve tuz tortusu |
| Balık ağı ve şamandıra (`island_fishing_net_buoy`) | `models/fishing_net_buoy.json` | 2,1 × 0,9 × 1,45 | ~420 | `wood` (0,18 / 0,65 / 0,90) | Ağda kurumuş tuz, şamandıralarda UV solması |
| Sandık (`crate`) | Studio: `equipment/crate.model` | 0,8 × 0,8 × 0,8 | ~240 | `wood` (0,20 / 0,65 / 0,90) | Kenar yongaları, tuz lekesi, farklı `seed` ve yön |
| Fıçı (`barrel`) | Studio: `equipment/barrel.model` | Ø0,65 × 0,90 | ~640 | `wood` (0,20 / 0,65 / 0,92) | Demir çemberlerde pas akıntısı |
| Çit ve kapı (`island_fence_gate`) | `models/fence_gate.json` (+ `exterior/picket_fence`) | 3,2 × 0,13 × 1,15 | ~190 | `wood` (0,18 / 0,65 / 0,92) | Menteşelerde pas akıntısı, dip nem/yosun |
| Yol tabelası (`island_trail_signpost`) | A6: `models/trail_signpost.json` | 0,85 × 0,16 × 1,95 | ~110 | `wood` (0,20 / 0,68 / 0,90) | Rüzgâr yönünde yıpranma ve solma |
| Basamak ve korkuluk | Studio: `architecture/{stairs,open_stairs,railing}.model` + A6 `catwalk_railing.json` | Modüler (2,4 m) | ~260–480 | `wood` / `painted_metal` | Çelik ayaklarda pas, ahşap üstte tuz beyazı |
| Dinlenme bankı (`park_bench`) | Studio: `exterior/park_bench.model` | 1,7 × 0,42 × 0,86 | ~310 | `wood` (0,18 / 0,62 / 0,90) | Döküm ayaklarda pas, tahtada aşınma |
| Kamp ocağı (`island_campfire_ring`) | `models/campfire_ring.json` | Ø1,4 × 1,35 (üçayak) | ~460 | `stone` (0,22 / 0,72 / 0,94) | Taşlarda is/nem, tencerede pas |
| Kamp kütüğü (`island_camp_log_seat`) | `models/camp_log_seat.json` | 1,65 × 0,38 × 0,44 | ~160 | `wood` (0,18 / 0,65 / 0,92) | Kabuk dibinde yosun, kesikte yağmur çatlağı |
| Kamp feneri (`island_camp_lantern`) | `models/camp_lantern.json` | Ø0,19 × 0,36 | ~290 | `painted_metal` (0,15 / 0,55 / 0,88) | Tel kafeste tuz korozyonu, üstte is |
| Taş duvar parçası (`island_stone_wall_segment`) | `models/stone_wall_segment.json` | 3,0 × 0,55 × 1,05 | ~180 | `stone` (0,22 / 0,72 / 0,94) | Deniz yüzünde tuz beyazı ve liken |
| Küçük depo kulübesi (`island_storage_shed`) | `models/storage_shed.json` | 3,2 × 2,6 × 2,85 | ~210 | `wood` (0,20 / 0,68 / 0,94) | Sac çatıda pas akıntısı, batıda tuz |
| Telsiz dolabı (`island_radio_cabinet`) | `models/radio_cabinet.json` | 1,1 × 0,65 × 1,75 | ~160 | `painted_metal` (0,16 / 0,64 / 0,93) | Alt etek ve panjurda pas/boya kabarması |
| Kablo makarası (`island_cable_reel`) | `models/cable_reel.json` | Ø1,2 × 0,72 | ~220 | `wood` (0,18 / 0,66 / 0,92) | Göbek plakasında pas, flanşta çentik |
