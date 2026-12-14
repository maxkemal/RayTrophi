# Işık etki alanı: menzil + hapsetme kutusu + görünür ilgi maskesi

> **Durum:** AKTİF — 2026-12-13 derlendi, Studio'da CANLI PASS (6/6); kümelenmiş maske dahil CANLI PASS; Player 720p GPU 13,3 → ~5,0 ms, FPS 63 → 142–160.

## Devir notu (2026-12-13, Claude)

Kod yazıldı. `/Zs` Studio 12/12 + Player 8/8 PASS (`VulkanViewportBackend.cpp` hariç: betik orada FidelityFX include yüzünden hep FAIL veriyor; o dosyada yalnız 2 değişiklik var: kayıt çağrısı + TRANSFER_SRC). Derleme sonrası sıra: `NEXT_BUILD_CHECKS.md` en üst bölüm →
`scripts/tools/fit_light_influence_boxes.py` (Son Sinyal'de önce dry-run, sonra `--apply`) →
`scripts/test/test_light_influence.py --live` → Player'da `rt_player_atmosphere_perf.py` ile 12 Aralık tablosuyla kıyas.
Kutular kurulup kabul geçince `scripts/son_sinyal/station_grass.py` içindeki `ss_verge_outside` bölge kuralı (4 ışığı
gizleyen yama) sökülür (kural 5).

## Kümelenmiş maske canlı sonuç (2026-12-13, 11:00 derlemesi)

- Test 7/7 PASS. Dışarıdan: 31 sınırlı ışık, 4608 kümeden yalnız 34'ü dolu (küme başına en çok 10, ort. 4,8),
  global maske yalnız güneş. Kamera dururken yükleme sayacı artmıyor (685 → 685).
- Studio 1680×945 main_pass, yerel ışıklar açık/gizli: **5,3 / 5,0–6,0 ms** (önce 8,7 / 5,2) — iç ışıkların ana
  geçiş maliyeti ölçüm gürültüsünün altına indi.
- Player (aynı betik): 720p **142–160 FPS, GPU 4,8–5,5 ms** (main_pass 2,20, shadow_atlas 1,51); 1080p
  **95–104 FPS, GPU 8,0–8,9 ms**. 12 Aralık: 63 FPS / 13,3 ms ve 50 FPS / 18,1 ms.
- Görsel: oda içi, operasyon salonu, kapı önü — karo/dilim biçimli kesik yok, oda görüntüsü öncekiyle aynı.
- Jittersız frustum: oda içinden bakarken gölgeli iç ışıklar artık önbellekten (dirty 0 / cached 6, önce her kare 6).
  Güneş kaskadları Player'da hâlâ her kare 3/3 kirli — ayrı sebep (hava/malzeme hash adayı), açık.
- ★ Ayrıca bulunan ESKİ hata: `ProjectManager::serializeLights` `name` yazmıyordu (okuyan taraf okuyor) → Studio'dan
  her kayıt ışıkları `Light_<i>` yapıyordu. Düzeltildi (derleme bekliyor); Son_Sinyal_Exterior.rtp'deki adlar
  yedekten geri yazıldı. Aynı kayıt dahili `__RayTrophi_Internal_SkyCloudVolume`'u da `vdb_volumes`'a yazdı
  (dosyadan elle çıkarıldı; serializer hâlâ yazıyor — açık).

## Kümelenmiş ışık maskesi (2026-12-13 öğleden sonra, CANLI PASS)

Neden karo-derinlik (Forward+) değil de küme: Forward+ ön geçiş derinliğini ister. Prepass ile ana geçiş aynı render
pass'te; araya compute koymak geçişi bölmek demek (yalnız RT gölge karesinde yapılıyor). Ayrıca saydamlar ve
prepass kapalı profiller (iGPU/Android) dışarıda kalırdı. Küme derinliğe bakmaz, CPU'da kurulur, geçiş bölmez.

- Izgara 16×9 karo × 32 log dilim (clip-w 0,1–2000 m). CPU (`binLight`) her ışığın dünya kutusunu (menzil ∩ kutu,
  +5 cm pay) 8 köşesinden izdüşürür ve kapladığı kümelere bit yazar. Köşe near arkasındaysa tüm ekran. Menzilsiz
  ışıklar + güneş `clusterGrid.w` global maskede. Maske değişmediyse yükleme atlanır (hash).
- Shader `previewClusterLightMask(P)`: AYNI jittersız satırlarla P'yi izdüşürür → CPU ile Y-yönü/viewport
  konvansiyonu ayrışamaz. Döngü maske dışı ışığı veri okumadan atlar. sdf_surface/volume değişmedi (tam döngü).
- Sınır: cepheye bitişik kutular cephe kümelerinde kalır (derinlik dilimi 40 m civarında ~%33 genişlik). Kalan
  maliyet bu kümelerle orantılı.
- Aynı partide: frustum eleme jittersız matrisle (TAA açıkken sabit kamerada scatter'lı gölge yüzleri her kare
  kirleniyordu).

## Player sonucu (2026-12-13, Release, RTX 3060, `rt_player_atmosphere_perf.py`, kutular SAHNEYE KAYDEDİLDİ)

12 Aralık 22:39 tablosuyla aynı betik, aynı kamera, 4 iç gölgeli ışık AÇIK, `ss_verge_outside` gizlemesi yok (39/39 görünür).

| Profil | FPS önce → sonra | GPU önce → sonra (ms) |
|---|---|---|
| 720p | 63,2 → **108–117** | 13,31 → **7,2–7,8** |
| 720p düşük kalite | — → 120,7 | — → 7,0 |
| 1080p | 50,4 → **68–71** | 18,07 → **13,3** (p95 14,3–16,8) |

720p aşamaları: shadow_atlas 7,55 → **1,60** (yalnız güneş kaskadları; iç ışıklar 6/6 önbellek), main_pass 4,32,
post 0,66, prepass 0,37. CPU'da kalan: `simulation_tick` ~3 ms, collider `surface_cache_rebuild` ~1 ms.
Bu sonuçla `ss_verge_outside` gizleme kuralı gereksiz (sökülebilir).

## Canlı sonuç (2026-12-13, Studio 1680×945 material, aynı kamera; GPU sayıları ±1 ms gürültülü, 120 kare ortalaması)

| Kol | shadow_atlas | main_pass |
|---|---|---|
| parti öncesi taban | 3,27 | 11,16 |
| menzil (kutusuz) | 3,26 | 8,2–8,9 |
| menzil + kutu (27 ışık, `fit_light_influence_boxes.py --apply`) | **1,64** | 8,3–9,1 |
| yerel ışıklar gizli (alt sınır) | 1,9–2,1 | 5,1–5,4 |

- `test_light_influence.py --live` 6/6 PASS. Dışarıdan bakınca 30 ışık ilgisiz, yalnız `ss_relay_lamp` + güneş ilgili;
  2 gölgeli iç ışık 180/180 yüz önbellekten, `far_z` 928 m → 5 m.
- Odaya girince (0,5; 1,6; 3,6) ilgi maskesi 8 ışığı ilgili yapıyor, gölgeler çiziliyor; görüntü doğru (göz kontrolü).
- Kutu yerleştirme: 38 ışıktan 27'si kapalı odada (kutular 0,7–12 m), 11'i değil (namlu/statü ışıkları menzil 0,1 m,
  lambalar kapı açıklığı görüyor).
- ★ **Kalan ~3–3,5 ms:** kutuyla REDDEDİLEN yerel ışıklar da ana geçişte maliyet tutuyor (gizli: 5,2 / kutulu: 8,7).
  Yani piksel başına 32 ışığı gezmek + etki testi bu kadar tutuyor. Bağlama 6'yı `readonly` yapıp atomik kelimeyi
  takma blokla yazmak ÖLÇÜLÜR bir fark yapmadı (değişiklik doğru olduğu için kaldı). Gerçek çözüm döngüye girmeden
  elemek: **ekran karosu başına ışık maskesi (Forward+)**. Prepass derinliğinden karo min/max, kutu/küre testi, 32 bitlik
  maske; ana geçiş yalnız maskedeki bitleri gezer. Bu, ilgi maskesini de gerçek derinlikten, gecikmesiz verir. C++ işi
  (yeni compute geçişi + tampon), ayrı parti.
- Kutular sahneye KAYDEDİLMEDİ (yalnız bellekte test edildi). Kalıcı olması için betik `--apply` + proje kaydı.

## Sorun (ölçüm 2026-12-13, Studio 1680×945 material modu; Player ölçümü 2026-12-12)

Son Sinyal Exterior'da 39 ışık var: 37 point (4'ü gölgeli), 1 spot, 1 güneş. Kamera dışarıda (32; 1,5; 43) ve iç ışıklar 37–65 m uzakta.

| Kol | GPU | shadow_atlas | main_pass |
|---|---|---|---|
| taban | 17,2 ms | 3,27 | 11,16 |
| iç gölgeler kapalı | 17,2 | 1,93 | 12,1 |
| iç ışıklar tamamen kapalı | 11,9 | 2,39 | **5,2** |

Player 720p (12 Aralık): 4 iç gölge kapatılınca GPU 13,7 → 6,3 ms, shadow_atlas 7,95 → 1,09 ms.

Üç ayrı kök neden:

1. **Gölge yüzleri her kare kirli.** Nokta ışık küp yüzünün far düzlemi sahne sınırının köşesiydi (`far_z` 928 m). 60 m
   uzaktaki iç ışık arazi + scatter dahil 2,5 M üçgen çiziyordu. Kamera-cull'lu scatter caster'ı yüz imzasına kamerayı
   kattığı için önbellek hiç tutmuyordu (ölçüm: dirty=6 cached=0 her ışık).
2. **Işık döngüsünde menzil yok.** `1/d^falloff` hiç sıfıra inmiyor; her piksel 32 ışığı ve gölge okumasını NdotL'den
   önce değerlendiriyordu.
3. **Hapsetme/oklüzyon yok.** 33 gölgesiz iç ışığın otomatik yarıçapı 15–50 m. Kamerayla bina arasındaki zemin bu
   yarıçapın içinde. Yani bu ışıklar duvardan sızıp dışarıyı **gerçekten** aydınlatıyordu. Saf mesafe kesimi yetmez.

## Tasarım

Etki = `küre(konum, menzil) ∩ isteğe bağlı dünya AABB kutusu`. Tek tanım: `include/LightInfluence.h`.

- **Menzil**: `influence_range` (0 = otomatik). Otomatik: `color·intensity / d^falloff = 0,01` olan mesafe
  (`kAutoRangeIrradiance`). Shader'da Karis penceresi `(1-(d/r)^4)^2` ile tam menzilde sıfıra iner.
  ★ Anlam değişikliği: mevcut ışıklar uzakta artık pencereyle kararıyor. Alan adı yeni olduğu için eski veri yanlış okunmuyor.
- **Kutu**: `influence_box_enabled/min/max`. Kutunun dışında ışık sıfır (2 cm pay). Gölgede kutu dışındaki caster atlanır.
  Bu kesin bir eleme: ışık ve aydınlattığı nokta kutunun içindeyse aradaki doğru parçası da içindedir.
- **İlgi maskesi**: `material_preview_frag` bir ışığı gerçekten alan (etki içinde + NdotL>0) her görünür fragment için
  `lightRelevanceLive`'a `atomicOr` yapar (`early_fragment_tests` açık; önce okuma yapıldığından atomik az). Kare
  başında maske slot başına kopyalanıp sıfırlanır (`BodyCapsuleShadows.cpp: recordPreviewLightInfluence`); host
  ~2 kare geriden okur. 12 okumalık histerezisle "ilgili" sayılır.
  - İlgisiz gölgeli ışığın yüzleri **karo hâlâ o görünümü tutuyorsa** yeniden çizilmez (`tileViewKeys`). Hiç
    çizilmemiş karo yine de çizilir, yani ilgili hale gelen ışık gecikme sırasında başka ışığın derinliğini okumaz.
  - Gölge bütçesi önce ilgili ışıklara gider (eskiden liste sırası).
- **Far düzlemi** = min(sahne köşesi, etki uzaklığı).
- **RT gölge** (`rayfusion_rt_shadow.comp`): etki dışındaki piksel o ışık için ışın atmaz.
- Veri, sahne globalleri SSBO'sunun kuyruğunda (binding 6, kapsül bloğundan sonra; yeni binding yok). `sceneFlags`
  bit9 (512) yoksa shader o bölgeye dokunmaz, böylece eski exe + yeni shader güvenli.
- Path tracer kullanmaz; orada hapsetme duvarlardan ve gölgeden gelir.

## Bilinen sınırlar

- İlgi maskesine yalnız ana mesh fragment'i yazar. SDF sıvı yüzeyi ve hacim (sis) piksellerinin aldığı ışık maskeye
  girmez. Yalnız sisten görünen bir ışığın gölge karosu bayatlayabilir (statikse doğru kalır).
- `material_preview_volume` ışık döngüsü hâlâ ilk 2/4/8 ışığı alıyor. Etki dışındakiler hızla atlanıyor, ama
  yuvayı yiyorlar. Düzeltmek `cachedShadows[li]` indekslemesini değiştirmeyi gerektiriyor.
- 2026-12-13 (yazıldı, derlenmedi): scatter grupları yerel (point/spot/area) yüzlerde instance başına
  eleniyor — her instance'ın sallanma zarfı (worldBBox + yarım köşegen) etki kutusu ∩ yüz frustumu ile
  test edilir, alt küme global instance tamponundan ardışık koşular olarak çizilir (kamera listesi yok →
  yüz kamerayı izlemez). Alt küme yalnız zarf/ışık değişince yeniden kurulur; imza alt kümenin
  politika-duyarlı hash'idir. >256 koşu → tek kapsayan aralık. Proxy mesh yerel yüzlere girmez.
  Ölçü: `shadow_lights[].scatter_instances`. Güneş kaskadları aynı.
- RayFusion küreleri (DEM/parçacık) tek bir sınır kutusuyla test ediliyor; kutusu odaya değiyorsa yüz dinamik sayılır.
- RT kapsamındaki point/spot ışıklar hâlâ atlasa da çiziliyor (çift iş, ayrı konu).
- Single-time raster yolu (`VulkanBackend.cpp` `single_time_raster`) maske kaydetmez, son bilinen maskeyi kullanır.

## IPC / script

`lights.set_influence {index, range?, box_enabled?, box_min?, box_max?}`, `lights.get` (+`influence_*`),
`lights.set_param influence_range`, `viewport.light_relevance`, `viewport.frame_timings.shadow_lights[]`
(+`influence_range`, `influence_box`, `relevant`, `skipped_irrelevant`, `scatter_instances`), `shadow_irrelevant_lights`
(frame_timings + frame_telemetry). Python: `rt.lights.set_influence`, `rt.viewport.light_relevance`.
Panel: ışık özelliklerinde "Influence" grubu (iki panel). RTP: `influence_range`, `influence_box_*`.
