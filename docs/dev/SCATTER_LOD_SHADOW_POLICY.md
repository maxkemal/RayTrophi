# Scatter LOD zinciri + gölge politikası (yol 1+2)

> **Durum:** AKTİF — 2026-12-14 **P0 + P1 + P1.5 + P2 + disk önbelleği CANLI PASS** (Player RoadValley: GPU 27,19 → **16,60 ms / 60,2 FPS**, üçgen 23,71 → **6,53 M**, gölge atlası **0,69 ms**).

## ★ GÜNCELLEME (2026-12-14, Antigravity — P1.5 + P2 + önbellek CANLI PASS)

### Canlı Ölçüm (2026-12-14 14:25, Player RoadValley, 720p, `--suite lod`, 2 tur ileri/geri)

| Durum | GPU ms (FPS) | Görünür üçgen | Tam üçgen | depth | main | shadow atlas |
|---|---|---|---|---|---|---|
| `lod_off` | 27,19 (36,8) | 23,71 M | 23,71 M | 6,075 | 10,675 | 1,212 |
| Önceki P0+P1 (`auto`) | 21,30 (46,9) | 11,60 M | 6,70 M | 3,330 | 7,590 | 1,480 |
| **Yeni P1.5+P2 (`auto`)** | **16,60 (60,2)** | **6,53 M** (LOD 4,08 M / 6 711 + proxy 0,67 M / 6 985 + culled 2 715) | **1,74 M** | **1,950** | **5,053** | **0,694** |

- **38/38** flat kaynak LOD1+LOD2 üretti (`boulder 20477→10237/4095`, `stone 14232→7116/2846`, `moss 10117→5058/2022` dahil 11 kaynak `qem`).
- **76/76 disk cache isabeti** (ikinci açılışta hazır olma **4,7 s → 1,3 s**).
- **Görsel doğrulama:** `auto` vs `off` ekran görüntüsü ortalama mutlak farkı **5,63/255** (yağmur/TAA gürültü tabanında; ağaç, çim, çiçek, kaya ve gölgelerde gözle görülür kayıp yok).
- **IPC sözleşmesi:** `viewport.frame_telemetry` (`lod_culled_instances=2715`), `scatter.get_lod` (`ss_hl_fir` 360/140/24/0 px, `ss_hl_wildgrass` 160/64/16/6 px, `ss_hl_boulder` 360/140/0/0 px), `scatter.get_shadow`/`set_shadow` (`ss_hl_fir` `all`+bias 1, `ss_hl_wildgrass` `near`+bias 1, `ss_hl_boulder` `all`+bias 0, geçersiz mod reddi) **PASS**.

Devir notundaki 1–5. önceliklerin tamamı tek x64 Release TAM derleme partisinde uygulandı:
1. **Yakın ağaç / büyük mesh Auto LOD profili (`ScatterLod.h`, `VulkanBackend_ScatterLod.cpp`):** `sourceTriangles >= 8000` veya `boundingRadius >= 2.5 m` kaynaklar Auto modda `360 / 140 / 24 px` eşiklerini alır (68k üçgenli ladin 30 m yerine ~13 m'de LOD1'e, ~35 m'de LOD2'ye geçer).
2. **Kapalı-mesh QEM sadeleştirici (`Viewport/ScatterLodSimplifier.{h,cpp}`):** Dış bağımlılıksız, PC + Android NDK uyumlu Garland–Heckbert QEM kenar-çökertme sadeleştiricisi (açık sınır düzlem cezası, normal-terslenme koruması, materyal/UV dikiş koruması). `ScatterLodBuilder` bileşen seyreltmesi `too_few_components` veya `mostly_one_piece` döndürdüğünde otomatik QEM dalına düşer (`[ScatterLod]` logunda `qem` etiketi).
3. **`cull_px` 5. seviye + `ScatterViewCull` sökümü:** `ScatterLod` + `raster_cull.comp` (`MeshParam` 96→100 B, `C_CULLED = 5`, `MeshStateGPU::lastCulled` mevcut 32 B yuvada). Auto modda küçük rüzgârlı bitkiler `cull_px = 6 px` altında (kararlı hash bandıyla) ana görünüm + depth prepass'ten düşer; gölge etkilenmez. `ScatterViewCull.h` + `InstanceGroup::view_cull` + ölü RTP kaydı söküldü. Telemetriye `lod_culled_instances` eklendi.
4. **P2 grup başına gölge politikası (`Viewport/ScatterShadowPolicy.h`, `MaterialPreviewShadow.cpp`, `RtApiScatterShadow.cpp`):** `InstanceGroup::shadow { mode: auto|none|near|all, distance_m, lod_bias }` (Auto: küçük rüzgârlı bitki `near` + bias 1, ağaç `all` + bias 1, kaya `all` + bias 0). `Ranges` ve yerel yüz `perInstance` çizimleri kamera-bağımsız instance koşularını koruyarak doğrudan gölge LOD mesh'ini (`lod1`/`lod2`) bağlar. Kaynak nesnenin `RayVisibility::shadow` biti ve `mode=none` artık scatter `ri.mask`'e uygulanır. Yüzeyler: `scatter.get_shadow`/`set_shadow` (IPC + Python + Player politikası), Terrain/Scatter paneli "Shadow Policy" kartı, RTP `"shadow"`.
5. **LOD disk önbelleği (`Viewport/ScatterLodCache.{h,cpp}`):** 64-bit FNV-1a geometri + `keep` + `seed` + sürüm anahtarlı atomik ikili `.rtlod` önbelleği (`%LOCALAPPDATA%/RayTrophiStudio/cache/scatter_lod`, `RAYTROPHI_SCATTER_LOD_CACHE=0` ile kapatılabilir).
6. **Doğrulama:** `raster_cull.spv` (vk1.2 + vk11) `glslc`/`spirv-val` PASS; `audit_shader_struct_layout.py` (100 B), `audit_raster_lod_budget.py`, `audit_player_includes.py` (821/821) PASS. Android `player_sources.cmake` dahil tüm proje dosyaları güncellendi.

## ★ DEVİR NOTU (2026-12-14, Claude → sonraki ajan)

**Kodda ve canlı:** P0 (preset bağlama tazeleme, gölge Ranges kapısı, pahalı proxy) + P1 (flat kaynakta
bileşen seyreltmeli LOD1/LOD2, izdüşüm çapıyla GPU seçimi). 13:08'de derlendi; Player RoadValley'de
ölçüldü: GPU 29,2 → 21,3 ms, üçgen 23,7 → 11,6 M, görsel kayıp yok (ayrıntı aşağıda "Ölçüm").
**Commit edilmedi** — ağaçta Codex'in ve başka oturumların değişiklikleriyle karışık; `git add -A` YOK, dosya dosya.

**Dosyalar:** `Viewport/ScatterLod.h` (ayar + `resolve`, tek yorum noktası), `Viewport/ScatterLodBuilder.*`
(üretici), `Backend/VulkanBackend_ScatterLod.cpp` (GPU mesh + bağlama doldurma), `VulkanBackend_Raster.cpp`
(çıkış bölgeleri, bağlama), `VulkanViewportBackend.cpp` (imza kontrolü, globals, telemetri, flat ön geçiş
çağrısı), `MaterialPreviewShadow.cpp` (seviye devri), `shaders/raster_cull.comp`, `RasterGpuCull.*`,
`Api/RtApiScatterLod.cpp`, IPC/Python/`RtPlayerIpcPolicy.h`, `scene_ui_terrain.hpp` ("LOD Chain"),
`InstanceManager.cpp` (RTP `lod`). Test: `scripts/test/rt_player_foliage_shadow_ab.py --live --suite lod`,
envanter `scripts/test/rt_scatter_inventory.py`.

**Tuzaklar:**
- Facade (`Triangle`) yolu ÖLÜ — LOD yalnız flat SoA kaynakta; facade'a özellik ekleme.
- raster_cull ABI: `MeshBinding` 96 B, Globals 140 B, state 32 B, sayaç adımı 8. GLSL ve C++ bayt bayt eş olmalı.
- Eşik ölçüsü **çap/viewport yüksekliği px** (yükseklik değil). Auto 160/64/16, keep 0,5/0,2.
- Keep değişimi mesh yeniden üretir (`g_scene_geometry_generation`++); eşik/mod değişimi yalnız bağlama imzası.
- Player'da `scatter.list_groups` ve `camera.set` yok: A/B betiği bitince BÜTÜN gruplara `auto` yazar;
  referans poz spawn [32, 1.43, 43].
- Gölge kaskadları sahibi tam ayrıntıyla çizer (LOD seviyelerini atlar) — gölgeye özgü LOD P2'nin işi.

**Sıradaki (öncelik sırasıyla):**
1. **Yakın tam ayrıntı:** kalan 6,7 M üçgen ~1 480 instance'tan; yakın ladin 68 k üçgen. LOD1 eşiğini ağaç
   boyutunda ayarla / ağaç için ayrı Auto profili; `--suite lod` ile ölç.
2. **Kapalı mesh LOD'u** (kaya/taş/yosun `too_few_components`): meshoptimizer (MIT) basitleştirme dalı.
3. **`scatter_view_cull` kararı** (aşağıda) — LOD zincirine son seviye olarak katmak önerilir.
4. **P2** grup başına gölge politikası (§3).
5. LOD mesh'lerini sidecar'da önbelleğe al (açılışta yeniden üretim maliyeti ölçülmedi).

### `scatter_view_cull` nedir (yarım iş, 2026-12-13, başka Claude oturumu)

Unreal'daki "cull distance start/end + min screen size" fikri: ana görünümde küçük instance'ları mesafe
bandı ve ekran boyuyla **tamamen eler**, sert halka yerine instance hash'li olasılıkla seyrelterek.
Tasarıma göre yalnız ana görünüm + depth prepass'i etkiler, gölge etkilenmez ("view twin" çıkış bölgesi).
- **Var olan:** `include/Viewport/ScatterViewCull.h` (Settings/Resolved/resolve/signature; takip
  edilmeyen yeni dosya), `InstanceGroup::view_cull` alanı, RTP `view_cull` kayıt/yükleme (iki yükleyici).
  Auto: yarıçap ≤ 2 m ve yükseklik < ekranın %1'i (~7 px @720p) olanlar silinir, %2'den itibaren seyrelir.
- **Olmayan:** GPU tüketicisi (`raster_cull.comp`'ta yok), API/IPC/Python, panel. Yani ayar kaydediliyor
  ama **hiçbir şey yapmıyor** — tam olarak CLAUDE.md'nin "panel yalan söyler" sınıfının tohumu.
- **Çakışma:** LOD zinciri aynı ölçüyle (ekran boyu, hash bandı) aynı shader dalında seviye seçiyor; proxy
  16 px çapın altında başlıyor. view_cull bunun bir alt basamağı olurdu (proxy'yi de at).
- **Öneri:** ayrı sistem olarak bitirme; `ScatterLod`'a `cull_px` (5. seviye = çizme) ekle, classify'da
  `level 4 → return` (sayaç tut), `ScatterViewCull.h` + `view_cull` alanını sök (kural §5: iki yol yaşatma;
  alan adı değişir, eski RTP anahtarı yok sayılır). Gölge zaten etkilenmez: kaskadlar sahibi `direct`
  Ranges ile çizer, kamera listesini kullanmaz; yerel ışık yüzleri de. Beklenen kazanç küçük: bugün proxy
  9 455 instance / 0,9 M üçgen — tavan bu.

### Ölçüm (2026-12-14 13:15, Player RoadValley, spawn [32, 1.43, 43], 720p, yağmur 48,6 mm/h, 2 tur ileri/geri)

`rt_player_foliage_shadow_ab.py --live --suite lod`:

| durum | GPU ms | görünür üçgen | depth | main | shadow atlas |
|---|---|---|---|---|---|
| auto (varsayılan) | **21,3** | **11,6 M** (tam 6,7 M + LOD 4,0 M / 5 709 inst + proxy 0,9 M / 9 455) | 3,33 | 7,59 | 1,48 |
| off | 29,2 | 23,7 M | 6,07 | 11,05 | 2,71 |

- **LOD zinciri −7,9 ms GPU (−%27), −12,1 M üçgen (−%51).** Kazanç depth + main + gölge atlasında; post değişmiyor.
- P0-2: `quality`/`balanced`/`performance` gölge atlası 1,2–1,5 ms (eskiden `quality` 4,7 ms). Güneş gölge üçgeni LOD'dan bağımsız.
- P0-1: preset değişimi anında etki ediyor (bölme bayrağı + üçgen). Bütçe hedefleri (24–48 M) görünenin üstünde → bu sahnede bütçe neredeyse hiç bağlamıyor.
- Görsel: off ↔ auto aynı kare; çayır/uzak bant ortalama mutlak farkı, iki auto karesi arasındaki gürültü düzeyinde (5–9/255); yeşil kapsama oranı off değeri iki auto arasında. Ölçülebilir seyrelme yok.
- Log: 38 flat kaynak; 27 LOD üretti, 6 `mostly_one_piece` (küçük sorrel/violet/ladyfern), 5 `too_few_components` (kaya/taş/yosun — kapalı mesh, ileride meshoptimizer). Ladin 68 514 → 31 048 / 12 228.
- **Sıradaki kaldıraç:** kalan 6,7 M üçgen yalnız ~1 480 tam ayrıntı instance'tan (ortalama ~4,5 k). Yakın ladinler (68 k) baskın aday; LOD1 eşiği (160 px çap) ve kapalı mesh LOD'u buraya bakmalı. Sabahki 13,7 M ölçümü başka kamera pozisyonundaydı ([20.9, 1.43, 11.6]) — karşılaştırma değil.

## 0. Yazılan (2026-12-14, P0+P1, tek derleme)

Kaynak yalnızca **flat SoA**; facade (`Triangle`) yolu ölü, LOD almaz.

- **P0-1 preset tazelenmiyordu:** `rasterCullBindingsSignature()` (preset + grup başına çözümlenmiş LOD)
  her kare karşılaştırılıyor; değişirse `m_rasterCullBindingsDirty`. Eşik/mod düzenlemesi de bu yoldan.
- **P0-2 gölge:** `direct` (Ranges) kapısından `!rasterScatterLodSplitEnabled()` kaldırıldı. Kaskadlarda sahip
  tam ayrıntıyla Ranges ile çizilir; türetilmiş seviyeler (`lodMeshKeys`, `proxyMeshKey`) sahibin
  `maxInstanceDiagonal`/sınırlarını devralır ve sahip `direct` çizdiyse atlanır. Gölgeye özgü LOD = P2.
- **P0-3 pahalı proxy:** proxy alanları yalnız proxy üçgeni sahibinkinden azsa dolar; bütçe bölmesi
  (`kFlagLodSplit`) yararsızsa kurulmaz.
- **P1 üretim** `ScatterLodBuilder` (bileşen seyreltme): konum weld → union-find bileşenler → alanın ≥%8'i
  olan bileşen çapa (hep kalır) → kalanlar `hash(i^seed)` sırasıyla `keep`×alan dolana dek tutulur →
  tutulanlar ağırlık merkezi etrafında yatay `min(2.5, (1/kept)^0.75)` genişletilir (kapsama korunur).
  Reddetme gerekçeleri logda: `too_few_triangles` (<32), `too_few_components` (<6), `mostly_one_piece`,
  `no_saving` (>%85). Her kaynak için tek `[ScatterLod]` satırı. Seviyeler `<key>::lod1/2`, `isScatterProxy`.
- **P1 seçim** `raster_cull.comp`: izdüşüm **çapı** (px, viewport yüksekliği) `(2rk)² < (px·j)²d²`;
  `j` = kaynak tuzlu bant titremesi (`kBandWidth` 0,15). Eksik seviye daha ince seviyeye düşer; instance'ı
  yalnız bütçe düşürmesi atabilir. Varsayılan (Auto): LOD1 < 160 px, LOD2 < 64 px, proxy < 16 px
  (proxy yalnız rüzgârlı bitkide), keep 0,5 / 0,2. Not: §3'teki 64/24/8 **yükseklik** taslağıydı;
  çap ölçüsüne ve ilk deneme için cömert eşiklere çevrildi — ölçümle ayarlanacak.
- **ABI:** `MeshBinding` 96 B, Globals 140 B (`lodPixelScale`, `screenLodBandWidth`), mesh state 32 B,
  sayaç adımı 8. `RasterMeshBuffer`, `RasterGeometryStats`, `RasterTelemetry`, `InstanceGroup` düzeni değişti.
- **Yüzeyler:** `scatter.get_lod` / `scatter.set_lod` (grup `"*"` = hepsi; Player'da da açık), Python
  `rt.scatter.get_lod/set_lod`, panelde "LOD Chain" (aynı `rtapi::setScatterLod`), RTP `group.lod`,
  `viewport.frame_telemetry` `lod_triangles` / `lod_instances`. Keep değişimi raster geometriyi yeniden kurar.

Hedef: geometri yoğunluğunu (RoadValley 720p'de 13,7 M görünür üçgen ≈ **piksel başına
~15 üçgen**) düşürmek ve gölge geçişinin aynı yoğun geometriyi her kaskada tekrar
çizmesini önlemek. Bu, "sanal geometri / küme-DAG" hedefinin ilk ve en ucuz katmanı: instance
seviyesinde LOD + impostor, gölge için kaba LOD ve grup başına gölge politikası.
Küme/meshlet LOD'u, hiyerarşik culling ve GPU rüzgârı sonraki yollar (bkz. sonda).

## 1. Ölçülen durum (2026-12-14)

- Player 720p kar: GPU 21 ms = ana 7,8 + derinlik 3,5 + gölge 1,6 + bulut 1,9 + post 6,1.
  Prepass kapalıyken ana geçiş 30,6 ms (bitki overdraw'u). Güneş gölgesi kapalı −2,2 ms.
  Ayrıntı: `SON_SINYAL_ROADMAP.md#roadvalley-perf-1214`.
- **Envanter** (`scripts/test/rt_scatter_inventory.py`, konumlar `.rtp.bin`'den):
  18 grup, ~34 bin instance, alan ~150×175 m. Başlangıç kamerasından mesafe:

  | Bant | Instance (yaklaşık) |
  |---|---|
  | 0–10 m | ~2,8 k |
  | 10–25 m | ~8,2 k |
  | 25–50 m | ~9,6 k |
  | 50–100 m | ~11,7 k |
  | 100–200 m | ~0,4 k |

  En kalabalıklar hep rüzgârlı çim: wildgrass 6637, tundra 5561, cocksfoot 3953,
  dallis 3746, brome 3391, wheat 3286. 179 köknar çoğunlukla 25–100 m.
  73° FOV, 720p'de 1 m'lik bitki 75 m'de ~6 px boyunda — tam mesh'le çiziliyor.
  **Eksik:** kaynak başına üçgen sayısı (Studio `--studio` ile, derlemeden sonra).

## 2. Mevcut proxy yolu — neden "kötü sonuç" verdi (kodla doğrulandı)

1. **Preset değişikliği hiçbir şeyi değiştirmiyor.** `setViewportQuality`
   (`RtApiViewport.cpp:822`) yalnız `g_viewport_raster_rebuild_pending` kurar;
   `buildRasterGeometry` geometri nesli değişmediği için erken çıkar
   (`VulkanViewportBackend.cpp:7608`), `m_rasterCullBindingsDirty` kurulmaz,
   `kFlagLodSplit` bayat kalır. Kodun kendi yorumu bu hatayı tarif ediyor.
   Sonuç: `quality` preset'inde görünür üçgen birebir aynı (13,74 M).
2. **Gölge ise preset'i canlı okuyor** (`MaterialPreviewShadow.cpp:2621`):
   `full` dışındaki her preset'te `ShadowCascadePolicy::Ranges` (ışık frustum'una
   göre instance aralığı) kapanır, her kaskada kamera-görünür instance'ların
   tamamı çizilir → gölge atlası 1,6 → 4,7 ms. Proxy'lerin `maxInstanceDiagonal`'ı
   0 olduğu için küçük-caster elemesi de onlara uygulanmıyor.
3. **Proxy tek seviye ve sabit 96 üçgen** (çapraz şerit, `ensureScatterProxyMesh`
   `:8202`). Kaynakla karşılaştırılmıyor: 96'dan az üçgenli çim kaynağında proxy
   daha PAHALI. Ara seviye (LOD1) yok, impostor yok.
4. **Seçim ekran boyuna değil bütçeye bağlı** (`raster_cull.comp` `classify`/
   `finalize`): eşik, sahne toplam talebi hedefin altındaysa hiç düşürmüyor;
   Material Preview'da `quality` hedefi 48 M, `performance` ~24 M — ikisi de
   13,7 M görünürün üstünde, yani bütçe yolu bu sahnede asla devreye girmez.
5. **Grup başına gölge ayarı yok.** Scatter instance'ları `mask = 0xFF` sabit
   (`:9302`), nesne `shadow` görünürlük biti scatter'a uygulanmıyor; gölge LOD'u yok.
6. `InstanceGroup::view_cull` (`ScatterViewCull`) seri hale geliyor ama hiçbir
   tüketicisi yok (yarım kalmış iş — panoda `scatter_view_cull` satırı, 2026-12-13).

## 3. Tasarım

### P0 — düzeltmeler (küçük, önce)
- Preset değişince cull bağlamaları yeniden kurulsun (`m_rasterCullBindingsDirty`
  ya da yalnız LOD bayraklarını tazeleyen yol; tam geometri yeniden kurulumu değil).
- Gölgede `direct` (Ranges) yolu LOD açıkken de çalışsın; LOD seviyeleri sahibin
  `maxInstanceDiagonal`'ını devralsın ki küçük-caster elemesi uygulansın.
- Seviye üçgeni kaynağınkinden ≥ ise o seviyeye düşürme yok.

### P1 — kaynak başına LOD zinciri (Vulkan birincil, çekirdek üretir)
- `ScatterSource` içinde `lods[]`: LOD0 = kaynak, LOD1, LOD2, son seviye impostor.
- **Bitki için üretim = bileşen seyreltme**, yüzey basitleştirme değil: bağlantılı
  bileşenler (kart/yaprak/sap) bulunur, LOD1 ~%40, LOD2 ~%15 tutulur; kalanlar
  alan korunacak şekilde ölçeklenir (yoğunluk/kapsama kaybolmasın). Seçim deterministik
  (kaynak hash'i). Ağaç gövdesi gibi kapalı mesh'ler için ileride meshoptimizer (MIT).
- Son seviye: mevcut çapraz şerit (yalnız kaynak > ~4×96 üçgense), yoksa seyreltilmiş
  en küçük LOD son seviye olur. Oktahedral impostor bu partide yok.
- Üretim çekirdekte (`src/Scene/`), flat SoA hedefler, ilk yüklemede bir kez;
  sidecar önbelleği ikinci partide (kaynak hash anahtarlı).
- **Seçim ekran boyuyla**: instance'ın izdüşüm yüksekliği (px) → seviye eşikleri
  (varsayılan LOD1 < 64 px, LOD2 < 24 px, impostor < 8 px; ±%15 histerezis yerine
  kaynak hash'li bant titremesi, mevcut `kRasterLodBandWidth` gibi). Bütçe yolu
  küresel çarpan olarak kalır, karar vermez.
- `raster_cull.comp`: ikili `toProxy` → seviye indeksi; `MeshBinding`/`MeshParam`
  N seviyeye (bayt düzeni iki tarafta aynı); seviye başına ayrı çıkış bölgesi ve
  dolaylı komut. **Shader ABI değişikliği → panoya §2.**

### P2 — gölge politikası (grup başına)
- `InstanceGroup::shadow { mode: none|near|all, distance_m, lod_bias }`.
  Varsayılan: rüzgârlı küçük bitki `near` (yalnız en yakın kaskad), `lod_bias` +1;
  ağaç/kaya `all`, bias 0. Eski RTP'de alan yoksa bu varsayılanlar (alan adı yeni).
- Gölge geçişi seviyeyi kendi seçer: kamera seviyesi + `lod_bias`, kaskad
  çözünürlüğüne göre texel boyu ölçütüyle.
- ★ **2026-12-15: kademe başına LOD adımı SÖKÜLDÜ.** Gölge LOD'u bir verici için bütün
  görünümlerde `lod_bias`'tır. Eskiden kademe sırası kadar adım ekleniyordu (yakın LOD1, ötesi LOD2).
  FPS kamerada yakın kademe ~5 m olduğundan ağaç tacı oyuncunun çevresinde sıklaşıyor,
  zemindeki güneş lekeleri yaklaştıkça kapanıyordu (RoadValley ladin). Fark haritası değişimin
  yalnız yakın kademede olduğunu gösterdi. Maliyet: ladin bias 2/1/0 = gölge atlası 1,47 / 1,72 / 1,94 ms.
- Nesne `shadow` görünürlük biti scatter instance maskesine de uygulanır.

### Yüzeyler (kural §1)
- IPC/Python: `scatter.get_lod` / `scatter.set_lod` (eşikler, seviye oranları),
  `scatter.get_shadow` / `scatter.set_shadow`; `viewport.frame_timings`'e seviye
  başına instance/üçgen sayaçları. Yetki satırları + descriptor overlay.
- Panel: Terrain/Scatter grup bölümünde "LOD" ve "Shadow" kartları.
- RTP: grup altında `lod` ve `shadow` anahtarları.

## 4. Kabul
1. `rt_scatter_inventory.py --studio` tablosu (önce/sonra aynı kamera).
2. `rt_player_foliage_shadow_ab.py --suite geometry`: görünür üçgen hedefi
   ≤ ~4 M (720p), derinlik+ana geçiş toplamı belirgin düşüş, gölge ≤ bugünkü.
3. Görsel: 10/25/50/100 m'de seviye geçişinde patlama yok; uzak çim kapsaması
   (yoğunluk hissi) kaybolmuyor — en sinsi başarısızlık budur: seyrek ama "makul"
   görünen çayır.

## 5. Sonraki yollar (bu partide değil)
3) Rüzgâr vertex shader'da (CPU 17 k bitki/kare yazmıyor). 4) Hiyerarşik GPU
culling + Hi-Z. 5) SDSM adaptif kaskad. 6) Küme/meshlet LOD (statik büyük mesh).
