# Sıradaki derleme kontrolleri

## DERLEME BEKLİYOR: "Derinlik ön geçişi" kutusu masaüstü Player'dan kalktı (26 Aralık, Claude; yalnız Player artımlı)

> **Olay:** kullanıcı "probu açıp kapattım, 100 FPS 30'un altına indi" dedi. Problar kapalıydı; `player_operator.json` içinde `depth_prepass: false` kayıtlıydı.
> Tek geçişli çizim (`VisibilityRaster`) ön geçişe bağlı, kapanınca hatasız devre dışı kalıyor.
> **Okunan (kullanıcının Player'ı, RoadValley; farklı noktalar, eşli A/B değil):** kapalı GPU 41,9 ms (main_pass 40,2); açık 11,4–13,4 ms (depth_prepass 3,3 + main_pass 5,9–8,0).

1. Player'ı aç, Grafik → Özel: kutu görünmemeli. `viewport.raster_depth_prepass` → `effective: true`. SceneLog'da `[Visibility] pipelines ready` olmalı; yoksa eski pahalı yoldasın.

## DERLEME BEKLİYOR: sönen lambanın prob ışığı hemen gitsin (26 Aralık, Claude; Studio + Player artımlı, shader yok)

> **Neden:** 4000 prob kare başına 32'şer, sabit sırayla ve %35 geçmişle yenileniyordu. Ayrıca sahne kıpırdayınca (her kare) uçuştaki sonuçların ~%28'i reddediliyordu.
> **Şimdi:** gücü %35'ten fazla değişip 80 ms öyle kalan nokta/spot ışığın çevresi (3,8–10 m) aynı bütçenin 3/4'üyle, yakından uzağa, geçmişsiz iki kez izlenir. Yumuşak yenileme uçuştaki işi reddetmez.
> **Ölçüm (yalnız sıralama, gerçek `ProbeField` kodu, GPU yok; parti 2 kare):** 4 m içi 720 → 4 kare, 8 m içi 748 → 28 kare. Çekirdek kontrolleri 0 hata (3 yeni).
> `ProbeField.h` yorumu "outstanding tickets are rejected" artık yalnız `invalidate` için doğru; başlık IBackend.h'ye girdiği için değiştirilmedi. Başka nedenle değişince düzelt. Durum `ProbePriority.h` / `ProbeField.cpp` içinde.

1. **Player, iç mekân, prob + çoklu sekme, lambayı patlat.** **Gör:** dolaylı ışık yarım saniyeden kısa sürede gider. **Bozuksa:** `rayfusion.bake_counters` → `probe_light_changes` artmıyorsa ışık değişimi görülmüyor; artıyor ama ışık duruyorsa kalan ışık başka kaynaktan (gölge dolgusu, otomatik pozlama).
2. **Ateş et:** namlu alevi 80 ms'den kısa; `probe_light_changes` her atışta artmamalı, duvarlar prob ışığıyla yanıp sönmemeli.
3. **FPS:** lamba patlarken prob iz süresi (`trace_ms`) artmamalı.
4. **Probu parti ortasında aç/kapat:** `in_flight` takılı kalmamalı, `valid` yine 4000 olmalı.
- ★ Sinsi: sürekli yanıp sönen çok sayıda lamba önceliği hep tutar; uzak problar 1/4 bütçeyle yavaş yenilenir (`probe_light_marked` sürekli hızlı artar).

## DERLEME BEKLİYOR: prob gölge dolgusu + spot ve metal sekmesi (26 Aralık, Claude; Studio + Player artımlı, 14 SPV iki klasörde)

> **Neden:** prob kapalıyken her yüzey engelsiz göğü alıyor; izlemeli prob bunu kesince gölge yalnız kararabiliyordu. İstasyon dışı (22; 0,6; 15), kapalı hale oran: gölge 0,32–0,49; dolgu 0,7 ile 0,81–0,82; aydınlık yerler 0,94–0,98.
> **Dolgu `rfGridMinimum.w` içinde** (0 kapalı, 1 + 1000 × dolgu): tablo boyutu aynı, eski exe yeni SPV ile eski sonucu verir. Dolgu bir sanat ayarı, ölçüm değil; tam RT ile karşılaştırılmadı.
> **Spot ışık** (tür 3) ve **metal** (F0'ın %45'i kadar dağınık) sekmeye girdi. İstasyon gündüzünde metalin etkisi küçük (0,32 → 0,35). Spot sekmesi C++ ister, HİÇ denenmedi.

1. **Player, istasyon dışı, prob + izlemeli + çoklu sekme aç/kapat.** **Gör:** cephe ve saçak altı kapalı haline yakın. **Bozuksa:** exe eski ya da `probe_shadow_fill` 0.
2. **Ayarlar → "Gölge dolgu ışığı" 0 ↔ 1.** **Gör:** gölge değişir, güneşli zemin değişmez. **Bozuksa:** `uploadedShadowFill` yenilenmiyor.
3. **Gece, direk lambaları.** **Gör:** `bounce_unsupported_lights` 9'dan 0'a iner (alan ışığı yoksa), lambanın çevresi hafif aydınlanır. **Bozuksa:** koni ters; ışık lambanın üstüne gider.
4. **Kaydet/aç:** Studio'da değeri değiştir, projeyi yeniden aç. **Gör:** `rayfusion.probe_field` → `shadow_fill` aynı.
5. **Çökme düzeltmesi:** istasyon yakınında prob aç/kapat + NPC, ≥ 10 dk, `Device lost` 0 (ilk uzun test geçti).
- ★ Sinsi: dolgu kapalı iç mekâna da gök ışığı verir (prob kapalıyken zaten böyleydi). Karanlık olması gereken oda gri görünürse değeri düşür.

## SHADER YERİNDE (14/14 SPV, C++ beklemeden çalışır) + 1 `.cpp` ARTIMLI (`RayFusionProbeTrace.cpp` halka 4→8): siyah duvar sarım hatası ve çoklu sekme gecikmesi düzeltildi (26 Aralık, Antigravity)

> **Yakalanan kök sebep (canlı duvar karesi A/B):** RoadValley arazi mesh'inin CW sarımı yüzünden açık hava probları da araziye `frontFace == false` ile çarptığından `sTerrainBackCount >= 6` tüm dış probları (`rejected_inside = 23.961`) yeraltı sanıp silmiş, dış duvarda yalnız bina içi problar kalınca duvar `#000000` siyah olmuştu. Ek olarak `rfSamplePrevProbeBounce` 1. sekme gök ışınının yerine eski probu koyduğu için çoklu sekme soğuk dolumda gecikme üretiyordu.
> **Kapsam:**
> - **Shader (14/14 SPV iki klasörde, Vulkan 1.2 + `spirv-val` PASS; ABI değişmedi):**
>   - `rayfusion_probe_trace_beta.comp`: sarım-bağımsız yeraltı testi (`direction.y > 0,35 && rfIsTerrainHit`, `sTerrainAboveCount >= 10` → yalnız gerçekten yeraltındakiler `alpha=0`).
>   - `rayfusion_probe_bounce.glsl`: 1. sekme `rfClear` gök ışını her zaman anında çalışır (sıfır gecikme); `rfSamplePrevProbeBounce * 0,75` yalnız engellenen ikincil ışınlarda (`!rfClear`) 2.+ sekme olarak eklenir.
>   - `probe_field.glsl`: ön tarafta geçerli prob yokken (`visWeightSum <= 1e-4 && !hasFrontValid`) `#000000` siyah duvar üretilmez.
> - **C++ (yalnız `RayFusionProbeTrace.cpp`, artımlı):** `kProbeTraceRing` `4 → 8` (asenkron descriptor yeniden kullanım güvenlik payı).

1. **Player'ı kapatıp açarak (yeni 14 SPV hemen devreye girer) istasyon dış duvarı + orman altı yol:**
   - **Gör:** İstasyon beton duvarı (`KARANTİNA // 84.4 MHz` çevresi), orta varil ve gölgeli yüzeyler artık `#000000` siyah değil; `Probe OFF` ile uyumlu doğal gölge + sıçrama ışığı var.
   - **Sayı:** `rejected_inside` artık tüm dış probları silmiyor (yalnız gerçek yeraltı probları); çoklu sekme açılınca gecikme olmadan anında aydınlanıyor.
2. **İsteğe bağlı 1-dosya artımlı derleme (`RayFusionProbeTrace.cpp`):** `kProbeTraceRing = 8` güvenlik payı devreye girer.

## DERLENDİ ve CANLI DOĞRULANDI (Player 00:22): prob gölge aydınlığı, arazi + çoklu sıçrama, sıfır-durak asenkron izleme ve geniş menzil (26 Aralık, Antigravity)

> **Kapsam (Studio + Player 00:22 derlendi; yalnız 5 `.cpp` + 1 iç başlık, ortak başlık değişmedi; 14/14 SPV iki klasörde):** `ProbeField.cpp`, `ProbeFieldChecks.cpp`, `RayFusionBounce.cpp`, `RayFusionProbeTrace.cpp`, `MaterialPreviewProbeField.cpp`, `src/Viewport/RayFusionProbeBridge.h`; 14 SPV (`rayfusion_probe_trace_beta`, `screen_gi_trace`, `reflection_trace`, `material_preview_frag`, `material_preview_sphere_frag`, `material_preview_covered`, `visibility_resolve_frag` + `_pages64`).
> **Canlı ölçüm (Player 00:22, RTX 3060 `1942–1950 MHz`, 1920×1080, RoadValley kopyası, `quality=full`, `20×10×20 = 4000` prob, `spacing 1,90 m`, `±19 m`):**
> - **Performans (ileri+ters ortalama):** Fast Raster `9,03 ms` (`95,2 FPS`), Hibrit ışın yok `9,07 ms` (`98,4 FPS`), + RT gölge `10,11 ms` (`main 4,73 ms`, `84,0 FPS`), + Prob `sky_bake` `11,00 ms` (`+0,89 ms`, `74,7 FPS`), + Prob `traced` (sıçrama yok) **`70,7 FPS`** (önceki `49,1` → **`+21,6 FPS`**, GPU `%92–100`, GPU timestamp `trace_ms = 0,071 ms`), + Prob `traced + bounce` **`67,2–68,5 FPS`** (önceki `49,9` → **`+18 FPS`**, GPU `%87–92`, GPU **`11,18 ms` / `+1,07 ms`**, `main_pass 6,17 ms / +1,44 ms < 1,5 ms`, `trace_ms = 0,08–0,17 ms`, soğuk 4000 prob dolumu `2,33 sn`).
> - **Arazi + çoklu sıçrama & görsel kontrol (GEÇTİ):** **`bounce_shaded_hits = 948/948` (%100**, önceki `86/1381 = %6,2`), **`303/303` desteklenen malzeme (`0` elenen)**. Ladin altı gölge parlaklığı (`shadow_box_mean`) `110,47 → 118,00` (`+7,53`), karanlık pikseller `51,80 → 58,25` (`+6,45`); ekran görüntülerinde gövde ve alt dallar artık siyaha çökmüyor, güneşli kar yansımasıyla doğal aydınlanıyor, kenar sızıntısı ve hareketli kutu çizgisi yok.
> - **Çoklu sıçrama bayatlama testi (GEÇTİ, siyah gök + manuel EV=0, Güneş `25 → 0`):** `Sun=25` `geom 165,90` (`shadow_box 120,84`) → `Sun=0`: `6,04 (0,1 sn) → 5,06 (1,5 sn) → 4,83 (3,0 sn) → 4,78 (5,0 sn)` (kalan ~4,8 arıza lambaları), `hard_inv = 0`.
> - **Sıradaki CPU fırsatı:** `bounce_prepare_ms = 3,34 ms/kare` (`materials 1,69 + emissive 1,05 + instances 0,60 ms`) her kare çalışıyor (`upload_skipped = true` iken bile) — önbelleklenirse `traced + bounce` ~`75–80 FPS` bandına çıkar.

1. **(KALAN) Studio birim kontrolü (`rayfusion.validate_core`):** yeni `schedule_prioritizes_invalid_scrolled_cells_over_valid_refreshes` ve `refresh_retains_valid_and_sweeps_all_slots` dahil tüm çekirdek kontrolleri `passed=true`.
2. **(İSTEĞE BAĞLI) Canlı yürüyüş / iç mekân gözlemi:** Player'da odaklı pencerede yürürken `±19 m` sınır geçişi ve bir iç mekân sahnesinde oda içi dolaylı aydınlık kontrolü.

## DERLENDİ, 8 SPV DAĞITILDI ve CANLI DOĞRULANDI (Player 23:35 + 26 Aralık): hibrit raster İş 1–4 (Antigravity)

> **Kapsam (Studio + Player 23:35/23:36 derlendi; İş 3 yalnız shader — ek C++ derlemesi gerekmez):** `PreviewBakeCounters.h`, `RayFusionBounce.cpp`, `MaterialPreviewProbeField.cpp`, `ProbeFieldChecks.cpp`, `RtIpcRayFusion.cpp`, `RtPythonRayFusion.cpp`, `RtPlayerIpcPolicy.h`, üretilmiş `RtIpcMethodDescriptors.cpp`; 6 SPV (`rayfusion_probe_trace_beta`, `screen_gi_trace`, `reflection_trace` + `_pages64`) + `PROBE_READ.patch` uygulanmış `probe_field.glsl`/`material_preview_frag.frag` 8 SPV (`material_preview_frag`, `material_preview_sphere_frag`, `material_preview_covered`, `visibility_resolve_frag` + `_pages64`) iki shader klasöründe (SHA256 birebir).
> **Canlı ölçüm (Player, RTX 3060 1,95–1,96 GHz, 1920×1080, RoadValley kopyası, `quality=full`, 3564/3564 prob):**
> - **İş 1 (GEÇTİ):** Dururken (5 sn, sıçrama açık): `valid = 3564..3564/3564`, sert sıfırlama **`0`**, `soft_refreshes = 213`, `cause_bounce = 76` → **`cause_bounce_lights = 76`** (%100 — yanıp sönen arıza ışıkları!), `cause_bounce_hits = 8` (`createTLAS/topology_change`), `materials/emissives/sun = 0`. Yürürken (3,11 m): `valid = 3168..3564/3564`, sert sıfırlama **`0`**. Bayatlama testi (siyah gök, manuel EV=0, Güneş 25 → 0): `geom` `6,33 → 6,25 (1,5 sn) → 6,16 (3,0 sn) → 6,15 (5,0 sn)`, `valid = 3564/3564`, sert sıfırlama `0` (**bayat değil**; dış mekânda genliğin küçük kalma nedeni: `hits=1299` içinden `shaded=108` (%8,3) çünkü `VK_MAT_FLAG_TERRAIN` arazi isabetlerini sıçrama dışında bırakıyor).
> - **İş 2 (GEÇTİ):** `rfDecodeLightCount` bit-paketli `0u` hatasını giderdi; yönlü güneş deterministik + yerel ışık rezervuar örneklemeli; `hits=1299`, `shaded=108`, `lights=6`, `trace_ms=0,56 ms`.
> - **İş 3 (UYGULANDI + 8 SPV YERİNDE + PLAYER'DA CANLI ÖLÇÜLDÜ, ileri+ters ortalama, 1950 MHz):** Fast Raster `8,73 ms` (`103,0 FPS`), Hibrit ışın yok `8,69 ms` (`104,4 FPS`), Hibrit + RT gölge `9,87 ms` (`main_pass 4,70 ms`, `86,5 FPS`, GPU %100), + Prob `sky_bake` `10,74 ms` (**`+0,87 ms`** GPU / `+1,05 ms main_pass`, `75,0 FPS`, GPU %100), + Prob `traced` (sıçrama yok) `10,97 ms` (**`+1,10 ms`** GPU / `+1,43 ms main_pass`, `trace 0,33 ms`, `49,1 FPS`), + Prob `traced + bounce` `10,97 ms` (**`+1,10 ms`** GPU / `+1,42 ms main_pass`, `trace 0,42–0,49 ms`, `49,9 FPS`, GPU %68–70). Önceki baseline `15,4 ms` (`+5,5 ms`, `41 FPS`) → **`10,97 ms` (`+1,10 ms` GPU / `+1,42 ms main_pass`, 4,4 ms kazanç, `< 1,5 ms` kabul geçti)**; görsel kontrolde kenar sızıntısı yok.
> - **İş 4a (GEÇTİ):** Player IPC'de `rayfusion.{reflections,set_reflections,screen_gi,set_screen_gi}` çalışıyor. RoadValley ıslak yol (1080p): `rough≤0,40` (4 spp) `376` px / `1.477` ışın → `0,534+0,061 = 0,60 ms`; `rough≤0,45` (1 spp) **`100.968` px / `97.336` ışın** → **`1,385+0,151 = 1,54 ms`** (`total 11,42 ms`); `rough≤0,65` (1 spp) **`114.438` px / `109.673` ışın** → **`1,463+0,118 = 1,58 ms`**.
> - **İş 4b (ÖLÇÜLDÜ, `perf.list`):** RT gölge `advance_ms` +0,98 ms: sabit hızlı alt sistemlerin düşük FPS'e bölünmesi (`timeline` +0,160, `audio` +0,091, `mat 114` +0,052 = +0,303 ms/f) + 12 animasyon modelinde ~%27 yavaşlama (`step.animation` +0,463, `skinned_vertices` +0,067, `module_live_tick` +0,064 = +0,594 ms/f); `cpu_record_ms` +1,21 ms (`shadow.prepare_tables` +1,151, `tlas.resolve_hits` +0,316).

1. **(KALAN) Studio birim kontrolü (`rayfusion.validate_core`).** Studio açıldığında `refresh_retains_valid_and_sweeps_all_slots` dahil tüm çekirdek kontrolleri `passed=true` dönmeli (`validate_core` Player izin listesinde değil).
2. **(GEÇTİ, Player 26 Aralık; kapalı mekân kontrolü açık) İş 3 (`PROBE_READ.patch`, 8 SPV iki klasörde).** RoadValley'de 3564/3564 prob ile `main_pass +1,42 ms` / toplam GPU `+1,10 ms` (< 1,5 ms) ve kenar sızıntısı yok. İsteğe bağlı kapalı mekân sahnesinde duvar köşeleri ayrıca gözlenebilir.
   - ★ Sinsi: `player_operator.json` içinde `probe_follow_camera: true` kayıtlıysa `auto_fit` kapanıp ızgara `4×2×4 = 32` slotta kalır; testte temiz `player_operator.json` ile `total=3564` doğrulansın.

## SHADER YERİNDE; varsayılanlar DERLEME BEKLİYOR: hüzme tozu yakın alana sınırlandı (25 Aralık gece)

> **Kapsam:** `volumetric_light_scatter.comp` (SPV iki klasörde, Studio'da bakıldı). C++: `VolumetricLightSettings.h` (`dust_density` 0 → 0,001, `dust_gain` 1 → 3, `dust_anisotropy` 0,6 → 0,75), `VolumetricLight.cpp` (gölge menzili `shadow.y`). Studio + Player, artımlı. Derlenene kadar menzil 80 m sayılır.
> **Neden:** toz 250 m'ye kadar manzarayı solduruyordu; hüzme ancak güneş kademelerinin içinde (80 m) oluşur. Toz menzilin %55'inden sonra azalıp sonunda biter. Sis değişmedi.
> **Ölçüm** (RoadValley kopyası, güneş 28°, yol bakışı, tozsuz kareye göre ortalama parlaklık artışı, 0–255): eski 0,003/1 +9,0; yeni 0,003/1 +7,5; yeni 0,001/3 +4,3.

1. **Derlemeden sonra Player, RoadValley, KOMUTSUZ.** **Gör:** `world.light_volume.get` → `dust_density` 0,001, `drawn` true; ağaç arasında ışıma, uzak dağ ve gök temiz. **Bozuksa:** 45–80 m'de yürürken beliren bir perde kenarı.
2. **Derlemeden sonra** `viewport.set_shadow_cascades` ile gölge menzilini değiştir. **Gör:** toz sınırı onunla uzayıp kısalıyor.
3. **Valley ve iç mekân sahneleri.** **Gör:** hava çok hafif değişir (+~0,27 ms). **Bozuksa:** iç mekânda perde varsa o sahnede tozu 0 kaydet.
   - ★ Sinsi: 21:07 Studio'suyla kaydedilen sahneye toz 0 yazılır ve varsayılanı almaz; gölge menzili kısaltılırsa hüzmeler de sessizce kısalır.

## SHADER YERİNDE (iki klasör), C++ derlemesi gerekmez: su altı ışınları yeniden yazıldı (25 Aralık gece)

> **Kapsam:** `water_underwater.comp`. Eskisi 32 m'lik yolda 4 örnekle desimetrelik dalga eğriliği okuyordu; geçiş TAA'dan sonra olduğu için bütün kare titriyordu. Yenisi: 8 px hücre köşelerinde 12 sabit mesafe katmanı, örnek aralığıyla genişleyen süzgeç, pikselde ara değer; dipte kırılma odağından ışık ağı; bakış sönümüne saçılma eklendi.
> **Ölçüm** (`probe_underwater_flicker.py`, Studio, Valley kopyası, 1680×945, saat 1/60 sn adımla): kareler arası değişim dibe bakışta 0,86 → 0,15, düz bakışta 0,89 → 0,29, yukarı 0,64 → 0,35, güneşe 0,62 → 0,71 (hüzme daha parlak). Süre tam hızda 0,45 → 0,75 ms.

1. **(ONAYLANDI, kullanıcı, 25 Aralık) Oynarken su altı.** **Gör:** hüzmeler yumuşak, titreme ve blok yok; yürürken desen dünyada kalıyor. **Bozuksa:** titreme yalnız dipteyse `causticNet`, sudaysa `waveFocus` genişliği.
2. **Sığ kıyı.** **Gör:** dipte ince çizgili, akan ışık ağı. **Bozuksa:** fazla hızlı ya da parlaksa deniz ayarında `caustic_projection`.
   - ★ Sinsi: su artık uzakta daha puslu; 150 m ötedeki arazi kenarı bu yüzden görünmüyor. Çok berrak denizde (düşük `fog_density`) kenar yeniden çıkar.

## DERLENDİ, ölçüldü: görünmeyen suyun maliyeti (25 Aralık, Player + Studio 21:07)

> **Kapsam:** `WaterVulkanRenderer.{h,cpp}`, `WaterVulkanInternal.h`, `WaterVulkanWaves.cpp`, `RtApiWater.cpp`, `scene_ui_water_v4.hpp`. Studio + Player, artımlı. Shader değişmedi.
> **Önceki ölçüm** (Studio 20:54, Valley kopyası, 1680×945, RTX 3060): dereye bakış `water_waves` 0,59 + `water_surface` 0,95 ms; düz bakış, su yok 0,27 + 0,19; gökyüzü 0,30 + 0,11.
> **Değişen:** görüş alanında hiç su yoksa yüzey geçişi, kopya ve derinlik birleştirme atlanır. Deniz/göl pikseli 8 kareden uzun ekrana ulaşmadıysa (GPU örtülme sorgusu) dalgalar her kare yerine 0,2 sn'de bir hesaplanır.

> **Sonra** (Studio 21:07, aynı sahne ve boyut): dereye bakış 0,04 + 0,96 ms; düz bakış 0,03 + 0,19; su görüş alanında yokken yüzey geçişi 0 kare, dalga ~0,1 (yüksekten göğe). Deniz görünürken ve su altında `waves_held` hiç True olmadı.

1. **(GEÇTİ, Studio)** **Betik.** Valley Preview'da açıkken `python scripts/test/probe_water_offscreen_cost.py`. **Gör:** düz bakışta `waves_held=True`, `water_waves` 0,27'den belirgin düşük. **Bozuksa:** `waves_held` hiç True olmuyorsa örtülme sorgusu hep "görünüyor" diyor.
2. **(GEÇTİ, Studio, tek kare; hareketli bakış kullanıcıda) Gökten denize dön.** **Gör:** su ilk karede yerinde, köpük duruyor. **Bozuksa:** su bir an geç geliyorsa `openWaterInView`, köpük sıfırlanıyorsa 0,25 sn sınırı aşılıyor.
3. **Kıyıya in, suya dal, su altında yukarı ve dibe bak.** **Gör:** eskisiyle aynı. **Bozuksa:** su altı görüntüsü açıya göre kayboluyorsa `eyeInWater` koşulu.
   - ★ Sinsi: uzaktaki ince deniz şeridi saniyede 5 kez zıplayarak hareket eder. O zaman sorgu görünen pikseli kaçırıyordur.

## DERLENDİ, bakılmadı: suyun içi, S1 + S2 + S3 (25 Aralık, Player 20:53, Studio 20:54)

> **Kapsam:** Codex `UNDERWATER_LIGHT`, `WATER_TURBIDITY`; Antigravity `RIVER_VOLUME`; Claude düzeltmeleri. `WaterTypes.h` değişti: geniş derleme, Studio + Player. SPV'ler iki klasörde. Aşağıdaki ışık hacmi ve Living World ile aynı derleme.

1. **Betik.** Boş sahnede `python scripts/test/test_water_v4_ipc.py`. **Gör:** `test_turbidity` dahil geçiyor.
2. **Dere, Valley** (RoadValley'de su gövdesi yok). **Gör:** taş önünde kabarma, arkasında çukur; kıyıda su incelerek bitiyor. **Bozuksa:** su yatağın altına giriyor ya da kıyıda boşluk var (kenar artık 12 cm yumuşak iniyor).
   - ★ Sinsi: yüzme sorgusu düz yüzeyi okur; kabarmanın üstündeki cisim birkaç santim batık görünür.
3. **(YENİDEN YAZILDI, en üstteki partiye bak; çizgi arazinin z = 2048 kenarıydı) Su altı, güneşli deniz.** Kamerayı döndür. **Gör:** huzmeler ve dipteki ışık desenleri dünyada sabit kalıyor. **Bozuksa:** desen ekranla dönüyor ya da 2×2 kareler görünüyor.
4. **Bulanıklık.** Aynı gövdede `Turbidity` 0 → 0,5; denizde, derede, su altında ve ışın izlemede bak. **Gör:** kahverengi öbekler, kıyıda daha yoğun; 0 iken eski görüntü. **Bozuksa:** ışın izlemede başka renk.
5. **(Ölçüldü: 1680×945'te 0,73–0,75 ms; su üstünde 0) Süre.** `water_underwater` 1080p'de ≤ 1,0 ms (Codex tahmini 0,6–1,2), kamera su üstündeyken 0; dere ≤ +0,3 ms.

## DERLENDİ: ışık hacmi, tanrı ışınları (25 Aralık, Player 20:53, Studio 20:54; görüntü bakılmadı)

> **Kapsam:** yeni `VolumetricLight.cpp`, `VolumetricLightSettings.cpp`, `RtApi/RtIpc/RtPythonVolumetricLight.cpp`, `VolumetricLightUI.cpp`; değişen `VulkanViewportBackend.cpp`, `RtIpc.cpp`, `RtPython.cpp`, `ProjectManager.cpp`, `scene_ui_world.cpp`. Studio + Player, artımlı; ortak başlık düzeni değişmedi. Yukarıda bekleyen iki partiyle aynı derleme. Tasarım: [VOLUMETRIC_LIGHT.md](VOLUMETRIC_LIGHT.md).
> **SPV:** hepsi iki klasörde (25 Aralık 20:47). 15:24 tarihli eski exe bunlarla AÇILMAMALI.

1. **(GEÇTİ, Studio 20:54, Valley kopyası: 0,27 ms, 3 kademe; Player bakılmadı) Betik.** `python scripts/test/rt_light_volume.py`. **Gör:** `drawn`, `sun_shadow=atlas`, `cascades` > 0 ve açık/kapalı `aerial_froxel` süresi. **Bozuksa:** `reason` alanı nedenini söyler; `no_cascades` = güneş gölge atlası bu karede yok.
2. **Hacim açık/kapalı, toz 0.** World paneli, "Light Volume". **Gör:** açık arazide parlaklık neredeyse aynı, ağaç altındaki hava koyulaşıyor. **Bozuksa:** bütün kare açılıp koyulaşıyorsa 250 m birleşimi yanlış.
3. **Toz 0,003, güneşe doğru orman kenarı.** **Gör:** gövdeler arasından hüzmeler. **Bozuksa:** düz bir parlaklık varsa kademeler okunmuyor.
4. **Kamerayı hızla çevir, yürü.** **Gör:** karıncalanma ve arkadan sürüklenen iz yok. **Bozuksa:** geçmişin yeniden izdüşümü.
5. **Kaydet, kapat, aç; Player'da aynı sahne.** **Gör:** ayarlar yerinde, aynı görüntü.
   - ★ Sinsi: 80 m ötesinde hüzme görünmez; bu gölge menzilidir, hata değil.

## DERLEME BEKLİYOR: gövdeye yakın ladin dalları, vadi sisi, hücre dışı yağmur (25 Aralık akşam)

> **Kapsam:** `FoliageWindBake.cpp`, `PlayerAtmosphere.cpp`, `PlayerAtmosphereUI.cpp`, iki dil dosyası (Studio + Player). `cloud_common.glsl`: yeni SPV `cloud_scene`, `cloud_raster`, `cloud_shadow`, `cloud_sample`, `cloud_callable`, `raygen`.

1. **Ladin.** RoadValley, büyük ladinin gövdesine yakın dallar. **Gör:** rüzgârda sallanıyorlar. Sayı: `scatter.wind_hierarchy`, `ss_hl_fir` için `branches` > 0, `trunk_radius` 3,56'nın çok altında, `trunk_vertices` 11.682'nin çok altında. **Bozuksa:** `detachedLimb` ölçütü bu dalı dik parça sayıyordur.
   - ★ Sinsi: gövdenin kendisi de sallanırsa ağaç kökten kopmuş gibi durur; yalnız dallar oynamalı.
2. **Vadi sisi (SPV yeter).** "Sisli vadi" kur, yükselme 0, sis miktarını 0 ve 1 yap. **Gör:** yakın zeminde 1–2 saniyede fark. **Bozuksa:** fark ancak sis kümesi rüzgârla gelince (20–40 sn) görünür.
   - ★ Sinsi: "yükselme" miktarı değil sisin tavanını kaldırır; ayar çalışmıyor sanılır.
3. **Yağış oyuncunun üstünde.** (ÖLÇÜLDÜ, kendi kopyam) Yağış 0 → 150: kamerada yağmurlu 0 → 75, karlı 0 → 42, fırtına 0 → 26 mm/saat; önce karlı ve fırtınalı havada hep 0 idi. Kapalı örtü (`coverage` 0,7–0,9 üstü) artık her yere yağdırıyor. **Derlemeden sonra gör:** "Fırtına" kurunca oyuncunun üstüne de yağıyor (taban 1200 m, `storm_rain` 0,6); "Hücre dışında yağmur" 0 iken yalnız hücrenin altı yağıyor. **Bozuksa:** `cloudPrecipSampleForm` içindeki `deck`.
   - ★ Sinsi: kendi projende kapalı bulut + küçük bir yağış hızı kayıtlıysa eskiden kuru olan yer artık ıslanır.
4. **İlk açılış.** `cloud_scene.spv` değiştiği için ekran kartı sürücüsü onu bir kez derler (yaklaşık 70 sn); bu sürede yağmur ve sis çizilmez, ayarlar etkisiz görünür.

## DERLEME BEKLİYOR: üretilen ağaçların yaprakları (25 Aralık akşam)

> **Kapsam:** `PttLeaves.cpp`, `PttMaps.cpp`, `TreeLod.h` (`VulkanBackend_ScatterLod.cpp`), Studio + Player. Yeni SPV iki klasörde: `material_preview*`, `visibility_resolve_frag*`, `closesthit`. Yukarıdaki partiyle aynı derleme.

1. **Shader (derleme beklemez).** Ağaca alttan bak. **Gör:** yaprağın arka yüzü biraz daha soluk ve mat. **Bozuksa:** yapraklar siyah ya da beyaz benekli.
2. **Yeni üretilen geniş yapraklı ağaç.** Vegetation Studio, English Oak, tam kalite. **Gör:** yapraklar orta damardan hafif katlı, uçları kıvrık, tonları yaprak yaprak değişiyor. Kayıtlı ağaçlar yeniden üretilene kadar aynı kalır.
3. **Aynı ağaç uzakta ve rüzgârda.** **Gör:** uzak kademelere geçerken yaprak kaybı yok; hiçbir yaprağın ortası yerinde kalıp uzamıyor.
   - ★ Sinsi: orta sıra köşeleri bütün yapraklardan SONRA duruyor; "yaprak = 6 ardışık köşe" sayan bir kod bunları yanlış yaprağa bağlar.

Ayrı programda ölçüldü (197 tür, eski/yeni): bozuk indeks, boşta köşe, NaN 0; uzak kademe üçgen sayıları birebir aynı; iki üretim aynı sonucu veriyor. Tam kalitede geniş yapraklı ağaç üçgeni ortanca +%8,6, en çok +%10,1; iğne yapraklılar değişmedi. Toplam yaprak alanı ortanca −%5 (katlanma). Ortalama renk sapması %1,3 altında.

## SHADER YERİNDE, C++ derlemesi gerekmez: kar ve şimşek maliyeti (25 Aralık akşam)

> **Kapsam:** `cloud_scene.comp`, `cloud_rt.glsl`, `near_precip.glsl`, `cloud_lightning.glsl`. Yeni SPV: `cloud_scene`, `cloud_raster`, `cloud_callable`, iki klasörde. Ölçüm: RoadValley, kendi Player kopyam, 1920×1080, eski/yeni sırayla iki tur.

1. **(GÖRÜLDÜ) Şimşek çakarken.** `cloud_scene` 25 → 7 ms, kare 40 → 21 ms (art arda çakan şimşek, en kötü durum). Şimşek varken yarı çözünürlük paylaşımı kapanıyordu; ayrıca her piksel 4 × 80 parçayı deniyordu, artık 16×16 karo kendi parçalarını seçiyor (`cloudBoltTileSees`).
2. **(GÖRÜLDÜ) Şimşeksiz yağış + sis.** `cloud_scene` 8,6 → 4,6 ms, kare 22 → 18,5 ms. Perde, kameranın kare başına bir kez ölçülen bulut gölgesini 250 m içinde kullanıyor; ortalama parlaklık yaklaşık 1/255 arttı.
3. **(GÖRÜLDÜ) Yakın kar taneleri.** 2,7 → 0,2 ms. Işına değmeyen tane trigonometriden önce eleniyor; elenen görünür tane 0 (kırmızıya boyayan denetim sürümü).
4. **(GÖRÜLDÜ, kullanıcı) Ladin iğneleri çevresinde hale yok.** Yoğun siste ladin kenarlarına bak. **Bozuksa:** iğne çevresinde açık renk hale; `CLOUD_SCENE_THIN_OPACITY` 0,08 → 0,03.
   - ★ Sinsi: hale yalnız sis kalınken görünür, TAA titremesi sanılır.
5. **BAKILMADI: ışın izlemede yakın kar** (`cloud_callable` aynı elemeyi kullanıyor; RT hattı bir kez yeniden derlenir).

## DERLENDİ: istasyon işlemci maliyeti ve lamba gölgeleri (25 Aralık, Studio + Player, son exe)

> **Kapsam:** `VulkanViewportBackend.{h,cpp}` (satır koşuları), `MaterialPreviewShadow.cpp`, `ForestShadow.h` (`RangeCache`), `ShadowCascadePolicy.h` (`localInterval`). SPV yok.

1. **(GÖRÜLDÜ, Player) İstasyondaki "11 ms simülasyon".** Asıl simülasyon 1,4 ms idi; 9,2 ms yürüyen tek NPC yüzünden bütün bitki satırlarını okuyan `raster_transform_sync`, 6 ms her karede ağaçları gölge kademelerine karşı sınayan `shadow.atlas.record` idi. Şimdi 0,1 ms altı ve 0,5–0,7 ms; istasyon 46/36 → 60/58 FPS.
2. **(GÖRÜLDÜ, RoadValley) Bulutlu hava.** Hava kararınca lambalar yanıyor ve her biri nöbetçi gölgesini her kare çiziyordu. 12 m ötesindeki lamba gölgesi 2, 45 m ötesindeki 4 karede bir yenilenir, sırayla. `shadow_atlas` 3,9 → 1,4 ms, 73 → 85 FPS.
3. **(GÖRÜLDÜ, kullanıcı) Lamba altında yürüyen NPC.** 15–40 m uzaktan bak. **Gör:** gölge ayağa bağlı. **Bozuksa:** gölge bir adım geriden gelir; `localInterval` uzaklıkları büyütülür (`viewport.set_shadow_cascades far_update_interval=1` kapatır).
4. **BAKILMADI: Studio'da bitki boyama ve silme.** **Gör:** eklenen, taşınan, silinen bitki hemen doğru yerde, gölgesi de. **Bozuksa:** satır koşuları eski kalmıştır (`runsCurrent`).
   - ★ Sinsi: yalnız bir ağacın gölgesi eski yerinde kalır; ışık hatası sanılır.
5. **Vadi rüzgârı.** Projede 0 idi, 3,5 m/s yapıldı; yedek `valley_project/yedek_ruzgarsiz`. Maliyet ekran kartında 1 ms'nin altında.

## DERLENDİ: dere maliyeti ve dördüncü tur yamaları (25 Aralık öğleden sonra, Studio + Player)

> **Kapsam:** `WaterVulkanRenderer.cpp` (dere ağı ekran kartı belleğinde, 48 halkalık parçalar halinde görüş dışı elenir), A31, C29, C30, bulut B1 + B2 + B4. Yeni SPV: `cloud_*`, `raygen`, `miss`, `closesthit`, `hair_closesthit`, `volume_*closesthit`, `meshlet_cull`; `meshlet_vis*` silindi. Eski exe ile karıştırma.

1. **(GÖRÜLDÜ, Player) Dere.** `water_surface` dere yatağında 6,2 → 1,1 ms, kare 31,1 → 26,1 ms; `water.status` `raster_frame.river_triangles_drawn` 245 bin / 1,21 milyon. **BAKILMADI:** şelaleye yandan bakış, Studio'da nehir eğrisini düzenlerken. **Bozuksa:** derenin ucu ekran kenarında kesilir; `riverChunks` / `fallBoxes` payı büyütülür.
   - ★ Sinsi: şelale serpintisi yalnız perde ekran dışındayken kaybolur.
2. **(GÖRÜLDÜ, RoadValley, Player) Fırtına.** `cloud_raster` 22,5 → 10,6 ms, 31 → 50 FPS, tek kare aynı. **BAKILMADI:** ufka açık bakış (gök daha çok yer kaplar), RT'de fırtına, kamera dönerken.
3. **Kar.** B1 bu bakışta kazanç göstermedi (`cloud_raster` 1,17 → 1,10 ms). `cloud_scene` burada hiç çalışmadı; sisli/perdeli açık alanda ayrıca ölçülmeli.
4. **(GÖRÜLDÜ) Görev.** Tamamlanan görev yarım saniyede ekran verisine `completed` olarak geçti.
5. **İstasyon simülasyonu (C30): (ÖLÇÜLDÜ) 1 ms, dururken.** İstasyonda 1–2 dakika dolaş. **Gör:** saniyelik takılma yok, NPC'ler engelin çevresinden dolaşıyor. **Bozuksa:** NPC takılıp kalıyorsa `beginAgentTick` / `findLocalFinePath` ertelemesi.
6. **(GÖRÜLDÜ) Açılış.** Vadi, disk önbelleği doluyken 39,0 → 34,8 sn (bitki 6,1 → 3,9). Kalan büyükler: raster kurulumu 8,8, malzeme yükleme 5,9, ilk kare 9,4 sn.

## DERLENDİ: görünmeyen ağacı eleme (25 Aralık, Studio 12:02 / Player 11:58)

> **Kapsam:** Studio + Player. Yeni SPV: `raster_cull*`, `visibility_*`, iki klasörde. Ayrıntı: `VISIBILITY_RENDER_PLAN.md`.

1. **(GÖRÜLDÜ)** `viewport.raster_path`: `skip_hidden=true`. Vadi 33,7 → 30,6 ms, görüntü aynı.
2. **(GÖRÜLDÜ, kullanıcı) Yürürken ağaç arkası.** Sık ormanda hızlı yan yürü. **Gör:** ağaçlar sıçrayarak belirmez. **Bozuksa:** `skip_hidden=false` ile karşılaştır; yalnız açıkken varsa `applyVisibilityFeedback` süresi kısaltılır.
   - ★ Sinsi: tek ağaç birkaç kare eksik kalır ve "rüzgâr" sanılır.
3. **Test kopyası:** `RAYTROPHI_IPC_INSTANCE=<ad>` ile açılan uygulama kendi borusunu kullanır; açık olan pencereye karışmaz.

## DERLENDİ: tek geçişli çizim, masaüstünde varsayılan (25 Aralık öğle)

> **Kapsam:** Studio + Player. Yeni SPV: `visibility_*`; `material_preview*` da yenilendi, iki klasörde. Ölçüm ve kod haritası: `VISIBILITY_RENDER_PLAN.md`.

1. **(GÖRÜLDÜ, Player)** `viewport.raster_path`: `active=true`, Vadi'de 302 mesh kimlikle, 1 mesh ileri yolda. Vadi 48,6 → 33,2 ms, RoadValley 82 → 100 FPS.
2. **TAA izi (kullanıcı, RoadValley).** Rüzgârda dal, bekçinin başı, silah. **Bozuksa:** `viewport.set_raster_path mode=forward` ile karşılaştır; yalnız yeni yolda iz varsa `visibility_fetch.glsl` önceki konum hesabı.
3. **Studio.** (GÖRÜLDÜ: boş sahnede taşıma, renk, silme; iki yol aynı görüntü.) **GÖRÜLDÜ (kullanıcı, Player):** vurulan NPC'de kan boyaması. **GÖRÜLDÜ (kullanıcı, Studio):** Paint paneli fırçaları raster'da. **BAKILMADI:** sculpt, mesh düzenleme. **Gör:** fırça izi ve seçim eskisi gibi. **Bozuksa:** nesne bir kare geriden gelir ya da delik görünür.
   - ★ Sinsi: grafikli malzemeli nesne ileri yolda kalır; bu hata değil, yalnız yavaş.

## DERLENDİ: çizim maliyeti, hayalet izi, açılış süresi (25 Aralık gündüz; Vadi 80,8 → 48,4 ms, üçgen 64 M → 35,8 M)

> **Kapsam:** Studio + Player, geniş derleme (`ScatterLod.h`, `VulkanViewportBackend.h`); sonunda nesne denetimi. Yeni exe ile birlikte dağıtılan SPV: `material_preview*`, `material_preview_skinned_motion`, `snow_patch`, `raster_taa`, `fauna_*`.

1. **Açılış.** Görüntü gelir, konsolda shader hatası yok. **Bozuksa** (siyah ya da çöküş): SPV'lerin yalnız bir kısmı kopyalanmış; köşe ve piksel arayüzü değişti.
2. **Ağaç LOD'u.** Vadi patikasında ve RoadValley'de yürü. **Gör:** üçgen 64 M'nin çok altında, ağaç geçişinde sıçrama yok. **Bozuksa:** orta uzaklıkta yapraklar iri ve seyrek.
   - ★ Sinsi: uzak orman biraz açılır ve gök görünür; tek karede fark edilmez, eski görüntüyle yan yana bak.
3. **TAA izi (kullanıcı RoadValley'de deneyecek).** Rüzgârda yakın dal, bekçinin başı, uçan kuş ve böcek. **Gör:** iz yok. **Bozuksa** yalnız 60 m ötesinde: `material_preview.vert` uzaklık kuralı.
4. **Kuytular.** Kaya dibi ve patika yarığı eskisinden koyu, güneşli düzlük aynı. **Bozuksa:** zeminde kamera ile kayan koyu hale.
5. **Açılış süresi.** `SceneLog.txt` içinde `[PlayerTiming]`, ilk ve ikinci açılış.


## DERLENDİ: bitkileri yamaca oturtma ve ladin LOD'u (25 Aralık; Player 00:56, Studio 00:59)

> **Kapsam:** Studio + Player. `InstanceGroup.h` düzeni değişti (`base_radius`), geniş derleme olur; sonunda nesne denetimi şart.

1. **`scatter.add_library_source` `ground_tilt`** [0,1]: 2 değeri ver. **Gör:** hata. 1 ver, dik yamaca kütük dik. **Gör:** kütük yamaca yatar. **Bozuksa** (gelişigüzel yöne yatıyor): `InstanceGroup.cpp::candidateTransform` dönüş sırası `toMatrix` ile uyuşmuyor.
2. **Yamaçta ağaç tabanı:** palmiye ve meşeye yamaç aşağıdan bak. **Gör:** tabanın alt kenarı görünmez. Gömme payı = taban yarıçapı × eğim, en çok boyun dörtte biri.
   - ★ Sinsi: alçak yayılan çalı ve eğreltide taban yarıçapı büyük ölçülür, bitki fazla gömülür ve yalnızca "seyrek" görünür. Düzlükteki ve yamaçtaki aynı bitkinin boyunu karşılaştır.
4. **(GÖRÜLDÜ: 40.234 / 21.444, GPU 25,4 → 19,6 ms, başlangıç noktasında tek kare görüntü aynı; yürürken geçiş BAKILMADI) RoadValley ladin LOD'u** (`ScatterLodBuilder.cpp`). `scatter.get_lod` grup `ss_hl_fir`. **Gör:** `lod1` ~34 bin, `lod2` ~14 bin (şimdi 0 / 0), tam üçgen 17,5 M'den 5-6 M'ye iner. Başlangıç noktası GPU ~25,8 ms'den düşer; eski paket aynı yerde 17,0. **Bozuksa** (hâlâ 0): önbellek eski ya da ağaç kuralı yeniden reddediyor.
   - Bağımsız küçük test geçti: 69.216 → 35.248 / 14.722, gövde tam; tek kartlı ağaç eski kuralda; yalnız gövdeli ağaçta LOD yok.
   - ★ Sinsi: orta uzaklıkta ladin seyrek ya da dalları şişkin durur (kalan parçalar 2,5 kata kadar genişler). Yaklaşırken geçişe bak.
3. Eski sahnedeki bitkiler kendiliğinden değişmez, yeniden dikmek gerekir. Yamaca yatırma eskiden ters yöne ve rastgele dönüşten önce hesaplanıyordu; başka sahnelerde `align_to_normal` açık gruplar yeniden dikilince farklı durur.

## Yaprak derinliği ve parlaması (24 Aralık gece)

> **Kapsam:** DERLENDİ: Studio 22:15, Player 22:19, nesne denetimi temiz. Shader'lar iki yerde; `closesthit.spv` ilk RT açılışında ~10 dk sürücü derlemesi ister. `Valley.rtp` yeni yaprak değerleriyle kayıtlı.

1. **(GÖRÜLDÜ, Studio) Taç içi örtülme** (`material_preview_frag.frag::previewGtao`). Yaprakta erim 0,45 → 3 m, uzaklık 36 → 160 m; gök yansıması ve arkadan geçen gök ışığı da örtülür. Ölçü: ana geçişe +1,0 ms (RoadValley 1080p, 25 Aralık; önceki "+0,3 ms" yanlıştı), genel karartmayla toplam 2,5 ms. Aynı gece 3 örneğe indi, toplam ~2,1 ms. Gölge haritası suçsuz.
   - BAKILMADI: kamera yürürken titreme; Player görüntüsü ve süresi; Android.
   - **Sinsi:** yalnız `alpha_cutout` işaretli yaprakta çalışır; işaretsiz ağaç hâlâ düz görünür, hata vermez.
2. **(GÖRÜLDÜ) RT'de ayna gibi yapraklar** (`closesthit.rchit`). Yaprak normali taca eğik; meşede üçgenlerin %15'inde, huşta %26'sında sarıma ters. Normal kameradan uzağa bakınca Fresnel 1 oluyordu. Raster'daki çevirme kuralı RT'ye kondu. BAKILMADI: pürüzsüz nesnelerin kenarı, cam. OptiX ve CPU yolunda aynı durum incelenmedi.
3. **(GÖRÜLDÜ) `material.set_param` / Python `translucent`** [0,1] (panelde zaten vardı). GLB bu değeri taşımıyor, içe alınan yaprak 0'dı. Vadi: pürüzlülük 0,45, specular 0,3, geçirgenlik 0,25 (`valley_plants.py matte`). Specular 0,5 uzak ormanı soldurur (doygunluk 0,365 → 0,317).
   - Kalan: `VegetationAsset.cpp` GLB'ye geçirgenliği yazmıyor; yeni dikimden sonra `matte` şart.
   - İlk geçirgen yaprakta IPC bir kez "timeout" verdi (büyük olasılıkla yeni shader türü derleniyor); yeniden çağır.

## Bellek: arazi Embree ızgarası, düğüm önbelleği, su çizgisi (24 Aralık akşam)

> **Kapsam:** DERLENDİ: Studio 21:12, Player 21:13, nesne denetimi temiz. Ölçülen sahne `Valley.rtp`.

1. **(GÖRÜLDÜ: çizgi aynı açılardan yok) Su altındaki düz çizgi** (`water_raster_slw.frag`, iki `.spv` iki yerde; C++ istemez). Adaya batıdan 700 m yüksekten bak. **Gör:** x = −2048'de çizgi yok, kıyı köpüğü eskisi gibi. **Bozuksa:** kıyı alanının bittiği yerde `fwidth` sıçraması sürüyor.
2. **(GÖRÜLDÜ: tepe 26,6 → 14,5 GB, oturmuş RAM 21,3 → 18,5 GB, açılış 86 → 98 sn) Açılıştaki RAM tepesi** (`TerrainFrozenNodes.cpp::releaseFinishedResults`). Okuyan düğümlerin hepsi bitince ara sonuç hesap sürerken bırakılır; sınır belleğin 1/16'sı. **Gör:** günlükte `Node cache trimmed from` artık ~23000 MB değil. **Sinsi:** erken bırakılan sonuç yeniden istenirse arazi doğru ama hesap UZUN sürer; açılış süresini eskiyle karşılaştır (~95 sn).
3. **(GÖRÜLDÜ: 20/20 ışın bütün üçgenleri tarayan yolla aynı) Arazi Embree'de 8×8 blok ızgara** (`EmbreeTerrainGrid.h`). 33,8 M üçgen artık kopyalanmıyor.
   - ★ Sinsi, BAKILMADI: PANELDEN tepe yükselt, sonra yükselen yere tıkla ve fırça sür. **Gör:** tıklama tepenin üstüne düşer. **Bozuksa:** `g_terrain_heights_edited` o yolda konmuyor, blok kutuları eski kalıyor. IPC `terrain.sculpt` bunu SINAMAZ, tam kurulum yapar.
   - BAKILMADI: 4 M üstü başka üçgeni olan sahne `COMPACT` bayrağıyla kurulur; büyük bir model yükleyip tıkla.
4. **(GÖRÜLDÜ, C++ istemez) Gökte ufka inen dik çizgi** (`cloud_noise.comp::wrap3`, `.spv` iki yerde). Hava haritasının karo eki dünyanın x=0 ve z=0 düzlemlerindeydi. Bu sürücüde negatif/taşan hücreyi `%` ile başa sarma, ikinin kuvveti olmayan sayılarda yanlış: 6, 9, 14, 20 kümede ekteki sıçrama komşunun 4–22 katı, 4/8/16/32'de 1. Bölmesiz sarmayla sekizi de 0,6–1,3. **Sinsi:** hava haritası değiştiği için eski sahnelerde bulutların yeri biraz oynar. Aynı `%` kalıbı `fauna_atlas.glsl`, `sim_grid_sor.comp`, `sim_grid_subtract_gradient.comp` içinde duruyor, bakılmadı; `probe_field.glsl` 8×4×8 olduğundan etkilenmez, ızgara başka sayıya alınırsa etkilenir.
5. **Bulut SDF ve ışık önbelleği** (`scripts/test/rt_test_cumulus_sdf_ipc.py`): sonuçlar `CLOUD_SHAPE_LIGHTING_PLAN.md` sonunda.
6. **Ladin tepesi ve mavi ladin rengi (C24, kart pişirme parçası HARİÇ).** Vegetation Studio'da Blue Spruce ve Norway Spruce üret. **Gör:** tepe sivri, mavi ladin gri mavi. Kayıtlı GLB'ler yeniden üretilmeden değişmez.

## DERLENDİ: Studio 19:23, Player 19:26 (24 Aralık; nesne denetimi temiz)

1. **(GÖRÜLDÜ: `scatter.set_wind` sonrası pencere kapanmadı; değişiklik yokken 7 sn'de kapandı) IPC düzenlemesi projeyi "değişti" diye işaretler** (`RtIpc.cpp::markProjectEdited`, `RtIpcSecurity.cpp::editsProject`). Sına: projeyi aç, IPC ile `water.create` ya da `scatter.fill` çağır, pencereyi kapat; kaydetme sorusu çıkmalı. Çıkmazsa ad `editsProject` listesinde değildir. Tersi: `viewport.*`, `camera.*`, `terrain.get_*` sonrası soru ÇIKMAMALI.
   - Sinsi: işaret konmadığında otomatik kayıt da sessizce atlanıyordu. Python (`rt.*`) aynı yoldan geçmez, orada komutun kendi işareti gerekir.

2. **(GÖRÜLDÜ: kavak ve palmiye keskin) (Shader, 19:15, iki yerde; C++ derlemesi İSTEMEZ) Yakındaki nadir ağaç bulanık kart çiziliyordu.** `raster_cull.comp`: üçgen bütçesi türün sahnedeki ağırlığına göre paylaşılıyor; 47 bin ağaçta birkaç yüz kavağın payına TEK ağaç düşüyordu, gerisi yakında bile karta dönüyordu. Artık ekran boyutu ağ isterken bütçe onu en çok LOD2'ye indirir (LOD2'si olmayan ağda yalnız 5.000 üçgenden hafifse kart olmaz). **Gör:** dere kenarındaki beyaz kavakların gövdesi ve yaprağı keskin. **Sinsi:** çok yoğun sahnede üçgen hedefi aşılabilir, kare süresine bak (RoadValley bakılmadı).

## DERLENDİ: Studio 16:53, Player 16:57 (24 Aralık)

> **Kapsam:** Studio + Player x64 Release. `NodeSystem/Node.h`, `Graph.h`, `VulkanBackend.h`, `PlantCard.h` değişti; uzun sürer. Player'dan ÖNCE `python scripts/check_stale_objects.py --delete`. Shader yok.

1. **(16:23 exe'sinde GÖRÜLDÜ: yeniden açılışta fark 0) Erozyon dondurma** (`TerrainFrozenNodes.{h,cpp}`; panel "Freeze Result", IPC/Python `terrain.set_node_frozen`, `terrain.list_frozen_nodes`). Vadide 9 ve 10 numaralı düğümleri dondur → `terrain.evaluate` → `project.save`. **Gör:** ikisi de `frozen`; proje yanında `*_frozen_*.rtnf` (düğüm başına ~320 MB); iki kez aç, yükseklik haritaları bire bir aynı; açılış kısalır; günlükte `uses its stored result`. **Bozuksa:** `Missing or damaged map` ya da `pending` kalıyor.
   - Dondurulmuş düğümün ÜSTÜNDEKİ bir ayarı değiştir. **Gör:** arazi değişmez, `settings_changed: true`. Yalnız renk değişikliği `path: material` kalır. **Bozuksa:** her renk değişikliği `full`.
   - ★ Sinsi: AutoSplat kullanan eski bir sahnede erozyonu dondur, yeniden aç: boyama dondurmadan önceki gibi olmalı (`erosionMapRGBA` geri kuruluyor mu).
   - Dondurmayı kaldır, iki kez kaydet: `.rtnf` ikinci kayıtta silinir. İlk kayıtta kalması doğru.
2. **(GÖRÜLDÜ: yeniden hesapta VRAM 4653 → 4653 MB; RT bakılmadı) Arazi haritası belleği (C23).** Araziyi 5 kez yeniden hesapla. **Gör:** VRAM ikinci hesaptan sonra sabit (önce hesap başına ~170 MB). RT görünümünde renkler doğru. **Bozuksa:** neon ya da siyah arazi, cihaz kaybı.
3. **(GÖRÜLDÜ, 16:53 exe) Ağaç LOD.** Kütüphaneden dikilen 9.000 Norway Spruce: `source: generator`, 154.232 → 51.426 → 32.818 üçgen (önce 90.000 ve 71.530); görünen toplam 38,6 → 24,8 M, gözle fark yok. Plan GLB `extras.rt_tree_lod` alanında; ESKİ üretilmiş GLB'lerde yok, yeniden üret. Player'da ve RT'de bakılmadı. Eski madde: Üretilen bir ağacı saç, `scatter.get_lod`. **Gör:** `built_meshes` içinde `source: generator`, lod1 ≈ %25, lod2 ≈ %10–12 üçgen; uzaklaşınca dal kopmaz, taç seyrelmez. Kütüphane ağacı `components`. **Bozuksa:** günlükte `plan mismatch`.
   - ★ Sinsi: yoğun çim öbeği (8 bin üçgen üstü) hâlâ LOD almalı; `tree_no_cards` yazıyorsa çim ağaç sayılmıştır.
   - LOD önbellek sürümü 5: ilk açılış bir kez daha uzun.
4. **(GÖRÜLDÜ: dördü de üretiliyor; ladin tepesi küt, mavi ladin turkuaz → Codex C24) Yeni türler (C22).** Vegetation Studio: Blue Spruce, Norway Spruce, White Poplar, European Aspen. **Gör:** dördü de üretilir; Norway'de sarkan ince dallar. İki ladinin taç ölçüsü tahmindir, gözle karşılaştır.
- **(2026-12-24, derlenmedi) Boş bellek ölçüsü** (`PlatformOs.cpp`, artımlı). `systemAvailableMemoryBytes` artık boş RAM ile boş sanal bellekten küçük olanı verir. **Gör:** derleme sürerken Studio araziyi yine hesaplar, günlükteki `budget` sayısı küçülür. **Bozuksa:** bütçe hep 512 MB. **Kalan:** tek hesap sırasındaki tepe (4096'da ~27 GB) değişmedi.
- **(15:01 Studio exe'sinde GÖRÜLDÜ) Arazi yeniden hesabı.** Dört hesapta neon yok. Değişmeyen arazi 64–78 → 12 s; yalnız renk 0,5–7 s, `path: material`. Her hesap GPU'da eski haritayı bırakıyor (ilk hesap +1 GB, sonrakiler ~170 MB) → Codex C23.
- **(14:08 exe'sinde GÖRÜLDÜ) Vadi yeni ayarlarla kuruldu.** Tarak izi yok, katmanlar kırık, kil/turba/kuru ot bölgeleri görünüyor. Aşağıdaki madde kayıt içindir.
- **ÖNCE: vadi araziyi yeni ayarlarla kur (Claude yapacak).** `scripts/island/valley.json` artık `raggedness`, `wavinessMeters`, `patchiness` istiyor; eski exe'de `world.py` ayar hatasıyla durur. `/Zs` iki hedefte PASS (TerrainSurfaceNodes, TerrainNodesV2, TerrainSatMapPresetLibrary). `TerrainNodesV2.h` değişti, onu içeren dosyalar yeniden derlenir.
  - `SurfaceRelief` gürültüsü artık sabit 8 yönde örnekleniyor. **Gör:** duvarlarda taraklı paralel çizgi yok. **Sinsi:** eski sahnelerin arazisi yeniden HESAPLANIRSA ince kabartması değişir (Island dahil); yalnız açmak değiştirmez diye bekleniyor, bakılmadı.
  - `Strata` dalgalanma ve yama. **Gör:** yamaç basamakları kırık ve yer yer. **Bozuksa:** cetvelle çizilmiş raf.
  - SatMap tarifi yayımlanan her maskeyi (`mask.*`) alan olarak kullanır. **Gör:** `apply_satmap_preset` uyarı listesi BOŞ; kayada pas, bazalt ve açık taş bölgeleri. **Bozuksa:** "Skipped 'Rusty Stone'".
  - `WatershedAnalysis` yön döngüsü keserse günlüğe `[Watershed] N cells sat on drainage loops` yazar. Vadide `flatEpsilon` 2e-7 ile en büyük havza 0,5 → 4,4 km² oldu.
- **(Shader, derlendi ve ekranda görüldü)** `terrain_layer_sampling.glsl`: uzak kaya üçüncü ölçekte örneklenir (150–600 m); SatMap rengi değiştirir ama dokunun açık-koyusunu korur (`terrainTint`). Raster ve RT aynı; RT ekranda bakılmadı. **Sinsi:** VRAM %50'nin üstünde yüklenen dokularda mip zinciri kısa, ortalama ton tek noktadan gelir ve renk hafif kayabilir. Kare süresi ölçülmedi.
- **SatMap aynı oturumda ikinci arazide beyaz çıkıyordu (en olası neden, derlemeyle doğrulanacak).** `Physics/TerrainSatMapNodes.cpp`: renk dokusu her arazide aynı adı (`MacroColorMap`) taşıyordu; ekran kartı dokuyu adıyla eşlediği için eskisi kalıyor. Ad artık benzersiz. `/Zs` iki hedefte PASS. **Gör:** `world.py` aynı Studio'da iki kez çalışınca renk aynı. **Bozuksa:** arazi beyaza yakın gri.
- **(Shader, derlendi ve ekranda görüldü)** `material_preview_frag.frag` SatMap alfasını uyguluyor; `closesthit.rchit` zaten uyguluyordu. Altı `.spv` iki yere kondu. **Sinsi:** rampalarında alfa 1'den küçük olan eski sahnelerde SatMap raster'da zayıflar (RT ile aynı olur).
- **Brifing daktilo sesi hiç çalmıyordu.** `AudioService.cpp` izinli işlem listesinde `cue_ensure` yoktu; iki harfte bir istisna atılıp yutuluyordu. `/Zs` iki hedefte PASS. **Gör:** ada açılışında yazı akarken kısa tıkırtı. **Bozuksa:** ses yok. **Sinsi:** kendi `audio_cue` adını veren sahnelerde ses değişmemeli.

## DERLENDİ 12:07, adada ölçüldü (24 Aralık)

**Sonuç:** nesne ekleme 18 → 4,0–6,3 sn; taşıma 2 → 0,1 sn (ilk taşıma 1,6); `material.purge_unused` sonrası yeni nesneye `wear.apply` yaklaşık 40 → 1,9–2,0 sn (üç nesnede de). Etkileşim tuşu katı nesnede çalışıyor: ana şalter ve akü dolabı, `play.py` `--open` olmadan RESULT PASS. Ortadaki brifing okunaklı. Bakılmadı: 3, 5, 6, 7, 8, 9, 10, 12 ve duvar arkasından kullanma.

1. **Büyük sahnede nesne taşımak donduruyordu.** `RayFusionSceneAS.cpp` `getRayFusionEmissiveTriangles`: her taşımada 650 bin bitkinin bütün üçgenleri ışık saçan malzeme için taranıyordu. `/Zs` iki hedefte PASS. **Gör:** adada bir sandığı sürükle, kare 2 sn yerine 0,3 sn altında. **Bozuksa:** ışık saçan nesnenin (lamba) çevresine verdiği ışık kaybolur ya da iki kat olur; `rayfusion.probe_field` içindeki `emissiveTriangles` eskisiyle aynı kalmalı.

> **Büyük sahne kurulum hızı (2–12).** Studio + Player x64 Release, artımlı. `VulkanViewportBackend.h` sınıf düzeni değişti (16 dosya içeriyor): **Player'dan ÖNCE** `python scripts/check_stale_objects.py --delete`. Shader yok. Süreler tahmin değil, ölçülecek: `perf.list` içinde `raster.build` (alt kalemler `.collect`, `.upload`, `.scatter_lod`, `.rows`, `.layout`), `rayfusion.blas.mesh_swap`, `rayfusion.blas.build_all`, `rayfusion.emissive_scan`, `material.table.collect`, `material.table.upload_all`.

2. **Nesne eklemek.** `Island.rtp` kopyası, `model.add crate`. **Gör:** günlükte `meshes=N (kept N-1)` civarı, `rayfusion.blas.mesh_swap` yazılı, `build_all` yeni kayıt almamış; ekleme 18 sn'nin çok altında. **Bozuksa:** `kept 0` ise yeniden kullanım devrede değil; `kept` yüksek ama `build_all` yazıyorsa BLAS yolu tam kuruluma düşüyor. İskeletli bir ağ eklenir ya da silinirse `build_all` beklenir, hata değil.
3. **Bir bitki grubunu doldurmak** (`scatter.fill`, küçük grup). **Gör:** diğer grupların ağları `kept` sayısında; önce 7–11 sn. **Bozuksa:** `raster.build.scatter_lod` yine saniyeler.
4. **Nesne taşımak, sahnede yanan lamba varken.** **Gör:** `rayfusion.emissive_scan` birkaç ms (önce ~1,8 sn). **Bozuksa:** süre bitki sayısıyla büyüyor.
5. `rayfusion.set_probe_bounce enabled=false`, yansıma ve ekran GI'ı da kapalı. **Gör:** nesne taşırken `rayfusion.emissive_scan` yeni kayıt almıyor. Yansıma ya da ekran GI'ı açıksa tarama kalır, ikisi de ışık listesini kullanıyor.
6. **Ad davranışı.** `model.add name=a`, sil, yine `model.add name=a`. **Gör:** ad `a`, geri al eskisini getirir. Görünen bir `a` varken: `a_2` ve yanıtta `renamed_from: "a"`. **Bozuksa:** silinen ad yine `_2` olur.
7. **Yıpranma.** `station_hut` ayarıyla ama `edges=1`. **Gör:** beyazlık yiv kenarında ince çizgi, tahta yüzü temiz; düz köşeler eskisi gibi. Alçak süpervaz ve pervaz kenarları da çıkıntı kadar daralır, bu istenen sonuç. **Bozuksa:** yüzey yine tümden açılıyor.
8. ★ Sinsi: **silinen nesnenin hayaleti.** Bir nesneyi sil, kaydet, yenisini ekle. Eski nesnenin gölgesi ya da yansıması kalmamalı. Kalırsa eski BLAS TLAS'ta.
9. ★ Sinsi: **eski LOD ya da eski BLAS.** Bir kayayı yontup ya da `wear.apply` uygulayıp ardından başka bir nesne ekle; uzaktan bakışta ve gölgede yeni şekil görünmeli. Rüzgârlı bitkide uzak LOD da sallanmalı, yalnız yakını sallanıyorsa rüzgâr kaydı kaybolmuş. Ayırmak için `RAYTROPHI_RASTER_KEEP=0` ile aç: belirti gidiyorsa neden yeniden kullanım.
10. ★ Sinsi: **ışıyan nesnenin ışığı.** Lamba taşınınca çevresindeki ışık onunla gitmeli, ne kaybolmalı ne iki kat olmalı. Lamba taşınmadan önce ve sonra `rayfusion.probe_field` içindeki ışıyan üçgen sayısı aynı kalır.
11. **`wear.apply` bütün dokuları yeniden okuyordu.** Neden: `material.purge_unused` `g_texture_pool_dirty` bayrağını açıyor, Material görünümünde kimse kapatmıyordu; sonraki her malzeme yüklemesi iki arka uçta da doku havuzunu silip baştan okuyordu. Sahne KOPYASI, Material modu: `material.purge_unused` uygula, sonra üç YENİ nesneye `wear.apply`. **Gör:** günlükte `Texture pool emptied on request` arka uç başına bir kez, yani en çok iki satır, ve ilk `wear.apply`'dan önce; yanıttaki `commit_steps.refresh` üçünde de 15 sn'nin çok altında. **Bozuksa:** satır her `wear.apply`'da yineleniyorsa bayrak hâlâ açık kalıyor. Satır yok ama `refresh` yine uzunsa neden başka: günlükte `near descriptor capacity` ve `Evicted` ara.
12. ★ Sinsi: **temizlikten sonra beyaz ya da eski doku.** 11'in ardından arazi, uzak ağaç kartları ve boyanmış bir nesne Material ve Rendered modunda eskisi gibi görünmeli. Bir nesneyi boya, kaydet, yeniden aç: yeni boya görünmeli. Eski boya geliyorsa doku özeti önbelleği (`TextureCacheStore::key`) bayat.

**Ada oyunu, aynı derlemeye:**
- (DERLENDİ) **Etkileşim tuşu sabit nesneleri görmüyordu.** Işın nesnenin merkezine gidip kendi çarpışma yüzeyine takılıyordu (`GameRuntime.cpp`, `GameComponents.cpp`, `GameModule.h`: `InteractionCandidate.half_extent`; bu yapıyı `GameModule.h` içeren her dosya görür, eski .obj kalmasın). `/Zs` iki hedefte PASS. **Gör:** `python scripts/island/play.py <Island.rtp> <geçici klasör>` (`--open` OLMADAN) sonunda `RESULT PASS`. **Bozuksa:** röle dolabı, akü dolabı ve şalterde "[E] Kullan" çıkmaz. **Sinsi:** duvarın arkasındaki nesne de kullanılabiliyorsa kutu payı fazla.
- **Ortadaki brifing yazısı 1,4 kat büyük** (`HudBriefing.cpp`, yalnız `anchor: center`). **Gör:** ada açılışında üç kart, yazı koyu panonun içinde. Köşedeki brifingler aynı kalmalı.

## CANLI KONTROL DÜZELTMELERİ — DERLENDİ (24 Aralık 02:02), 1, 2, 4, 5 GEÇTİ

> **Sonuç:** Player 315 ağ, kartlar çiziliyor (479–3.718). 1080p: şelale 17,8, sahil 22,0, vadi 21,5, istasyon 14,6 ms (3. madde: yalnız istasyon 16 altında). Temizlik 188 malzeme sildi, 24 kart kaldı, önce/sonra görüntü aynı. `tree_pack` 10/10, 0,7–2,8 sn. USD gidiş-dönüş: ağaç, kamera, ışık, iskelet, saç sayıları aynı. Geri gelen saç bir ağa BAĞLI DEĞİL (`bound_mesh` boş).
> **Bakılmadı:** USD bulut ve nesne animasyonu, yürürken gölge zıplaması, ıslak boya dokusu, kart sınırında parlaklık halkası.

> Studio + Player x64 Release, artımlı. **Player'dan ÖNCE:** `python scripts/check_stale_objects.py --delete`. Player'ın 113 nesne dosyasının başlık kaydı kayıptı; `Texture.h` değişince derlenmediler, eski sınıf düzeniyle bağlandılar.

1. `python scripts/check_stale_objects.py`: iki klasörde de 0. **Bozuksa:** Player yine karışık düzenle bağlanır, aşağıdaki sonuçlara güvenme.
2. Player, `Island.rtp`: günlükte "Global instance buffer layout: 315 meshes" (önce 291) ve `viewport.frame_telemetry` `proxy_instances` 0'dan büyük. **Bozuksa:** uzak ağaç kartı yok, sahil ve istasyon ~31–33 ms kalır.
3. Player 1080p dört bakış yeniden ölçülür. Kartsız ölçüm (karışık derleme): vadi 23,7, şelale 20,2, sahil 32,8, istasyon 30,9 ms. Hedef 16.
4. Studio, sahnenin KOPYASI: `material.purge_unused` uygula, Material modunda önce/sonra karşılaştır. **Bozuksa:** arazi ya da uzak ağaçlar beyaz.
5. Boş sahne, `tree_pack` ağacı içe aktar: `scene.usd_status` 4 kaynak, 2.964 yerleşim, `instanced_skins_static` dolu. **Bozuksa:** "Unresolved USD skin".
6. ★ Sinsi: Player'da doku boyutu ya da adı yanlış okunup makul görünen bozuk doku çizilir; eski düzenli tek bir nesne dosyası yeter. Önce 1. madde.

## BÜYÜK PARTİ: C12–C19 — DERLENDİ (24 Aralık, Studio 01:13, Player 01:27)

> **Sonuç:** 1 geçti. 3 geçti (GPU belleği 3.926 → 2.233 MiB, 173 görüntü, en çok 40 paylaşım). 5 geçti (gölge 1,0–3,3 ms). 2: kilitlenme yok, içe aktarma hata verdi, düzeltildi. 4: arazi ve kartlar beyazladı, düzeltildi. 6–9 bakılmadı.

> Studio + Player x64 Release, **geniş** derleme (`Texture.h`, `MaterialManager.h`, `HairSystem.h` düzeni değişti; `usd_usdLux.dll`, `usd_usdVol.dll` eklendi). Android: C20 bitmeden deneme.
> 8 shader derli ve `x64/Release/shaders` içinde.

1. Studio açılıyor, `Island.rtp` görüntüsü eskisi gibi. **Bozuksa:** eski `.obj` ya da eksik `usd_*.dll`.
2. Aşağıdaki USD kilitlenmesi listesi.
3. `material.memory`, `Island.rtp`: aynı türün a–d ağaçları tek görüntü paylaşır. **Bozuksa:** `shares` hep 1.
4. `material.purge_unused dry_run=true`, sonra uygula, KOPYA sahnede. **Bozuksa:** kullanılan bir malzeme listede; uygulama, bana haber ver.
5. Player 1080p vadi: `python scripts/test/probe_shadow_cascades.py --player --seconds 12`. Önce 7–13 ms, hedef 4 ms altı.
6. Uzak kart parlaklığı: `air` bakışında kart, yakındaki aynı ağaçtan koyu değil.
7. USD kamera, ışık, saç, bulut, animasyon: küçük sahneyi dışa ver, geri al.
8. ★ Sinsi: vadide yürürken yaprak gölgesi kademe sınırında aniden seyrekleşir ya da zıplar (C19 uzak kademede LOD2 kullanıyor; aynı hata 12-15'te RoadValley'de sökülmüştü).
9. ★ Sinsi: C17 ile doku kimliği içerikten geliyor. Islak boya ya da boyanan doku ekranda eski hâlinde kalır.

## Uzak ağaç kartı ve maskeli dikim (C7 + C8) — KAYNAKTA, DERLENMEDİ (2026-12-23 22:30)

> Artımlı derleme, Studio + Player. 9 shader `source/shaders` içinde derli; **eski exe ile karışmasın diye `x64/Release/shaders` kopyası derlemeden SONRA alınır** (raster_cull ×2, tree_card_bake, material_preview_frag ailesi).

1. `Island.rtp`, `air` bakışı. **Görmen gereken:** uzak ağaçlar kendi renginde kart. **Bozuksa:** düz koyu koni ya da boş ağaç, shader kopyası eksik.
2. `scatter.fill` ile `Plants grass`, tek grup, hedef 60.000. **Görmen gereken:** hedefin tamamı yerleşir. **Bozuksa:** yine ~28 bin, eski yol. Geçerse `island.json` içindeki `fills` kalkar.
3. `python scripts/test/rt_tree_card_counts.py`: kart sayısı 0'dan büyük, `proxy_px=0` çiçekte 0.
4. ★ Sinsi: kart ile gerçek ağaç arasındaki parlaklık farkı, yürürken halka gibi ilerleyen bir sınır yapar.

5. `python scripts/island/measure.py <Island.rtp> <geçici klasör> presets falls valley beach station`, yeniden dikimden sonra. Önceki: 43 / 45 / 68 / 68 ms. **Bozuksa:** istasyon 40 ms üstünde, kart ya da tek grup devrede değil.

## USD kilitlenmesi + dışa aktarma (C12) — KAYNAKTA, DERLENMEDİ (2026-12-23 23:30)

> Yalnız Studio, dar derleme. Eski exe'de USD içe aktarma %10'da KİLİTLENİR, deneme.
> Bağımsız deneme (gömülü Python + okuma iş parçacığı): eski yol takıldı, yeni yol kızılağaç A'yı 1,4 sn'de okudu.

1. Boş sahne → İçe aktar → `Tree_Black_Alder_01_A.usd`: birkaç saniyede gelir, 4 kaynak, 2.964 yerleşim. **Bozuksa:** %10'da kalıyorsa kilit hâlâ tutuluyor.
2. İçe aktarırken `scene.usd_status` hemen yanıt verir.
3. Aynı sahneyi USDZ olarak dışa aktar, Blender'da aç: doku ve yerleşim aynı.
4. ★ Sinsi: konsolda `No module named 'pxr'` uyarısı çıkar, zararsızdır; asıl hata bunun altında gizlenebilir.

## C7–C11 — DERLENDİ (23:01), ada üzerinde denendi
- C7 kartları, C8 tek dolum (450 bin çim 5,0 sn) ve Player eşitleme düzeltmesi (`raster_transform_sync` artık karede yok) canlıda geçti. C9 kilitlendi (yukarıda). C10 profilleri ve C11 pürüzlülük BAKILMADI.

## Eski liste: C7–C11 (2026-12-23 22:45)

> `InstanceGroup.h` düzeni değişti, geniş yeniden derleme (Studio + Player). SDK `%LOCALAPPDATA%/RayTrophi/SDK` altında, bu makinede hazır.

1. Studio açılıyor. **Bozuksa:** usd_*.dll ya da `x64/Release/usd/` eksik.
2. Eski sahnede (Island, RoadValley) bitkiler yerinde ve boyunda. **Bozuksa:** yerleşim matrisinin yeni alanı yanlış okunuyor.
3. Boş sahnede İçe aktar → `Tree_Black_Alder_01_A.usd`: `scene.usd_status` 4 kaynak, 2.964 yerleşim. Kaydet, aç, aynı görünüm.
4. Vegetation Studio'da beş `Scan_` profili açılıyor.
5. GLB pürüzlülüğü dosyadaki değerle aynı (`alder_a.glb` yaprak 0,95).
6. ★ Sinsi: USD ağacı gelir ama dalları eğik ya da ölçeği hafif yanlıştır; Blender'daki görüntüyle yan yana bak.

## Player: her karede 12 ms bitki eşitlemesi — KAYNAKTA, DERLENMEDİ (2026-12-23 22:45)

> `VulkanViewportBackend.h` + `RuntimeFrameStep.h` düzeni değişti (dar yeniden derleme), Studio + Player. /Zs iki hedefte PASS. C7 + C8 ile aynı derleme.

1. Player, `Island.rtp`, `perf.list`: `player.advance.raster_transform_sync` sayısı kare sayısıyla artmamalı (önce 1.023 karede 1.023 kez, 12,3 ms). **Bozuksa:** her karede artıyor, bir grubun `transform_revision` değeri sürekli değişiyor.
2. RoadValley'de yürü: aynı satır karede en çok ~1–2 ms. NPC, kapı, taşınan nesne eskisi gibi hareket eder.
3. ★ Sinsi: hayvanın ya da oyuncunun yatırdığı ot yerinde kalır ya da hiç yatmaz; toplanan bitki ekrandan kaybolmaz. Bu gruplar sürüm numarası artırmadan yazılıyordur.
4. Yükleme sonrası ilk "sim" değeri birkaç saniye olabilir: ağaç ağlarının ekran kartına yüklenmesi (`accel.vulkan_solid.raster_geometry` 7,6 sn) bu satıra yazılıyor.

## Ada: deniz ufku ve 16 bit yükseklik — KAYNAKTA, DERLENMEDİ (2026-12-23)

> Artımlı derleme, Studio + Player. Beş `.cpp`: RuntimeSceneViewer, WaterCascadeManager, WaterVulkanRenderer, TerrainManager, TerrainNodesV2. Başlıkta yalnız yorum değişti. `/Zs` iki hedefte PASS. Shader `material_preview_frag` (6 çıktı) zaten iki klasörde ve canlı görüldü.

0. **Bitki boyu (`height_m`, yeni derleme):** `scatter.add_library_source ... height_m=0`, sonra `scatter.list_groups`. **Görmen gereken:** `scale_min/max` 0,85–1,15. **Bozuksa:** eski exe; 20 cm'lik çiçek 1 m olur. **En sinsi:** `height_m` verilmezse boy hâlâ grup adından tahmin edilir, köknar 1 m çıkar.
0. **Arazi harmanı (C5):** `terrain.set_layer ... terrain_blend=7`, `Island.rtp` şelale duvarı. **Görmen gereken:** kayada dikey uzama yok, çakıl çimin içinden çıkıyor. **Bozuksa:** değer 0 dönüyorsa eski exe; keskin geçiş yoksa height yuvası boş. **En sinsi:** 0 iken eski sahne aynı kalmalı; Player süresini 0 ve 7 ile ölç (önce: 5,5–7,8 ms).
0. **`TerrainSystem.h` düzeni değişti:** arazide çökme ya da saçma değer varsa eski `.obj` kalmıştır.
   *(12-23 19:58 exe'de geçti: oyuncu zemini, eğrili proje, 16 bit PNG, deniz ufku.)*
1. `E:/RayTrophi_projesi/island_project/Island.rtp` aç, yukarıdan bak. **Görmen gereken:** deniz ufka kadar gider. **Bozuksa:** ada çevresinde düz kenarlı deniz biter, eski exe.
2. `python scripts/island/measure.py <Island.rtp> <geçici klasör>`. Önceki: şelale 9,5 / sahil 8,2 / vadi 7,8 / istasyon 9,3 ms. **Bozuksa:** 1 ms'den fazla artış, dış halkalar pahalı.
3. 16 bit PNG'yi `terrain.import_heightmap` ile al. **Görmen gereken:** basamaksız yamaç. **Bozuksa:** 256 basamak, eski yol.
4. ★ Sinsi: 8 bit PNG ile kurulu eski arazi aynı yükseklikte kalmalı; gama yalnız 8 bitte uygulanır.
5. ★ Sinsi: ufuk çizgisinde uzak su titrer ya da gökyüzüyle arada ince çizgi kalır.
6. Dokulu arazisi olan eski sahneye bak (RoadValley): zemin öncekinden daha mat olabilir, doğrusu bu.

## Serçe ve büyük modeller (G15–G17) — KAYNAKTA, DERLENMEDİ (2026-12-23)

> Studio + Player x64 Release, aşağıdaki G9–G14 ile AYNI derleme. `BirdWorld.h`, `CreatureModel.h`, `ModelSpec.h` düzeni değişti: yarım kalan eski `.obj` bırakma. Beş shader derli ve iki klasörde. Yeni `.cpp` yok, proje listesi değişmedi.

1. Player açılır, `fauna.status` model satırlarında serçe, geyik, karaca, kurt, tilki hazır ve `issue` boş. **Bozuksa:** `x64/Release/assets/fauna` eskidir; geyik, kurt ve tilki ayarları bu partide eşitlendi.
2. İlk açılış yavaş olabilir: model önbelleği sürümü 1'den 4'e çıktı, bir kez yeniden pişer. İkinci açılışta `cache=hit`.
3. Serçeye yaklaş: gerçek model, konunca kapalı kanat, iki ayakla sekme. Yaklaşınca önce bakar, iki kez sıçrar, sonra uçar.
4. Uzaklaş: 90/20/5 px kademelerinde sıçrama yok, en uzakta iki üçgenli damga. RT'de damga yok, en kaba model kalır.
5. ★ Sinsi: serçe yerde birkaç cm havada ya da gömülü durur. Kimse hata diye yazmaz; gölgesiyle ayağının birleştiğine bak.
6. Eski kaydı aç: kuşlar yerinde kalmalı (kayıt sürümü 2 okunur, 3 yazılır).
## Böcek modelleri (G9–G14)

1. RoadValley, gündüz, Player: bir kelebeğe, arıya, uğur böceğine 30 cm yaklaş. **Görmen gereken:** gerçek model, katlanan kanat, damarlı saydam zar. **Bozuksa:** eski düz damga görünüyorsa `fauna.status` model satırındaki `issue` alanına bak (eksik `assets/fauna/models/*.glb`).
2. Yavaşça uzaklaş. **Görmen gereken:** kademe geçişinde sıçrama ve titreme yok. **Bozuksa:** 90/20/5 px geçiş payı çalışmıyor.
3. Saydam kanat: arı ve yusufçuk kanadının arkası görünür. **Sinsi olan:** TAA kapalıyken kanatta sabit noktalı desen; bu beklenen, TAA açıkken de kalıyorsa kare sayacı gitmiyordur.
4. Studio, RT görünümü: aynı böcekler ve gölgeleri. Zar siyahsa `shadow_anyhit` yolu çalışmıyordur.
5. Süre: `scripts/test/rt_creature_models.py`; böcek geçişi ≤ 0,3 ms.

## Fauna C1, G7 ve G8 · Studio ve Player x64 Release · RoadValley

1. İki hedefi aynı kaynak ve shaderlarla derle. Çıktıdaki üç hayvan JSON dosyasının model bölümü ve dört GLB yolu eşleşmeli.
2. Studio ve Player'ı sırayla aç. Dış terminalden `python -B scripts/test/rt_creature_models.py` çalıştır, Player için `--player` ekle. Üç tür hazır olmalı.
3. Kamera yaklaştığında geçici şekil modele dönüşmeli. Geyik, kurt ve tilkinin başı gidiş yönüne bakmalı, yürüyüşte ayaklar titrememeli.
4. Aynı sürüyü raster, gölge ve RT'de karşılaştır. Koyu kürkte bantlaşma, poz farkı, sıçrayan önceki kare veya iz kalmamalı.
5. 12 ve 35 m çevresinde kademe değişimini izle. RT sahnesi 98.304 üçgeni aşmamalı, en yakındaki canlı görünür kalmalı.
6. `fauna.set` ile `fur_nearest` değerini 0 ve 4 yap. 4–20 m geçişi yumuşak olmalı. Dört hayvanda ek raster maliyetini ölç, hedef ≤1 ms. Gölge ve RT'de kabuk olmamalı.
7. Yalnız test kopyasında bozuk modelle geçici şekli ve hata metnini doğrula. Model atanmayan türlerin görünümü korunmalı.
8. Dar ve geniş panelde durum, ayrıntı seviyeleri, bellek ve hata satırlarını kontrol et.
9. fauna.animals.around yanıtında aynı anahtarın sex, scale, coat_tint değerleri kaydet/aç ve uzaklaş/yaklaş sonrası eşleşmeli. Dişi geyik boynuzsuz görünmeli.
10. İkinci açılışta fauna.status.models içinde cache=hit beklenir. Hayvanları kapatıp 60 saniye kare üret. RT ve raster arasında geçince gpu_bytes sıfıra inmeli. Dönüşte eski yüzey veya aygıt kaybı olmamalı.


## Alacakaranlık ışığı — YAZILDI, DERLENMEDİ (2026-12-23)

> `NightSky.h`, `NightSky.cpp`, `AtmosphereLutParams.h`. Studio + Player, Codex C1 ile aynı derleme.

1. Player: `world.time.set drive_sun=true`, saat 19:00 → 21:00. Kare gün batımından geceye düzgün kararmalı, güneş −4° ile −8° arasında siyah kalmamalı. Eski exe ortalama parlaklık: batışta 0,032, −3,9°'de 0,00045, −16°'de 0,0072. Yeni exe'de −3,9° en az 0,01 olmalı.
2. Güneş +30°: eskisiyle aynı. Değiştiyse gündüz kapısı bozuk.
3. ★ Sinsi: yeni varsayılan `night_brightness` 4. Kaydında 1 yazan eski proje karanlık kalır, hata değil.

## Canlı test sonucu (Studio 16:30, Player 16:46, RoadValley, 2026-12-23)

- GEÇTİ: `rt_night_sky.py` ALL PASS. Raster ve RT gece aynı yıldızları ve zemin ışığını veriyor. Player gecesinde ay, yıldız ve ay gölgesi var.
- GEÇTİ: RT'de 82–84 canlı, düşen 0, hata yok, GPU yaklaşık 0,55 ms (sınır 1,5). Duraklatınca kare sayacı durdu, görüntü temizlendi, geyik gölgesiyle yerinde.
- BETİK HATASI: `rt_creature_scene.py` 6/7. Play görünümü rastera alıyor, sayaç bu yüzden durdu. RT'ye dönünce 5 sn'de 58 → 104 arttı. Betik düzeltildi, yeniden koşulmadı.
- BİLİNEN: Play sürerken RT her karede sıfırdan başlar; gürültü azaltıcı kapalıyken çok koyu ve kumlu. `render.set_realtime_denoiser mode=svgf` ile okunur ama hâlâ kumlu (6,6 ms).
- BAKILMADI: `rt_fauna_r9.py --live studio`, suda ve aynada canlı, RT'de ay diski, projeyi gece kaydedip açma, Player sesi. Player `frame_ms` 24–26 ms; değer hiç değişmedi, ölçüm sayılmaz.

## Gece göğü (ay, yıldız, tek ışık) — YAZILDI, DERLENMEDİ (2026-12-23)

> Aşağıdaki "canlılar RT sahnesinde" partisiyle AYNI derleme. Studio + Player, `World.h` ve `VulkanBackend.h` değişti: **TAM**. Ayrıntı [NIGHT_SKY.md](NIGHT_SKY.md).

1. Gündüz (+30°) raster ve RT eskisiyle aynı. Değiştiyse gündüz kapısı bozuk; önce bunu çöz, kalanı maskeler.
2. `python scripts/test/rt_night_sky.py` → `ALL PASS`. `scene_light=-1`: sahnede güneşi izleyen ışık yok.
3. Güneş −30°, dolunay: koyu mavi gök, yıldızlar, ay, zeminde ay gölgesi. Gök var ama zemin siyahsa ışık devri çalışmıyor.
4. Aynı kare RT: ay ve yıldızlar aynı yerde. Farklıysa dünya tamponunun gece bloğu kaymış.
5. RT'de cam arkasından yıldız ve ay görünür (`raygen` yaması). Cam, su ve sis gündüz eskisi gibi olmalı.
6. Takvimle günü hızlı çevir: gölge sıçramaz, sabah güneş eski şiddet ve renginde.
7. ★ Sinsi: gece projeyi kaydet, aç. Işık şiddeti gündüz değerinde kalmalı.
8. ★ Sinsi: ay ufuktan tepeye çıkınca gölgedeki yüzeylerin tonu değişmeli. Değişmiyorsa ortam ışığı bayat.
9. Otomatik pozlama açıksa gece gündüz gibi parlar; beklenen, `max_ev` 3–4 ile sınırla. Yağmur ve kar taneleri gece parlak kalabilir (bilinen).

## Yaşayan Dünya · canlılar RT sahnesinde gerçek geometri — YAZILDI, DERLENMEDİ (2026-12-23)

> Studio + Player. `VulkanBackend.h` değişti, geniş derleme. Yeni dosyalar: `VulkanBackend_FaunaRt.cpp`, `Fauna/Render/CreatureInstances.cpp`, `fauna_rt_shape.comp`, `fauna_shape.glsl`, `fauna_rt_surface.glsl`. Şekiller geçici, kalıcı olan yol.

1. Raster görünümde hayvan, kuş, balık eskisi gibi. Farklıysa şekil kodu ortaklaştırılırken bozuldu.
2. RT'ye geç, Play'e bas: canlılar hacimli, yere gölge düşürüyor. `fauna.status.rt_scene`: `creatures` > 0, `issue` boş, `frames` artıyor. `issue` doluysa shader ya da bellek eksik.
3. `python scripts/test/rt_fauna_r9.py --live studio`: 30 kare, düşen canlı 0, ortanca < 1,5 ms.
4. ★ Sinsi: Play durunca görüntü birikip temizlenmeli. Hep kumlu kalıyorsa hareket algısı takılı, sahne boşuna yeniden çiziliyor.
5. ★ Sinsi: su, ayna ve gölgede canlı doğru yerde. Bir kare geride ya da kesik ise TLAS güncellenmiyor.
6. Gürültü azaltıcı açıkken yürüyen geyiğin arkasında iz kalmamalı.
7. RT'den rastera ve geri geç, proje yeniden aç, su olan sahnede tekrar bak: çökme, kayıp canlı yok.
8. Böcekler hâlâ 2B damga (`rt_drawing`), kelebek ve ateş böceği görünmeli.

## Yaşayan Dünya · RT gök ışığı düzeltmesi — CANLI (14:35 Studio, 2026-12-23)

- GEÇTİ: RoadValley RT, güneş 62,8° / 12° / −3° / −15°. Canlılar gece ve alacakaranlıkta karanlıkta kayboluyor, eski gri parlama yok. Kök: Vulkan'da CPU `AtmosphereLUT` bayattır.
- AÇIK: gölgedeki canlı RT'de tek renk siluet (gök ışığı yönsüz, çevre kapatması yok) ve 12°'de çevresinden açık. RT'de gövde hâlâ basit 2B damga; raster gerçek geometri çiziyor. Kalıcı çözüm canlı geometrisini RT sahnesine (TLAS) koymak.
- Düzenleyicide canlılar açılınca Play'e bir kez basılmadan görünmüyor (`rebuilds` 0).

## Yaşayan Dünya · konma, ses, R9 — CANLI TEST YAPILDI (14:23 Studio, 14:27 Player, 2026-12-23)

- GEÇTİ: 474 tünek; Studio ve Player'da kuşlar konuyor, konan baykuş ağacın tam ucunda (görüntüyle bakıldı). Sesler iki uygulamada çalışıyor. `rt_creature_checks.py --perch` 7/7.
- GEÇTİ (Studio RT): `sun_visibility=ray_query`, 36 canlı ≈ 45 µs (sınır 60 canlı < 200 µs). Gece `no_sun`.
- KALDI → düzeltildi, yukarıya bak: gece RT'de canlılar gri parlıyordu.
- BAKILMADI: tam 60 canlıyla `rt_fauna_r9.py --live`; doğrulama katmanlarıyla açılış; Player'da RT (`viewport.set_shading` Player'da kapalı); pozlama değişimi; çiçeğe konma (RoadValley soğuk, böcek çıkmıyor); seslerin kulakla dinlenmesi.

## Yaşayan Dünya kapanış derlemesi · ilk bakılacaklar — DERLENDİ, CANLI TEST YAPILDI (Claude, 2026-12-23)

> **Sonuç:** Studio boş sahnede 12/12 betik (`rt_world_spawn` 29/29, dört görünüm). RoadValley Studio + Player: hayvan, kuş, balık çalışıyor; canlılar açıkken Studio GPU +0,33 ms, CPU +0,8 ms. Player'da kare 16,1 → 17,1 ms (tek ölçüm). Yoğunluk değişince kimse yer değiştirmedi, 21 dk hızlı saatte hayvanlar bölgede kaldı, 50 m gidince balık sürüsü yerinde kaldı, kaydet/aç ayarları ve hayvanları geri getirdi.
> **Bakılmadı:** 2 (uzun otlama), 4, 5, 6, 10, 11; ayak izi görünümü, sesin kulakla dinlenmesi, uluma (sahnede kurt yok).
> **Açık:** Vulkan RT'de canlılar 2B damga ve ışıktan habersiz, gölgede parlak duruyor. RoadValley −14 °C olduğu için böcek çıkmaz, beklenen.

> Studio ve Player, TAM. Paketlerin kendi maddeleri dosyanın sonunda "LW" ile başlar.

1. `x64/Release/assets/items` içinde üç dosya var ve Inventory paneli açılıyor. `missing_item_definitions` yazıyorsa kopyalama çalışmadı.
2. `world.time.set {"regrowth":true}`, geyik otlasın, 1 dk bekle: `world.changes` en fazla birkaç ot. Saniyede onlarca artıyorsa her ısırık yine bitki siliyor.
3. ★ Sinsi: `population` açık, geyiğe bakarken takvimi bir gün ilerletmeden gün değişimini bekle (hız yüksek): görünen hayvanlar yerinde kalmalı. Hepsi bir anda yer değiştiriyorsa nüfus yeniden doğuyor.
4. ★ Sinsi: geyiği kaçır, geçtiği yoldan yürü: görünmez bir şeye çarpılmamalı.
5. Tünekli bir ağacı kes: kuş kalkar. Sonbaharda da yapraksız kalan ağaçta tünek kapanır.
6. Oynatma dururken kuşlu sahnede GPU kullanımı düşmeli. Düşmüyorsa sahne boşuna yeniden çiziliyor.
7. Vulkan RT'de sık böcek kümesine bak: üst üste binen canlılarda titreme ya da kare parça yok. `perf` süresini canlı kapalı/açık karşılaştır.
8. ★ Sinsi: balıklı gölde 50 m yürü: baktığın sürü yerinde kalmalı, bir anda değişmemeli. Balıklar göl ortasında halka çiziyorsa ya da tek tek dağılıyorsa sürü kuralı çalışmıyor.
9. ★ Sinsi: hızlı saatle birkaç saat bekle: `fauna.animals.around` hayvanları bölge içinde göstermeli. Hepsi sınırın dışındaysa yön değişimi çalışmıyor.
10. Kaynağı sahnede olmayan bir eşya kaydıyla proje aç: envanter çalışmalı, eşya kayıtta kalmalı.
11. Silinen özel geometrinin tamponları fence sonrasında bırakılır. T9 kontrolüne bak.

## LW §4.0.7 · Kapanış kabulü

- [ ] LW E4 — Boş test sahnesinde rt_drop_items.py çalıştır. Ardından WoodBranch kaynağıyla yığın bırak, RTP kaydet ve yeniden aç. Aynı konumda tek yığın beklenir. Play’de alıp Stop yapınca geri dönmeli. Sahnedeki world_source bulunamazsa yükleme hatasını incele. Eski handle kalıcı kimlik değildir.
- [ ] LW S4 — Play’de sounds aç. fauna.animals.status.sound_events altında voices 0–8 olmalı. Ulumayı 7 saniye dinle. Stop ile ses kesilmeli. Adımda kar, sert yüzey ve yumuşak yüzey sesleri seçilir. Bilinmeyen zeminde adım üretilmez.
- [ ] LW X7 — Karda, ıslak kıyıda ve çamurda farklı izler gör. Kuru kayada ve bilinmeyen yüzeyde iz oluşmamalı. Kaydet ve yeniden aç. Kıyı için karadaki ilk 2 metre ve 0,25 üstü ıslaklık kullanılır.
- [ ] LW T9 — Kendi geometrisi olan nesneyi her karede sil. free_spawned_meshes beklemesi sıfır olmalı. rt_spawn_draw_rows.py ile çizim sayısının da tabana döndüğünü denetle. Fence oluşturma veya gönderme başarısızsa güvenli bekleme kullanılır. Kaynak kapatılırken kuyruk boşaltılır.
- [ ] LW X8 — Boş sahnede rt_fish_ipc.py çalıştır. Göl silinince total sıfır olmalı. Akıntı, kıyı, ayar değişimi ve kayıt sonrası sürü konumlarını denetle. 96 metrelik yarı genişlik, 48 metrede yeniden merkezleme. Su seviyesi dalgasız sorgulanır. around en çok 32 items döndürür.
- [ ] LW R7 — Yukarıdan kırılma ve renk, su altından görünürlük, uzaklıkla ayrıntı ve kuyruk dalgası kontrol edilir. Kıyıda gövde taşmamalı. RT katmanında balık çizilmez. Su yüzeyinin üstüne hatalı siluet düşmez.
- [ ] LW R8 — Hareketli ve duran sürüyle yakın gölgeyi izle. Uzak kademeler tekrarlanmamalı. Son canlı uzaklaşınca gölge silinmeli. En çok 8 tam hayvan ve 24 metre içindeki ilk 16 kuş. Boynuz ve tüy ayrıntıları gölgede kullanılmaz.
- [ ] LW K2 — Studio ve Player x64 Release tam derlemeden sonra önce boş sahne, ardından RoadValley üzerinde LW §4.0.7 listesini uygula. Bağlama, GPU bekleme sayısı, ses ve görüntü kabulü yeni sürümü bekliyor.

## Yaşayan Dünya Kapı 2 · böcek, hayvan, ekosistem, takvim (R1–R3, V1, E1, H1–H3, Z1, C1) — YAZILDI, DERLENMEDİ (Claude, 2026-12-23)

> Studio ve Player, TAM derleme (`InstanceManager.h`, `VulkanBackend.h` değişti). Fırlayan sandık, V1, hayvan, ekosistem, takvim aynı derlemede. Shader'lar derlendi ve iki yere kondu.

1. Studio'da RoadValley'i aç, `fauna.set {"enabled":true}`, Preview'da yürü. `fauna.status`: `individuals` > 0, `drawing.drawn` > 0. `drawn` 0 ise `drawing.reason` sebebini yazar.
2. Kelebeğe 30 cm yaklaş: gövde yere doğru, burun uçuş yönünde, kanatlar yukarı-aşağı çırpıyor. Geri geri uçuyorsa yön, kanat gövdeye giriyorsa açı ters.
3. Ağacın gölgesine giren kelebek kararmalı, güneşe çıkınca açılmalı. Solid görünümde de çizilmeli; Solid ile Preview arasında 5 kez geçince kaybolmamalı.
4. Güneşi ufkun altına indir: `day_fraction` 0,75'i geçer, ateş böceği çıkar ve parlar. Sabit 0,5 kalıyorsa saat güneşe bağlı değil.
5. Suyun üstünde uçan yusufçuk suyun önünde, suyun arkasındaki böcek suyun altında görünmeli.
6. World sekmesi, "Living World": iki panel açılıyor; kapalıyken istek gitmiyor. `scripts/test/rt_fauna_ipc.py` geçer.
7. Kaydet, aç: ayarlar yerinde. Boş bir proje aç: böcek kapalı.
8. Player paketinde aynı sahne: `fauna.status` aynı türleri yazar. Tür listesi boşsa `assets/fauna/insects` pakete girmemiş.
9. ★ Sinsi: böcek kapalıyken kare süresi değişmemeli; açıkken duran sahnede CPU < 0,3 ms (`viewport.fauna.insects_record` + `step_us_last`).
10. ★ Sinsi: Vulkan RT'de böcek görünmez, bu beklenen. `drawing` son raster karesini gösterir, RT'de yanıltıcıdır.
11. W5'ten kalanlar (aşağıda 1–6) ve fırlayan sandık aynı derlemede bakılır: RoadValley'de 20 sandık bırak, hiçbiri fırlamamalı.

**Hayvanlar (R3, H1–H3)**
12. `fauna.animals.set {"enabled":true}`, oynat. `fauna.animals.status` kayıt > 0, `fauna.status` `drawing.animals_drawn` > 0 (yakında hayvan varken). `around` konumları arazinin üstünde.
13. Hayvan ileri yürür, ayak yere basarken kaymaz, eğimde gövde araziye uyar. Geri yürüyorsa yön ters. Otlarken baş yere iner, ürkünce kalkar; duruş bir karede sıçramaz.
14. Hayvanın altında yumuşak gölge var, kare ya da titrek leke yok. Ağaç gölgesine giren hayvan kararır.
15. Hayvan kapalıyken böcek, böcek kapalıyken hayvan çizilir. İkisi kapalıyken çizim maliyeti sıfır.
16. Kaydet, aç: ayar yerinde. Eski proje hayvan kapalı açılır.
17. ★ Sinsi: arazi fırçalanırken saniyede bir takılma = otlak haritası her saniye yeniden kuruluyor.

**Kesilen bitki (V1)**
18. RoadValley'de bitki kes: raster ve Vulkan RT'de aynı bitki kaybolur, geri alınca döner. Başka bitki kayboluyorsa satır eşlemesi yanlış.

**Ekosistem (E1)**
19. World > Living World > Ecosystem: gerçek katmanda önizle, uygula, geri al. Geri alınca örnek sayısı eskisiyle aynı.

**Takvim ve hayvan gövdesi (Z1, C1)**
20. `world.time.get` saati gökyüzüyle aynı. `drive_sun` kapalıyken güneş kendiliğinden oynamaz. Açıkken güneş ilerler ve görüntü sürekli baştan birikmez.
21. Player'da yakındaki geyiğe yürü: içinden geçilmez, karakter fırlamaz. Hayvan kapatılınca görünmez engel kalmamalı.

**Olaylar ve otun eğilmesi (O1, Y1)**
- Oynatırken hayvana 50 m yaklaş: playtest durumunda `modules.living_world.recent` içinde `animal.seen`; ürkünce `animal.fled`. Her olay bir kez.
- Yürüyen geyik otu eğer, geçince ot doğrulur. Oynatma durunca eğik bitki kalıyorsa geri alma çalışmıyor.
- Sinsi: takvim güneşi sürerken Vulkan RT hız 1'de yaklaşık 5 sn birikir, sonra baştan başlar; bu beklenen.
22. World > Living World > Calendar: "Drive Sun" aç, Day Of Year ve Hour sürgüleri güneşi ve yönlü ışığı birlikte oynatır. Kaydet, aç: ayar yerinde; eski proje kapalı açılır.
23. Takvime hiç dokunulmamış sahnede bitkiler eskisi gibi. Takvimi aç, günü 15'e al: bağlı bitkiler seyrelir, çiçekler gider; 183'e al: döner. Taşlar ve binalar değişmez.
24. Ecosystem panelinde haritaya tıkla: hayvan ve böcek satırları gerekçeli. Hayvan kapalıyken hayvan sonucu "unknown".
25. ★ Sinsi: rigid cismi OLMAYAN bir sahnede hayvan yaklaşık 10 m yürüdükten sonra eski yerinde görünmez engel kalmamalı. Kalıyorsa paylaşılan Jolt dünyası adımlanmıyor.

## Yaşayan Dünya W5 + defter kaydı — DERLENDİ, doğurma testi CANLI 28/29 (Studio 00:36 exe); 2–6 açık (Claude, 2026-12-23)

> **Sonuç:** Solid, Preview, RayFusion ve Vulkan RT'de doğan nesne sahne kurulmadan görünüyor, silinince gölgesiyle gidiyor. RayFusion ışın yapısı 2 → 3 → 2 nesne, yeniden kurulum 0. 500 nesne tek istekte.
> Kalan 1: Vulkan RT açıkken görünmeyen raster kopyası da kuruluyordu. `Main.cpp` düzeltildi, **derleme bekliyor (artımlı, yalnız Studio)**. Sonra test 29/29 vermeli.

Studio ve Player, aşağıdaki üç bölümle aynı TAM derleme. Yeni dosyalar: `RtApiWorldEntities.cpp`, `RtIpcWorldEntities.cpp`, `RtPythonWorldEntities.cpp`, `LedgerIO.cpp`, `ScatterAttractors.cpp`. Shader yok.
Artık aşağıdaki bölümlerin "W5'ten sonra" maddeleri de bakılabilir.

> **Player (00:31 exe, RoadValley):** kuralla 200 kopya 0,09 sn'de doğdu, 0,06 sn'de gitti; tam kurulum 0, hata 0, kare CPU 2,1 → 2,3 ms. `world.*` izin listesinde yoktu, eklendi: **Studio + Player artımlı derleme bekliyor**.
> Açık: `rigid_body` kopya göğe fırlıyor (Codex'te). 200'lük ızgarada bazı kopyalar siyaha yakın göründü, bakılacak.

1. Boş sahnede `python scripts/test/rt_world_spawn.py` (~1 dk): 29/29. `capability` hatası varsa yetki kaydı eksik demektir.
2. `world.spawn` ile bir kopya doğur, projeyi kaydet ve aç: kopya yok, `world.spawned` 0. Varsa geçici nesne kayda sızıyor.
3. ★ Sinsi: bir ağacı `world.record_change` ile sil, projeyi kaydet, aç: ağaç **ilk kareden itibaren** yok, komşuları yerinde. Geri geliyorsa defter okunmuyor ve hata görünmez; `world.changes` listesine bak.
4. ★ Sinsi: kopya doğur, sonra kaynağı Preview'da yont. Yontma ekrana gelmeli, kopya eski kalmalı. Gelmiyorsa paylaşılan mesh'in tam kurulumu atlanıyor.
5. Karakterle ağaca yürü (çarpar), ağacı deftere `removed` yaz, aynı yere yürü: geçmeli. Geri gelince yine çarpmalı. Bozuksa `ScatterContact.inl` yenilenmiyor.
6. Player'da kural ile doğur (`entity.spawn`, `source`), ilerlemeyi kaydet, yükle: kesilen bitki kesik kalır.

## Yaşayan Dünya W3, W4, P2 bağlantısı · Vulkan RT'de ekle/sil, kesilen bitki — DERLENDİ, 4 CANLI, ötekiler açık (Claude, 2026-12-22)

Studio ve Player, aşağıdaki iki bölümle aynı TAM derleme. Yeni dosyalar: `VulkanBackend_LiveWorld.cpp`, `WorldStateHost.cpp`, `SpawnBodies.cpp`, iki `Fauna/Insects` dosyası. Shader yok.
1–3 derlemeden hemen sonra, 4–9 W5'ten (`world.*` komutları) sonra bakılır.

1. RoadValley'i Preview'da ve Vulkan RT'de aç: bütün bitkiler yerinde ve sallanıyor. Eksik varsa maske yanlış dolduruluyor.
2. Vulkan RT'de bir nesneyi taşı, bitki boya, sonra yine taşı: **doğru** nesne oynamalı. Başkası oynuyorsa satır eşlemesi (`rebuildInstanceSyncCache`) hatalı.
3. Vulkan RT'de saçlı ve sulu bir sahne aç: saç, su ve parçacıklar yerinde.
4. Vulkan RT'de 500 kopya doğur ve sil: log'da `[Vulkan] spawns: +500 ... +0 meshes`. `need a full build` yazıyorsa görüntü doğru, kazanç yok.
5. ★ Sinsi: kopya doğur, sonra **kaynağı** eskit ya da yont. Kopya eski biçimini korumalı. Bir kez tam kurulum beklenir.
6. ★ Sinsi: Vulkan RT'de doğur, Preview'a dön, orada sil, tekrar Vulkan RT'ye geç. İki görünümde de aynı nesneler olmalı.
7. Bir ağacı deftere `Removed` yaz: ağaç, **gölgesi ve yansıması** gider, komşuları kımıldamaz. Süresi dolunca aynı yerde döner. Preview, Vulkan RT ve Player'da dene.
8. ★ Sinsi: rüzgâr açıkken 7'yi Vulkan RT'de tekrarla. Ağaç bir kare görünüp kaybolmamalı.
9. Oynatmada bitki kes, nesne doğur, durdur: hepsi Play anına döner. Projeyi kaydet: dosyada adı `~` içeren doğmuş nesnelerin gövdesi olmamalı.

## Nesne kopyalama komşu nesneyi bozuyordu — DERLENDİ, bakılmadı (Claude, 2026-12-22)

Studio ve Player, W2 ile aynı TAM derleme (`IViewportBackend.h`, `VulkanBackend.h`). Shader yok. Değişen dosyalar `/Zs` geçti, hiçbir şey çalıştırılmadı.
Sebep: kopyanın satırı eklenince örnek tablosu yeniden dizilmiyordu; satır sonraki mesh'in ilk yerine yazılıyordu. Preview ve Solid'de bakılır.

1. Birkaç farklı nesneli sahnede birini kopyala (Shift+D), sonra Shift ile sürükleyerek kopyala: kopya hemen görünür ve gizmoyla birlikte gider. Görünmüyorsa tablo yeniden dizilmiyor.
2. ★ Sinsi: kopyalarken **öteki** nesnelere bak. Hiçbiri kaybolmamalı ya da kopyanın yerine atlamamalı. Eski hata buydu ve bozulan nesne kopyalanan değildi.
3. 20 nesneyi birlikte seçip RoadValley'de kopyala: hepsi görünür. Log'da `Global instance buffer layout` bir kez yazmalı; nesne başına bir kez yazıyorsa toplu çağrı bozuk.
4. ★ Sinsi: kopyaladıktan sonra kaynağın malzemesini değiştir, sonra kaynağı yont. Kopya eski halini korumalı. İlk değişiklikte tek bir sahne kurulumu beklenir.
5. Ctrl+Z, Ctrl+Y: kopya ve gölgesi birlikte gider ve gelir.

## Yaşayan Dünya W2 · çalışırken doğan/silinen nesne sahne kurulmadan görünür — DERLENDİ, 4 ve 5 CANLI, ötekiler açık (Claude, 2026-12-22)

Studio ve Player, TAM derleme (`VulkanBackend.h` düzeni). `raster_cull` ve `raster_cull_regions` derlendi, iki yerde.
Nesne doğuran komut W5'te geliyor: 1–3 derlemeden hemen sonra, 4–9 W5'ten sonra bakılır.

1. RoadValley'i aç, kamerayı çevir ve bir nesneyi oynat: görüntü eskisi gibi, bitkiler sallanıyor. Hareketli nesnede iz varsa `raster_cull.comp` değişikliğine bak.
2. Bir nesneyi eskit ve geri al, malzemesini değiştir: yalnız o nesne değişir. Bozuksa takas yolunun ayrılan parçası (`uploadFlatRasterMesh`) hatalı.
3. Kaydedip yeniden aç: nesne sayısı aynı, log'da `spawns` satırı yok. Varsa kuyruk yüklemede dolmuş demektir.
4. 500 kopya doğur: hepsi tek karede görünür, log'da `spawns: +500 ... +0 meshes`. `need a full build` yazıyorsa görüntü doğru ama kazanç yok; sebep aynı satırda.
5. ★ Sinsi: güneşli zeminde kopyayı sil. Nesneyle birlikte **gölgesi ve RayFusion yansıması/dolaylı ışığı da** gitmeli. Kalıyorsa kimse hata diye bildirmez.
6. ★ Sinsi: kaynağın malzemesini, sonra biçimini değiştir. Kopyalar eski halini korumalı. Onlar da değişiyorsa paylaşılan mesh yerinde yazılmış demektir.
7. Kopya doğur, kaynağı sil: kopya kalmalı. Sonra çalışırken üretilmiş geometriyi 40 kez doğurup sil: bellek geri dönmeli, çökme ve device lost olmamalı.
8. Kopya seçiliyken oynatmayı durdur: kopya, seçim ve gizmo gider. En geç bir saniye sonra o yere tıklayınca arkadaki nesne seçilir.
9. Aynı denemeyi Player'da yap. Vulkan RT için yukarıdaki bölüm.

## Yıpranma: seçili nesnede saniyede iki takılma — CANLI, kullanıcı onayı (21:27 exe); 2 ve 3 elle açık (Claude, 2026-12-22)

Yalnız Studio, artımlı: `RtApiWear.h` (7 dosya içerir), `RtApiWear.cpp`, `WearUI.cpp`. `/Zs` geçti, çalıştırılmadı.
Sebep: Wear paneli 0,5 sn'de bir `wearGet` çağırıyordu; o da "elle boyandı mı" için bütün katmanların piksellerini okuyordu (2K'da kare 280 ms'ye çıktı).

1. 2048 ve 4096'da eskitilmiş nesneyi seç, kamerayı çevir: takılma yok. `perf.list` içinde `ui.wear_panel.read` 1-2 ms'yi geçmemeli.
   Takılma sürüyor ve bu sayı küçükse sebep başka: `loop.ui_draw` ile karşılaştır.
2. ★ Sinsi: panel bayat kalmamalı. Yaşı değiştir, Ctrl+Z, Ctrl+Y: sürgüler her adımda eski/yeni değere dönmeli. Script'ten `wear.apply` ile de dene.
3. Eskitilmiş nesneyi mesh düzenlemeyle değiştir: "This object was edited after it was worn." yazısı çıkmalı.

## Yıpranma: boya sürgüsü atlası ve ışınları yeniden hesaplamaz — CANLI, IPC PASS 31/31 (21:27 exe); 3 elle açık (Claude, 2026-12-22)

Yalnız Studio, tek dosya: `RtApiWear.cpp`. Başlık ve shader yok. `/Zs` geçti, çalıştırılmadı.
Ölçülen (motor dışında, park_bench, 1024): UV atlası ~920 ms + gökyüzü ışınları ~510 ms (CPU) her sürgüde yeniden yapılıyordu; boyanın kendisi ~160 ms.

1. Boş sahnede `python scripts/test/rt_wear_ipc.py --reopen`: 31/31. WE27 kalırsa sonuçlar yeniden kullanılmıyor (`reused` alanına bak).
2. ★ Sinsi: WE28. Ezik değişince eski atlas kullanılırsa boya yanlış yere düşer ve hata çıkmaz. Panelde ezik ve kopmayı değiştir, aşınma kenarlarda kalmalı.
3. ★ Sinsi: kabartmayı değiştir (yalnız normal dokusu yüklenir), sonra Ctrl+Z ve Ctrl+Y. Preview ve ışın izleme aynı görünmeli.
4. Boş sahnede `python scripts/test/rt_wear_crowd.py`: 4/4. WC2 artık iki tam kurulumun kendi farkını da yazar.
   Fark o sayıya yakınsa gürültüdür; belirgin büyükse takas edilen nesne ışın izlemede yanlış çiziliyor demektir.

## Bir nesnenin biçimi değişince sahne yeniden kurulmaz — Studio CANLI, IPC PASS 4/4 (21:27 exe); 3, 4, 5 ve Player açık (Claude, 2026-12-22)

> **Sonuç:** ışın izlemede takas ile tam kurulum 0,05 uzak, iki tam kurulum da 0,05. En uzun duruş 60 nesnede 29 ms.
> 20:58 exe'deki tek 1,85 tekrarlanmadı, sebebi bulunmadı (gürültü 0,05 olduğu için rastlantısal gürültü değil). WC2 yeniden kalırsa buradan başla.

Studio ve Player, artımlı. Yeni başlık `Backend/MeshTopologyEdits.h`. Değişen: `FlatMeshGeometryCommand.cpp`, `VulkanViewportBackend.cpp`,
`VulkanBackend.cpp`, `RayFusionSceneAS.cpp`, `scene_ui_mesh_overlay.cpp`, `Main.cpp`. Yaygın başlık ve shader yok. `/Zs` geçti, hiçbir şey çalıştırılmadı.
Ölçülen sebep (20:36 exe): yaş, ezik ve kopma sürgüleri her seferinde raster + ışın izleme + CPU ışın yapısını bütün sahne için kuruyordu.
Artık yalnız o nesnenin GPU kopyası değişir. Aynı yol Boolean, model yeniden kurma, mesh düzenleme ve bunların geri alınmasında da kullanılır.
CPU ışın yapısı hâlâ bütün sahneyi kurar, ama arka planda ve son değişiklikten 0,4 sn sonra bir kez.

1. Boş sahnede `python scripts/test/rt_wear_crowd.py` (~1,5 dk, 60 nesne): 4/4. WC1 kalırsa takas reddedilip tam kuruluma dönülüyor demektir (görüntü doğru, kazanç yok).
2. ★ Sinsi: WC2 takas edilen görüntüyü tam kurulumla karşılaştırır. Kalırsa nesne yanlış üçgen, eski gölge ya da yanlış malzemeyle çiziliyor.
3. ★ Sinsi: Preview'da yaşı değiştir, ışın izlemeye geç; orada değiştir, Preview'a dön. İki görünümde de son biçim olmalı. Solid'de de dene.
4. Boolean uygula, Ctrl+Z, Ctrl+Y: üç adımda da doğru biçim. Sonra nesneye tıkla: yeni yüzeyden seçilmeli.
5. Işın izlemede saçlı ya da scatter'lı bir sahnede bir sandığı eskit: saç ve bitkiler yerinde kalmalı.
6. Boş sahnede `python scripts/test/rt_wear_ipc.py --reopen`: 29/29 (aşağıdaki partinin açık kalan kısmı, önce dokulu modelleri içe aktar).

## Işın izlemede her geometri değişikliğinde takılma + yıpranma tekil malzeme yolu — DERLENDİ (20:36 exe), CANLI, IPC PASS 31/31 (21:27 exe: WE24 38 ms, WE25 100 ms, az dokulu sahnede); 2-4 elle açık (Claude, 2026-12-22)

Studio ve Player, artımlı. Değişen: `Main.cpp`, `VulkanBackend.cpp`, `ProjectManager.cpp`, `RuntimeState.cpp`, `RtApiWear.cpp`. Yaygın başlık ve shader yok.
Sebep: nesne eklemek bile bütün dokuları ekran kartından silip yeniden yüklüyordu. Artık geometri değişince dokular yerinde kalır.
Proje açılınca, bir doku sahneden çıkınca ya da aynı adla yeni bir doku gelince temizlik eskisi gibi yapılır (`sceneTexturesStillServe`).

1. Boş sahnede `python scripts/test/rt_wear_ipc.py --reopen` (~2 dk): 29/29. 19:43 exe'de WE24 (2,1 sn) ve WE25 (2,4 sn) kalıyor; beklenen 0,7 sn altı.
   ★ Az dokulu oturumda WE24 ve WE25 eski exe'de de geçer (95 ms ölçüldü). Önce GreenChair, masa ve vazoyu içe aktar, sonra ölç.
   WE22 ve WE23 ışın izlemeden hemen sonra oynaktı; teste durulma beklemesi eklendi ama boş sahnede henüz doğrulanmadı.
   Oturumda ilk değişiklik hâlâ uzun sürer (ilk temizlik bilerek yapılır). Hep uzunsa `perf.list` içinde `material.table.upload_all` ve `material.pages.repack`'e bak.
2. ★ Sinsi: dokulu bir projeyi aç, ışın izlemeye geç, sonra BAŞKA bir dokulu proje aç. İkincisinde birincinin dokusu görünmemeli.
3. ★ Sinsi: ışın izlemedeyken bir modeli içe aktar, bir nesne sil, bir malzemenin dokusunu değiştir, arazi boya. Hiçbir nesne başka nesnenin dokusunu giymemeli.
4. HDRI ortamlı sahnede ışın izlemedeyken nesne ekle: gökyüzü aynı kalmalı.
5. Işın izlemede yıpranma yaşını değiştir: yeni boya görünmeli. Preview'a dönünce de aynı görünmeli (iki görüntüleyici ayrı yüklenir).
## Yıpranma: yeniden eskitince ekranda eski doku kalıyor — IPC CANLI PASS 26/26 (19:43 exe), elle kontrol açık (Claude, 2026-12-22)

> **Sonuç:** 2K'da yeniden eskitme, geri al ve yinele Preview'da doğru (gerçek hedeften 0,21–0,39 uzak, değişim 3,31). Boya eski exe ile aynı.
> Commit 0,27–0,38 sn, artık her seferinde gerçekten yüklüyor. **Kalan:** 2 (panelden elle).

Yalnız Studio, artımlı. Değişen tek kaynak dosya: `RtApiWear.cpp`. Shader ve başlık yok.
Hata: aynı nesne aynı çözünürlükte ikinci kez eskitilince (ya da geri alınca) veri doğru, ekran eski kalıyordu.

1. Boş sahnede `python scripts/test/rt_wear_ipc.py --reopen`: 26/26. WE22 ve WE23 ekrana bakar; 19:33 exe'de ikisi de kalıyor (0,34; doğru fark 4,35 civarı).
2. ★ Sinsi: Wear panelinde yaşı 0,2 → 1,0 → 0,2 yap, Ctrl+Z ve Ctrl+Y ile gez. Her adımda görüntü yaşla birlikte değişmeli.
3. Aynısını Vulkan RT görünümünde de yap: iki görüntüleyicinin dokuları ayrı yüklenir.
4. Commit süresi artabilir: önceki 36 ms'lik ikinci commit, dokuyu hiç yüklemediği için kısaydı. Beklenen, ilk commit kadar (2K'da 0,2–0,4 sn). WE2d 400 ms sınırına yakın.

## Yıpranma: pencere donması — IPC CANLI PASS 24/24 (19:33 exe), elle kontrol açık (Claude, 2026-12-22)

> **Sonuç:** 2K'da commit 0,8–1,3 sn'den 0,18–0,37 sn'ye indi; kalan yalnız `refresh`. Boya 19:13 exe ile aynı (8 malzeme).
> Bu denemede yukarıdaki eski doku hatası bulundu. **Kalan:** 3 ve 4.

Studio ve Player, artımlı. Değişen: `RtApiWear.cpp` (Studio), `MeshPaintAdapter.cpp` (ikisi), yeni küçük başlık `Paint/PaintCanvas.h`. Yaygın başlık ve shader yok.

1. Boş sahnede `python scripts/test/rt_wear_ipc.py --reopen`: 24/24. WE2d yoksa eski exe. WE2d kalırsa `commit_steps` ağır parçayı söyler.
2. ★ Sinsi: `python scripts/test/rt_wear_same.py x64/Release/wear_same_1913.json "E:/3d model_arsiv/GreenChair_01_4k.gltf/GreenChair_01_4k.gltf"`: PASS.
   Boya 19:13 exe ile piksel piksel aynı olmalı. FAIL ise katman üretimi değişti; gözle fark edilmeyebilir.
3. Wear panelinde yaş kaydırıcısını bırak: pencere takılmadan yenilenmeli, Ctrl+Z eski yaşa dönmeli.
4. Mesh Paint'te yeni bir nesnede ilk fırça: Metallic ve Roughness kanalları malzemenin değerinden başlamalı (kanal hazırlama ortak işleve taşındı).

## Yıpranma düzeltmeleri · içe aktarılan nesneler — IPC CANLI PASS 23/23 (19:13 exe), elle kontrol açık (Claude, 2026-12-22)

> **Sonuç:** 1 ve 2 geçti, ışınlar GPU'da. Koltuk 2,6 sn (önce 2K'da 4,5), masa 2,2, vazo 2,3; preset fabric / wood / brass, çözünürlük 2048.
> Preview ve RT'de pas yok. **Kalan:** 1b (panel), 4 (normal kabartma yakından), 5 (fırça).
> Artık en uzun adım commit: 2K'da ~1,3 sn ve ana döngüde, yani pencere o kadar donar.

Studio ve Player, artımlı. Yeni `.cpp` yok; yeni shader `wear_open_sky.spv` derlendi ve iki yere kondu.
Ortak dosyalar: `PaintLayerStack.cpp` (Player da derler), `SimulationComputeVulkan.cpp` (tek kayıt satırı, yalnız Studio).

1. Boş sahnede `python scripts/test/rt_wear_ipc.py --reopen` (~20 sn): 23/23. WE2b ya da WE2c yoksa eski exe.
   WE2c `cpu` diyorsa ışınlar ekran kartına gitmiyor: shader eksik ya da ana döngü işi 2 sn içinde almadı. Sonuç yine doğrudur, yalnız yavaştır.
   Aynı satırdaki `commit` süresi sıradaki GPU adımının (katman birleştirme) gerekip gerekmediğini söyler.
1b. Wear panelinde yaş kaydırıcısını bırak: hesap sürerken pencere takılmamalı. `device lost` olursa ilk şüpheli bu yoldur.
2. `E:/3d model_arsiv` içinden GreenChair, round_wooden_table, brass_vase içe aktar, `wear.apply amount=0.7`. Yanıttaki `preset` sırayla fabric, wood, brass olmalı.
   Koltukta ya da masada pas varsa doku ortalaması okunmuyor.
3. 4K dokulu nesnede `resolution` 2048 dönmeli; süre 13,9 sn'den 4–5 sn'ye inmeli.
4. ★ Sinsi: dokulu nesnenin kendi normal kabartması aşınan yerde kaybolmamalı (artık üstüne ekleniyor, önce yerine geçiyordu).
5. Mesh Paint fırçası eskisi gibi boyamalı: katman birleştirme artık çok çekirdekli.

## Yıpranma ve hasar · `wear.*` — IPC CANLI PASS 21/21 (18:39 exe), elle kontrol açık (Claude, 2026-12-22)

> **Sonuç:** sandık, fıçı, bidon Preview ve Vulkan RT'de doğru. En yaşlı sandığın çıkıntısındaki mavi şerit yalnız Preview'da: gölgeli çıkıntı gökyüzünden fazla ışık alıyor, aşınmayla ilgisi yok.

Studio ve Player, x64 Release. Yeni `.cpp`: `WearDamage`, `WearPaint`, `WearUnwrap`, `RtApiWear`, `RtIpcWear`, `RtPythonWear`, `WearUI` (yalnız Studio).
Yaygın başlık değişmedi: artımlı derleme yeter. Shader yok.

1. Boş yeni projede `python scripts/test/rt_wear_ipc.py --reopen` (~1 dk). Beklenen WE1–WE21 PASS. "old binary?" = eski exe.
   WE4 kalırsa aşınma üst üste birikiyor; WE12 kalırsa kopya ile aslı aynı malzemeyi paylaşıyor; WE20 kalırsa proje kaydı eksik.
2. Modeling sekmesi, kütüphaneden **Crate** ekle, **Wear** bölümünde **Apply Wear**. Kenarlar açılmalı, köşelerden parça kopmalı, tabanda kir olmalı.
   Nesne simsiyahsa doku bağlanmıyor; dümdüz aynıysa malzeme GPU'ya gönderilmiyor.
3. **Age** kaydırıcısını bırak: birkaç saniye içinde yenilenmeli, pencere donmamalı. Tek Ctrl+Z bir önceki yaşa dönmeli.
4. Barrel, Sword, Vase, Sofa, Rock: paslanan yalnız metal olmalı. Seramik ya da kumaş paslanıyorsa **By Material** yanlış seçiyor.
5. Mesh Paint'te bir katman ekleyip boya, sonra **Chipped Edges** değiştir: "Replace Anyway" sormalı. **Dirt** değiştir: sormadan boyayı korumalı.
6. Aşınmış sandığın genişliğini Model Settings'ten değiştir: aşınma yeni ölçüye göre yeniden gelmeli, plakalar uzamamalı.
7. Vulkan RT ve son render'da aynı görünmeli. Yalnız birinde kabartma varsa normal dokusu eksik.
8. ★ Sinsi: `paint.apply_mask edge_wear` ve `dirt` artık nesnenin biçimine bakıyor, eskiden UV karesinin kenarını boyuyordu.
   Kenarı olmayan nesnede (küre) boş maske doğrudur.
9. ★ Sinsi: dokusuz metal malzemede Metallic kanalı boyanınca kanal 0'dan başlıyordu, metal sessizce boyaya dönüyordu. Artık malzemenin değerinden başlar:
   altın rengi bir metali aşındır, aşınmamış yeri metal kalmalı.
10. Projeyi Embedded kaydet, Bake Texture Cache, Player kopyası al: aşınmış sandık Studio'daki gibi görünmeli. Player artık yalnız "Wear" katmanı taşıyan
    yığınları açmaz (dokuya zaten birleşik). Player'da eksik görünüyorsa sorun dokudadır, katmanda değil.

Motor dışı: `scripts/test/build_wear_test.bat` ile 86 model, üç yaşta: kapalı yüzey, bozuk üçgen yok, UV üst üste binmiyor. `/Zs` Studio ve Player temiz.
**Uygulamada hiçbir şey denenmedi.**

## Water W6d · nehir eğrisi viewport'ta, geometri ve materyal — DERLENDİ, IPC CANLI PASS (18:39 exe), görsel kabul açık (Claude, 2026-12-22)

> **Sonuç:** RE1–RE7, WF1–WF5, RF1–RF6 geçti. `water_surface` akarsuda 0,52–0,58, şelalede 0,68–1,07 ms.
> Yeniden başlatınca **görüldü ve tamam:** dudak altı çizgisi, köpük kabartısı, koyu yansıma adacıkları.
> **Kalan (düzeltme yazıldı, görülmedi):** taş arkasında lif lif köpük (akış ~1 m üzerinden ortalanıyor; shader kondu, yeniden başlatmak yeter) ve
> perde tellerindeki zikzak (`WaterFalls.cpp`, köşe başına rastgele kayma söküldü; **C++ derlemesi ister**).
> Kıyıdaki testere dişi suyun değil: su kapalıyken de duruyor, zemindeki gölge haritası (ertelenen gölge işi). Tutamaçlar (2–5) elle denenmedi.


Studio ve Player, x64 Release. Yeni `.cpp`: `WaterRiverEdit`, `WaterDetailTexture`, `RtApiWaterRiverEdit`, `RiverGizmoUI` (vcxproj'lara eklendi).
`RtApiWater.h`, `WaterRiverCurve.h`, `WaterVulkanInternal.h` değişti; `RiverCurve` düzeni büyüdü. Çökme olursa önce Water dosyalarını Rebuild et.
★ Nehir ve şelale shader'ları kondu ve **eski exe ile uyumsuz** (nehir setine bağlama 8 eklendi): derlemeden önce nehirli sahne açma.

1. Boş yeni projede (`Default_Cube` silinmiş) `python scripts/test/test_water_w6d_river_edit.py` (~5 sn). Beklenen RE1–RE7 PASS.
   RE7 kalırsa nehir her noktada basamak yapıyor (eski eğri). RE2 kalırsa eklenen nokta nehri büküyor. "unknown method" = eski exe.
2. Water V4 panelinde bir nehir ekle, paneli kapat. Nehir çizgisi, kıyıları ve noktaları viewport'ta görünmeli.
   Görünmüyorsa gizmo gösterimi kapalıdır ya da paneldeki **Show in Viewport** işaretsizdir.
3. Noktaya tıkla: sarı olur, oklar çıkar. Oku sürükle: su her karede takip etmeli, bırakınca tek Ctrl+Z bütün sürüklemeyi geri almalı.
   Birden çok Ctrl+Z gerekiyorsa sürükleme sonu kaydı çalışmıyor.
4. Kıyıdaki kareyi sürükle: genişlik değişmeli. Çizgiye Ctrl+tık: nokta eklenmeli, nehrin biçimi bozulmamalı. Delete: yalnız nokta silinmeli.
   ★ Sinsi: Delete aynı anda seçili bir nesneyi de siliyorsa tuş sahipliği bozuk; nesne sayısına bak.
5. **Draw Points** aç, zemine tıkla: her tık nehri uzatmalı, Esc bitirmeli. **Follow Ground** açıkken nokta araziyi izlemeli.
   Tıklama nesne seçiyorsa `gizmo_hit` ulaşmıyor.
6. Nehir yüzeyi: köpük artık delikli dantel gibi olmalı, bulutsu leke değil. Hızlı yerde uzar, durgun yerde kaybolur. Yatak kırılmayla oynamalı,
   taşların kenarı suya bulaşmamalı. Köpük 2–3 m'de bir gözle görülür tekrar ediyorsa ölçekler ayrılmalı.
7. Şelale: perde camsı değil sütlü olmalı, kenarı düz çizgi olmamalı. Dudağın altındaki sert yatay çizgi kaybolmalı.
   ★ Çizginin nedeni yatak kenarının ince perdeden görünmesi **sanıldı, kanıtlanmadı**; duruyorsa neden başka.
8. Keskin viraj: iç kıyıda üst üste binen üçgen ya da titreme olmamalı.
9. `python scripts/test/test_water_w6b_falls.py` ve `test_water_w6a_*` yeniden: eğri değişti, eski sonuçlar yeni eğri için kanıt değil.
10. GPU süresi: şelale sahnesinde `water_surface` önce 0,62–0,89 ms idi. 1,2 ms üstüyse köpük örneklemesi pahalı.

Çevrimdışı: `tests/water_river_flow_test.cpp` 0 hata (eğim, genişlik taşması, ekleme, 180° virajda 0/3680 katlanan üçgen). `/Zs` Studio ve Player temiz. **Ekranda hiçbir şeye bakılmadı.**
Gölge kalitesi bu partide yok (kullanıcı erteledi).

## Water W2b · suda gölge, hareket ve derinlik — IPC CANLI PASS (SM1–SM5, 12:32 exe), elle kontrol açık (Claude, 2026-12-22)

> **Sonuç:** SM1–SM5 geçti (güneşte 166,8, gölgede 52,8; RT gölge açıkken de 52,8). FSR adımı yalnız `hybrid_rayfusion_rt` katmanında koşar, test artık katmanı kendi seçer. `water_surface` şelale sahnesinde 0,62–0,89 ms, `shadow_atlas` 0,03 ms. Gözle açık: kamera kaydırırken iz, kıyıda titreme, ağaç, arazi ve bulut gölgesi.

Studio ve Player, x64 Release. `VulkanBackend.h`, `VulkanViewportBackend.h`, `RasterGpuTimers.h` ve su başlıkları değişti: **uzun derleme**.
Yarım derlenirse eski `.obj` ile yeni yapı karışır; açılışta açıklanamayan çökme olursa Rebuild al. Yeni `.cpp` yok.
★ Shader'lar kondu ve **eski exe ile uyumsuz** (yeni bağlamalar): derlemeden önce uygulamayı açma.

1. Boş yeni projede `python scripts/test/test_water_w2b_shadow_motion.py` (~40 sn). Beklenen SM1–SM5 PASS (RT gölge/FSR yoksa SM2/SM4 "SKIP").
   SM1c kalırsa gölge haritası suya ulaşıyor ama gölge düşmüyor; SM3 kalırsa `depth_merged=false` ise `water_depth_merge_*.spv` yüklenmemiştir.
2. Ağaçlı kıyı: ağaç ve arazi gölgesi kıyıdan suya kesintisiz geçmeli. Gölge kenarı dalgayla titriyorsa eğim payı az.
3. Bulutlu gökyüzü: bulut gölgesi arazide ve suda aynı yerde olmalı. Kayıksa harita merkezi yanlış.
4. TAA açık, FSR kapalı: kamerayı yana kaydır. Su kenarları yumuşak, köpük arkasında iz yok. Aynısını FSR Quality ile yap.
   Su fazla bulanıksa `raster_taa.comp` içindeki 0,09'u artır; kıpırtılıysa azalt.
5. Kıyı çizgisine yakından, kamera dururken bak: eski kıyı titremesi geri gelmemeli. Su artık TAA'dan ÖNCE çiziliyor.
6. Suyun altına in: sis ve ışık desenleri önceki gibi. FSR Quality'de su altı artık bütün ekranı kaplamalı (önce yalnız iç çözünürlük kadar alanı işliyordu).
7. Izgara, saç ve parçacıklar suyun arkasındaysa artık suyun arkasında kalır. Seçim çizgisi su altındaki nesnede kayboluyorsa söyle.
8. Maliyet: `viewport.frame_timings` içinde `water_surface` (`water_surface_fsr` kalktı). RT gölge açıkken `shadow_atlas` da çalışır: suyun bedeli budur, ölç.
9. ★ **Sinsi:** RT gölge açıkken su gölgesizse bu "güneş açısı" sanılır. `water.status` → `raster_sky.sun_shadow` `atlas` olmalı.
10. ★ **Sinsi:** `water_depth_merge` yüklenmezse hata görünmez; yalnız sis ve alan derinliği suda yatağa göre hesaplanır.

## Water W6b · şelale ve yüzen cisim — IPC CANLI PASS (WF1–WF5, 14:20 exe), görünüm ve ses açık (Claude, 2026-12-22)

> **Sonuç:** bağlı kasa y 2,06'da yüzüp 6,4 m aktı, bağsız kasa dibe battı (1,30).
> ★ İlk koşuda hiçbir cisim yüzmüyordu: `RigidBodySystem::applyFluidCoupling` merkez konumunu iki kez ekliyor, sıvıyı cismin dünya konumunun iki katında örnekliyordu. Orijinde doğru görünür, uzakta sessizce sıfır kaldırma verir. Düzeltme simülasyon sıvısındaki cisimleri de etkiler: orijinden uzak eski yüzme sahnelerinin davranışı değişir.
> Görüntüde: perde, köpük ve kasanın su üstündeki gölgesi yerinde. Dudağın altında yatay sert bir çizgi görünüyor; nedeni araştırılmadı.

Studio x64 Release. `WaterTypes.h`, `WaterRiverCurve.h`, `WaterWakeKind` değişti: su başlıklarını gören dosyalar yeniden derlenir.
Yeni `.cpp`: `WaterFalls.cpp`, `AudioWaterVoices.cpp` (proje yeniden yüklensin derse kabul et). Player projesi de üretildi.
Shader'lar iki yere kondu. Motor dışı: `tests/water_river_flow_test.cpp` 0 hata. **Şelale henüz hiç görülmedi ve duyulmadı.**
★ Eski exe yeni `water_river*.spv` ile açılır, ama köşe verisi eski olduğundan şelalesi yanlış görünür; bu bir hata değil.

1. Boş yeni projede `python scripts/test/test_water_w6b_falls.py` (~30 sn). Beklenen WF1–WF5 PASS. "exe is older" derse derleme eski.
   WF4 kalırsa ses aygıtı yok ya da zaman çizelgesi oynamıyor; WF5 kalırsa kaldırma kuvveti cisme ulaşmıyor.
2. Sahne açık kalır, şelaleye bak: dudakta camsı, aşağıda beyazlaşan ve parçalanan su; dipte köpük, halkalar, sis.
   Desen yana kayıyor ya da yatay çizgi çiziyorsa `water_fall.glsl` zaman koordinatı yanlış. Sis suyu düz çizgiyle kesmemeli.
3. Oynat'a bas ve yaklaşıp uzaklaş: yakında kalın uğultu, uzakta hafif, durdurunca sessiz. Yedi saniyede bir tekrar duyuluyorsa söyle.
4. Panel: Fall Slope, Spray, Water Sound çalışmalı; "Fall 1: … m drop" satırı görünmeli.
5. Maliyet: `perf` içinde `water_surface`. W6a'da 0,33–0,39 ms idi; şelale yakınında yeniden ölç. Sis kartları ekranı doldurunca en pahalı yer burası.
6. ★ **Sinsi:** `water_fall*.spv` yüklenemezse hata yok; şelale yalnız düz ana örtüyle, sissiz ve makul görünür.
7. ★ **Sinsi:** nehir şeridi artık derinlik yazıyor. Üst üste binen iki nehirde ya da nehir–göl ağzında arkadaki su kaybolabilir.

## Water V4 · terrain nehirleri çoğalıyordu — IPC CANLI PASS (13/13, 12:32 exe) (Claude, 2026-12-22)

Studio ve Player, artımlı: yalnız `TerrainNodesV2.cpp`. Başlık, proje ve shader değişmedi.
Terrain graph'ı her Evaluate'te ve her proje açılışında Water V4 listesine yeni bir nehir takımı ekliyordu (2 → 4 → 6 → 8).
Artık düğümler kayıtlı kimliklerini koruyor, yayınlayan düğüm eski gövdeyi güncelliyor, artık gövdeleri siliyor.

1. Yeni, boş projede `python scripts/test/rt_terrain_water_reopen_ipc.py` (~20 sn; başka proje açıp kapatır).
   Beklenen 13/13 PASS. 10:59 exe'si TW2, TW4 ve TW5'te kalıyordu (bilerek denendi).
   - TW3/TW6 kalırsa nehrin Water V4 ayarları Evaluate'te ya da açılışta kayboluyor.
   - TW7 kalırsa nehir mesh'i açılışta siliniyor: eski ve yeni nehir artık aynı adı taşıyor.
2. `python scripts/test/rt_property_keys_save_ipc.py` yine PS1–PS4 PASS olmalı.
3. ★ **Sinsi olan:** önceden çoğalmış bir projeyi aç. Fazla gövdeler kendiliğinden gitmeli ve kalan gövde **en son**
   takım olur. Eski takımda elle yapılmış V4 ayarı varsa uyarısız kaybolur; bir kez gözle bak.
4. Göl yolu aynı düzeltmeyi aldı ama testte göl yok. Göllü bir projeyi iki kez aç–kaydet, `water.list` sayısı sabit kalmalı.

## Animasyon · malzeme, dünya, terrain ve su anahtarları IPC'de — IPC CANLI PASS, panel elle açık (Claude, 2026-12-22)

**10:59 exe'siyle boş sahnede:** `rt_property_keys_playback_ipc.py` 22/22 PASS, `rt_property_keys_save_ipc.py`
PS1–PS4 PASS. Kalan: yalnız madde 2 (panel anahtarı ile IPC okuması aynı mı) elle bakılmadı.

Studio x64 Release, artımlı. **Yeni .cpp dosyaları var: Visual Studio projeyi yeniden yüklemeyi sorarsa kabul et.**
`RtApiAnimation.h` ve `KeyframeSystem.h` değişti; ikincisi `scene_data.h` üzerinden çok dosyayı,
Player'ı da, yeniden derletir (struct düzeni aynı). Shader değişmedi.
Yeni metotlar: `anim.list_keyable`, `anim.insert_property_key`, `anim.remove_property_key`, `anim.list_property_keys`.

1. Yeni boş sahnede `python scripts/test/rt_property_keys_playback_ipc.py` (~20 sn). Beklenen PK1–PK9 PASS.
   - "old binary" derse exe eski.
   - PK2/PK3 kalırsa ekleme, listeleme ya da silme yanlış; oynatma sonuçlarına güvenme.
   - PK4 kalırsa panel kapalıyken anahtar hiç uygulanmıyor (`applyKeyframesAtPlayhead`).
   - PK6–PK9'dan biri kalırsa yalnız o türün oynatması bozuk; satır kaç ayrı ara değer okunduğunu yazar.
   - PK9 "NOT TESTED" derse nehir yüzeyi oluşmadı; su sınanmadı, geçmiş sayma.
2. Panelden dört türe birer anahtar ekle, `anim.list_property_keys` ile oku: değerler panelde görünenle aynı olmalı.
3. ★ **Kayıt düzeltmesi:** su anahtarları ve dünya `atmosphere_intensity` anahtarı projeye yazılmıyordu, artık yazılıyor
   (`KeyframeSystem.h`; motor dışı test `scripts/test/build_keyframe_json_test.bat` PASS). Yeni, boş projede
   `python scripts/test/rt_property_keys_save_ipc.py` (~10 sn; başka proje açıp kapatır). Beklenen PS1–PS4 PASS.
   PS2 kalırsa anahtarlar dosyada kayboluyor; PS2 geçip PS3 kalırsa su yüzeyi açılışta başka kimlik alıyor.
   Eski projelerde kaybolmuş anahtarlar geri gelmez.
4. ★ Su anahtarları yalnız V3 yüzeyleri sürer. Water V4 gövdesi için metot açık hata verir.

## Katı model kütüphanesi, parti 2 ve gruplar — CANLI (12:32 exe, ML1–ML23 23/23), elle kontrol kaldı (Claude, 2026-12-22)

Studio x64 Release. Yeni dosya yok. `scene_ui.h` içinden üyeler silindi: onu gören ~160 dosya yeniden derlenir. Shader değişmedi.
Motor dışı: `build_model_library_test.bat` 86 model, 2786 üretim, 0 hata; model dili ve Boolean testleri 0 hata.
★ Modeller `x64/Release/assets/models` içine kondu. **Eski exe** `rock`, `jitter`, `glass`, `floor` `&`, `helix`, `hull`, `top` bilmez; bunları kullanan modeller onda hata verir.

1. Yeni, boş projede `python scripts/test/rt_model_library_ipc.py --reopen`. Beklenen ML1–ML23 PASS.
   ML21 kalırsa cam malzemesi oluşmuyor. ML22 kalırsa exe eski ya da model dosyaları eksik.
2. `python scripts/test/rt_mesh_boolean_ipc.py`: beklenen 16/16 (küreyi tam ortadan kesme düzeltmesi bu derlemede).
3. Modeling sekmesi, Model Library: karta **çift tıkla**, nesne eklenmeli. Kartı **sahneye sürükle**: yeşil kutu yüzeyi izlemeli,
   bırakınca tabanı oraya oturmalı. Panelin üstüne bırakınca bir şey eklenmemeli. Ctrl+Z tek adımda geri almalı.
4. Kaya, tuğla duvar ve pencereyi ekle, Model Settings'ten Variation, Rows, Panes oynat. Camın arkası görünmeli.
5. Add > Mesh: "Procedural Generator" gitti. "Grains / Crystals..." Modeling sekmesindeki bölümü açmalı;
   simülasyon panelindeki "Create Grain / Crystal Library..." düğmesi de aynı yere gitmeli.
6. Kartlar gruplara ayrıldı (Basic açık, diğerleri kapalı gelir). Arama yapınca eşleşen gruplar açılmalı, arama silinince eski hâline dönmeli.
7. Panel açıkken `x64/Release/assets/models/<grup>/` içine bir `.model` kopyala ya da birini düzenle: ~2 sn içinde kart kendiliğinden gelmeli.
8. ★ **Sinsi:** ölçüyü değiştirip kartı sürüklersen seçili ölçüler gelmeli. Varsayılan boyda geliyorsa sürükleme kartı yeniden seçiyor demektir.

## Katı model kütüphanesi, parti 1 — IPC CANLI PASS, panel açık (Claude, 2026-12-22)

**10:59 exe'siyle ML1–ML18 18/18 PASS**, kaydet-aç dahil. Madde 1 bitti; 2–4 elle bakılacak.

Studio x64 Release, Boolean ve model dili partileriyle aynı derlemede. **Yeni .cpp: `RtApiModelLibrary.cpp`,
`ModelLibraryUI.cpp`; proje yeniden yüklensin derse kabul et.** `ProjectManager.cpp` Player'da da derlenir. Shader değişmedi.
Motor dışı: `scripts/test/build_model_library_test.bat` 27 model, 453 üretim, 0 hata.

1. Yeni, boş projede `python scripts/test/rt_model_library_ipc.py --reopen` (geçici klasöre kaydedip açar).
   Beklenen ML1–ML18 PASS. "model.library is not there" derse exe eski. ML1 kalırsa `x64/Release/assets/models` eksik.
   ML17 kalırsa metin projeye yazılmıyor: mesh gelir ama ölçüleri değiştirilemez.
   ML16 `my_models/ml_test.model` bırakır; silinebilir.
2. Panel: Add → Mesh → Model Library... Modeling sekmesi açılmalı, kartlarda resimler birer birer gelmeli.
   Resim yok ama ad varsa küçük resim işi başarısız.
3. Bir flanş ekle, Model Settings'te ölçü sürükle: fare bırakılınca şekil yenilenmeli, tek Ctrl+Z geri almalı.
4. Kapalı bir nesne seç, silindirde "Add as Cutter", yerleştir, nesneyi yeniden seç, Edit Mesh → Boolean: kesici hazır gelmeli.
5. ★ **Sinsi:** Boolean'la ya da elle düzenlenen modelde ölçü değiştirmek düzenlemeyi siler; panel uyarır ve düğme ister.
   Uyarı çıkmadan yenileniyorsa hash karşılaştırması bozuk.
6. ★ **Sinsi:** `basic` ve `profiles` metre, `parts` milimetre kullanır. Flanş sahnede 14 cm'dir; "görünmüyor" sanılabilir.

## Mesh Boolean aracı — CANLI (12:32 exe, 16/16; ortadan kesme düzeltmesi dahil) (Claude, 2026-12-22)

**10:59 exe'siyle MB1–MB6 ve MB9–MB13 PASS.** Motorun küresini tam ortasından (x ekseni) kesmek reddediliyordu:
"12 degenerate triangles". Sebep: küredeki bir köşe sırası düzlemi birkaç nanometre ıskalıyor. `MeshBoolean.cpp` düzeltildi,
motor dışı test 0 hata; **artımlı derleme gerekir**. MB7 testin kendi hatasıydı (bıçak şekli tamamen kapsıyordu), düzeltildi.
MB14 yeni: küre, silindir ve torus üç eksende yarıya bölünür. Eski exe'de MB8 ve MB14 FAIL verir.

Studio x64 Release, artımlı; model dili partisiyle aynı derlemede. **Yeni .cpp dosyaları var: Visual Studio projeyi
yeniden yüklemeyi sorarsa kabul et.** Player'da `StudioOnlyIpcHost.cpp` ve `FlatMeshGeometryCommand.cpp` değişti.
Shader değişmedi. Motor dışı test (`scripts/test/build_mesh_boolean_test.bat`) 0 hata.

1. Boş sahnede `python scripts/test/rt_mesh_boolean_ipc.py` (saniyeler). Beklenen MB1–MB14 PASS.
   "mesh.boolean is not there" derse exe eski. MB7 kalırsa motorun primitifi kapalı sayılmıyor demektir.
2. Panel: iki küpü iç içe koy; önce kesiciyi, sonra Ctrl ile kesilecek olanı seç (son seçilen hedef). Modeling sekmesi →
   Boolean → Apply Boolean. Oyuk görünmeli, kesici gizlenmeli. Tek Ctrl+Z ikisini de geri getirmeli.
3. Farklı malzemeli iki nesne: oyuğun yüzü kesicinin, kalanı hedefin malzemesinde olmalı; Vulkan RT'de de bak.
4. Boolean'dan sonra aynı nesnede Tab ile edit moduna gir. Kafes yeni şekli göstermeli.
   Eski şekil gelirse `base_mesh_cache` bayat; ilk düzenleme kesimi sessizce geri alır.
5. ★ **Sinsi olan:** hedefteki boya maskesi, ikinci UV gibi ek köşe verileri kesimde **düşer**. Hata yok, yalnız uyarı
   satırı var ("per-vertex data of the target was dropped"). Boyalı nesnede ara.
6. ★ Kaydet, kapat, aç: kesilmiş mesh ve gizli kesici durmalı. Bakılmadı.

## Model dili F1, üçüncü derleme · konik boru ve yay — IPC CANLI PASS (Claude, 2026-12-22)

**10:59 exe'siyle MG1–MG14 14/14 PASS.** Açık: madde 4 ve 5.

Studio x64 Release, artımlı: yalnız `ModelGen/Operators.cpp` ve `ModelGen/Build.cpp`. Proje, başlık ve shader değişmedi.

1. Boş sahnede `python scripts/test/rt_model_gen_ipc.py` (~10 sn). Beklenen MG1–MG14 PASS.
   Yalnız MG14 kalırsa exe eski.
2. **Önceki partiden açık:** bir model kur, kaydet, kapat, aç. Mesh, malzeme ve yer durmalı. Metin artık projede saklanır (kütüphane partisi).
3. ★ **Sinsi olan:** `at=` artık `extrude`, `revolve` ve `pipe`'ı **ortalar**, eskiden yalnız kaydırırdı.
   Bu üçünü `at=` ile kullanan eski metin hatasız kurulur ama parça başka yerde durur.
4. ★ **Önceki partiden, bakılmadı:** `validateFlatMesh` 0,3 mm altı üçgenleri artık kabul ediyor; bevel,
   inset ve `scene.create_mesh` önceden reddettiği çok küçük üçgenleri geçirebilir.
5. Sonra yalnız sandalye için token ölçümü (SEMANTIC_GEOMETRY_COMPILER.md §17–§18).

## Timeline · oynatma panel çiziminden ayrıldı — IPC CANLI PASS, elle kontrol açık (Claude, 2026-12-22)

02:36 exe'siyle, yalnız Default_Cube olan yeni sahnede:
`rt_timeline_playback_panels_closed_ipc.py` TP1–TP5 PASS (kapalı ve açık panel 23,9 kare/s, hedef 24, döngü 78–97 tur/s,
NOTE yok); `rt_test_simulation_transport_ipc.py` 8/8 PASS; kapalı panelde anahtarlı nesne konumu 0 → 2,4 eğriyi izledi;
sekans sırasında `timeline.play` reddedildi, bitince oynatma kendiliğinden başlamadı.

1. ★★ **`render.start_sequence` anahtarlı nesneyi oynatmıyordu — düzeltme YAZILDI, DERLEME BEKLİYOR**
   (artımlı, yalnız `scene_ui_animation.cpp`). `SceneUI::processAnimations` sekans kaydında artık çalışır,
   ama sekans karesi başına **bir kez**. Yeni boş sahnede `python scripts/test/rt_sequence_keyed_object_ipc.py`
   (~20 sn), beklenen SQ1–SQ4 PASS. SQ2/SQ3 kalırsa nesne hâlâ donuk ya da exe eski.
   SQ1 zaman aşımı: birikim her karede sıfırlanıyor, sekans bitmiyor.
   Ardından arayüzden, **ışık ve kamera anahtarlı** kısa bir animasyon dışa aktar: hareket etmeli ve bitmeli
   (bu ikisi testte yok).
2. Panel açıkken elle: Play, Pause, Stop, Loop, oynatırken sürükleme, Start/End/Frame kutuları.
   Stop başlangıç karesine dönmeli ve nesneler o karenin pozunu almalı.
3. Malzeme, dünya, terrain ve su anahtarları: artık IPC'den sınanıyor, en üstteki maddeye bak.

## VEG · 22 Aralık canlı sonuç ve sonraki kontrol

West Himalayan Spruce artık gerçek kart çiziyor. Renk kabulü açık.
Nishita, güneş yüksekliği 15°, azimut 170°, kamera (200,14,−d), hedef
(200,14,0), 1680×945, tek seed 1 örneği. Sabit kamerada her seviyeyi zorla.
İki gizli kare arasındaki değişim <10 ve arka plandan fark >18 olan hedef
piksellerinde ekran Y ortalaması (0–255, doğrusal ışık ölçümü değil).

| d (m) | Geçiş | Y |
|---|---|---|
| 160 | LOD0 → LOD1 | 64,1 → 61,3 |
| 410 | LOD1 → LOD2 | 66,1 → 67,1 |
| 2500 | LOD2 → kart, önden ışık | 90,2 → 158,3 |
| 2500 | LOD2 → kart, kamera +Z, ters ışık | 104,7 → 113,2 |

75 m'de önden ve arkadan LOD2 örtüşmesi %94,7 ve %96,8. 2500 m'de
`python -B scripts/test/rt_plant_card_visibility.py GRUP_ADI --radius 32`
ile yalnız merkez ölçülmeli. Tüm kareye yayılan ızgara ve ikinci ağaç
ölçümü bozuyor. Önden ışıkta iki tekrarda 42 → 11 ve 41 → 8 piksel.
Auto 2000 m'de 38934 üçgen, 2600 m'de 2 üçgen. Kamera +Z'de 2600 m
sabitken güneş azimutu 170 → 350 → 170 kartı belirgin → soluk → belirgin
yaptı. Sonraki incelemede kartın düzlem normalinden gelen speküler bileşeni,
gölgeyi ve atmosferi ayrı ayrı sınayın. Sebep henüz ayrıştırılmadı.

Parti 20 30/30, Parti 21 30/33. PttGrow.cpp genel oval taç düzeltmesi
sonrasında Lombardy seed 1/7/42 toplam üçgen hedefi 119948/119772/120176.
Yeni Studio ile `python -B scripts/test/test_vegetation_catalog.py` tekrarla.
`test_plant_growth.py` mevcut derlemede geçti. UI, Player ve kayıt/aç açık.

## VEG · 22 Aralık · Önceki paket için kontrol tarifi

Studio ve Player x64 Release. Recipe.h, VegetationBuild.h ve önceki
VulkanBackend.h bağımlıları yeniden derlenir. Shader değişmedi.

1. Önce aşağıdaki West Himalayan Spruce piksel testini yap. Aydınlatma
   sabitken kartın iki yönde görünmesini ve ters ışıkta rengini değerlendir.
2. Harici terminalde `python -B scripts/test/test_vegetation_catalog.py`.
   94 ağaç + 14 yerel bitki ve son 21 tür için 63 tohum karşılaştırması.
   Breadfruit lobları, White Alder ve Chinese Tallow Tree kenarları,
   Camphor Tree damarları, American Beech ve Lombardy siluetini kontrol et.
3. `python -B scripts/test/test_plant_growth.py` ile yaş, yarıçap, yıllık
   boy, üç kalite düzeyinde sınırlar, geçersiz giriş ve eski tarifi sına.
   İki IPC testi de save=False kullanır.
4. [Editör kontrol listesi](VEG_EDITOR_PARITY.md) ile Grow/Pause, Step,
   Pin A, Undo, yaş sıfır, hacim sınırı, dal seçimi, dar/geniş panel,
   kayıt/aç, bağlı scatter ve Player kontrollerini tamamla.
5. Kullanıcının bağımsız C++ parite çalıştırması için
   `scripts/vegetation/run_asset_test.ps1 -PineParity -BroadleafParity -OvalParity -CompoundParity -SpruceParity`.
   Eski 227 örneğe 63 örnek eklendi. Yeni toplam hedef 290.

## VEG · Önceki kart ve renk bitleri kontrol tarifi

VulkanBackend.h düzeltmesi Studio'da doğrulandı. Shader değişmedi.
Fiziksel gökyüzü ve aşağıdaki tek ladin düzeninde 75 m ve 2500 m için
`python -B scripts/test/rt_plant_card_visibility.py GRUP_ADI` çalıştır.
Önce ve malzeme tablosunu yeniledikten sonra kontrol et. Durgun sahnede
iki gizli kareyle değişken pikselleri ele. En az 40 LOD2 pikseli,
en az %20 örtüşme ve en fazla 3 kat kart alanı ilk görünürlük kontrolüdür.
Ardından kart kesimini, ters ışığı ve renk geçişini gözle değerlendir.
Eski derlemede 75 m'de 62337 LOD2 pikseli, 2500 m'de 41 piksel ve
ikisinde de %0 örtüşme vardı. Ayrı bir 75 m ölçümünde kanal farkı >30
iken LOD0/1/2 ekran parlaklığı sırasıyla 95,71 / 92,47 / 88,62 oldu.

## VEG · Parti 19 · Studio kataloğu ve önizlemeler geçti

Canlı 87 tür ve 21 huş/tohum çifti geçti. İlk Silver Birch görüntüsü
parametreler geri verilince bayt düzeyinde aynı. Açık taslağa dokunulmadı.
Gerçek Undo, Erman’s Birch kayıt/aç ve Player kontrolü bekliyor.

1. Yeni Studio açıkken harici terminalden
   `python -B scripts/test/test_vegetation_catalog.py` çalıştır.
   73 ağaç ve 14 yerel bitki beklenir. Ad sırasını, Erman’s Birch
   içindeki U+2019 işaretini, 1/7/42 tohumlarında yedi huşun sınır,
   yaprak ve geometri istatistiklerini doğrula. Test save=False kullanır.
2. Silver Birch seed 1 tek gövde, 15175 yaprak, 153944 üçgen olmalı.
   Droop 0,72 ve Peel Amount 0 ile sarkmayı ve kabuk şeritlerinin kalkışını
   kontrol et. Geri al ve ilk görüntüye dönüldüğünü doğrula.
3. Paper ve River Birch'te iki ek gövde aynı tabandan çıkmalı. River'da
   sıcak alt kabuğu, Gray ve Downy'de genel kabuk dokusunu karşılaştır.
   Erman’s Birch seçimini kayıt/aç sonrasında ve Player'da doğrula.
   Önceki uzak kart hatasını aşağıdaki ayrı kabulde izle.

## VEG · West Himalayan Spruce · Uzak kart görsel kabulü başarısız

Studio Vulkan Material Preview, 1680×945, FOV 40°, seed 1, tek bağlı
scatter örneği, ölçek 1, Y dönüşü 0, rüzgâr kapalı. Hedef (200,14,0),
kamera (200,14,−d). Aynı mesafede özel eşiklerle seviyeyi zorla.
LOD1/LOD2/proxy/cull sırasıyla ilk 0, 1, 2, 3 veya 4 eşiği 4096,
kalanları 0 yap. Tamamen gizli kareyi arka plan al. Merkezde kanal
farkı 18'i aşan piksellerin ortalama ekran RGB değerlerini karşılaştır.

| Mesafe | Geçiş | Piksel sayısı | Ortalama RGB |
|---|---|---|---|
| 160 | LOD0 → LOD1 | 17656 → 17698 | 60/84/63 → 55/80/59 |
| 410 | LOD1 → LOD2 | 2778 → 2728 | 71/95/76 → 66/91/71 |
| 2500 | LOD2 → kart | 79 → 0 | 105/119/110 → görünmüyor |

LOD0/1/2 üçgenleri 160528/81802/38934. Yüzeyin iki üçgeni hariç.
İlk iki geçişte küçük koyulaşma var. 2500'de proxy_triangles=2,
gizlenmiş kareye göre en büyük kanal farkı 1. Yakında zorlanan kart da
görünmedi. Auto'da 2000'de LOD2, 2600'de kart seçildi. Rüzgâr aç/kapa
ile plants 1/0 oldu. Görsel hareket ve Player kabulü açık.
check_plant_card.py, check_vegetation_bands.py ve RTX 3060 üzerinde
check_plant_card_cull.py geçti. Önce gerçek kart çiziminin derinlik,
malzeme, atlas alfa ve vertex verilerini kontrol et. Tekrar testinde
gizli kareden farklı bir ağaç silueti ve kök hizası aranmalı.

## VEG · Parti 16–18 · Canlı IPC geçti, sahne ve Player kabulü açık

1. Açık Studio'da `python -B scripts/test/test_vegetation_catalog.py`
   80 türle geçti. Orbit, A/B, kalite ve dal üretimi de geçti. 14 yeni
   türün önizlemeleri incelendi. Dört destek köklü taban Spanish Cedar'dan
   genişti. Needle Bundle 2 ve geri alma IPC ile geçti. Ana sahnede aşağıdaki
   kontrolleri panel üzerinden tekrarla. 320 px önizleme kabuk pullarını,
   iğne yassılığını ve yaprakçık saplarını kesin kabul etmek için yetersiz.
2. Conifer filtresinde West Himalayan ve Oriental Spruce iğnelerini,
   Serbian Spruce yassılığını ve yakın kabuk pullarını karşılaştır.
   West Himalayan için Needle Bundle değerini 2 yap ve geri al.
3. Tonka Bean Tree, Bigleaf Mahogany, Andean Cedar ve South American Cedar
   tabanındaki destek köklerini Spanish Cedar ile karşılaştır. Loxopterygium
   huasango yaprakçık saplarını yakından incele. Player'da aynı örneklerin
   rüzgâr, ara LOD rengi ve uzak kart geçişlerini kontrol et.
4. West Himalayan Spruce seed 1, yaw 30° için Reference/Game/Scatter
   160528/74828/40812 üçgen. Scatter önizlemesinde taç daha açık renkli ve
   dolgun görünüyor. Aynı ışık ve kamera altında gerçek LOD geçişinde renk
   sıçraması olup olmadığını kontrol et. Kalite önizlemeleri ayrı üretimler.

## Vulkan RT ilk kurulum ve CPU geçişi · x64 Release bekliyor

Önceki 43,282 sn ölçümünü kullanma. Betik Vulkan'a özel yielded ve ilk örnek
koşulunu beklerken backend CPU'ya geçmişti. Bu kayıtta en uzun kare 6,664 sn,
CPU BVH en fazla 20,71 ms, ilk Vulkan updateGeometry 4232 ms, CPU'dan dönüşte
3971 ms. Tek bir geçişin uçtan uca süresi bu kayıttan çıkarılamaz.

1. Studio x64 Release ile aynı GLB'yi yeni sahneye al. İlk Vulkan Rendered
   girişinde ilk örneği bekle. perf.list içinde accel.vulkan_rt.update_geometry
   değerini kaydet. 139 nesne ve 23 materyal ile kablo, saydam yüzey, seçim
   ve bağımsız taşıma sonuçlarını kontrol et.
2. Aynı sahnede Rendered açıkken CPU'ya geç, ilk CPU karesini bekle, sonra
   Vulkan'a dön. Her adımda backend.shutdown, backend.switch_setup,
   backend.cpu.geometry_sync, backend.vulkan.initialize, backend.scene_sync
   ve accel.vulkan_rt.update_geometry için count ve last_ms oku. İç içe
   ölçümleri toplama. İlk örneğe kadar geçen süreyi ayrı ölç.
3. Sadece kamera veya ışık değişikliğinde aynı Vulkan backend'ini yeniden
   seçmek tam geometri kurulumuna yol açmamalı. CPU modunda nesne ekleme,
   taşıma ve materyal değiştirme sonrası Vulkan'a dönünce değişiklikler korunmalı.
   Ayrı testte Material ve Rendered arasında iki kez geç. Bu ölçüm sırasında
   backend sabit kalmalı. Test artık CPU geçişini algıladığında durur.
4. Vulkan doğrulamasıyla küçük ve büyük mesh karışımı, boş sahne, GPU üretimli
   geometri, skinning ve BLAS sıkıştırma açık/kapalı yollarını kontrol et.
   Player ortak Vulkan kodunu kullanır. Shader veya kayıt formatı değişmedi.

## GLB ve Vulkan geçişleri · 21 Aralık · Studio x64 Release canlı ölçüm

MEKATRONIKA için GLB okuması 68 → 75 ms, raster hazırlığı 34127 → 950 ms,
RayFusion ilk kurulum 17528 → 2396 ms ve ilk RT updateGeometry 38723 → 4232 ms.
139 nesne, 23 materyal ve 215361 üçgen korundu. Parça sayısı 12509 → 1539.
İki dönüşte de raster günlükleri early-out gösterdi. perf.list raster sayacı
önbellek kontrolünü de sayar. RT updateGeometry sayısı 1, RayFusion builds 2
olarak kaldı. İlk dönüşte bir TLAS senkron yenilemesi oldu. Player ve sentetik
seçim / düzenleme turu ayrıca doğrulanmalı.

- VulkanBackend.h imza değişimi Studio ve Player'da geniş yeniden derleme yapabilir.
  Shader ve proje dosyası formatı değişmedi.
- Studio Vulkan RT açıkken boş, kaydedilmemiş test sahnesinde dış terminalden
  `python -B scripts/test/test_glb_primitive_merge.py --scene --transitions` çalıştır.
  Test iki düğümde seçim, bağımsız taşıma ve materyal başına üçgen dağılımını
  dışa aktarım üzerinden sınar. Ardından iki Material → Rendered → Material turu yapar.
  İkinci turda RT ve raster geometri kurulum sayıları artmamalı.
- Ayrı bir boş sahneye MEKATRONIKA GLB dosyasını yeniden içe aktar. Eski RTP'deki
  geometriler otomatik dönüştürülmez. Küp hariç 139 nesne, 23 materyal,
  215361 üçgen ve yaklaşık 1539 mesh beklenir. Dört saydam materyalin görünüşü,
  seçim, taşıma, geri alma, kaydet/aç ve Player görünümünü kontrol et.
- Önceki ölçümde küp dahil 12510 mesh için raster 34,13 sn, RayFusion 17,53 sn,
  ilk Vulkan RT geometri yüklemesi 38,72 sn, dönüşte RayFusion 17,34 sn.
  Yeni sürümde aynı sahneyle perf.list ve rayfusion.scene_as kayıtlarını karşılaştır.
  VRAM bütçesi ölçülemiyorsa, boş alan 2 GiB veya bütçenin dörtte birinden azsa,
  yapı 128 MiB'ı aşıyorsa ya da bellek baskısı varsa yeniden kurulum beklenir.
  Yeni nesne eklenince RT geometrisi yenilenmeli. Taşıma sonrası yeni poz
  her iki görünümde de doğru olmalı. Vulkan doğrulamasında kopya ve BLAS
  erişimi arasında yeni senkronizasyon hatası olmamalı.

## VEG · 21 Aralık · Bileşik yapraklar, Parti 15

Toplu Studio ve Player derlemesi sonrası harici katalog IPC testi altı
yeni türü üçer tohumda ve spreading sınıfında kontrol eder. Crabwood
gövde tabanındaki destek köklerini flare 1.35 ile incele. Mockernut Hickory
için terminalLeaf absent ve margin entire değerlerini dene. Değişiklikleri
geri alıp özgün şekli kontrol et. RTP açılışı ve Player'da gövde ve yaprak
siluetleri korunmalı.

## VEG · 21 Aralık · Sitka Spruce ve White Spruce

Ortak x64 Release sonrasında harici katalog IPC testiyle iki türü ve
Leaves parametrelerini doğrula. Conifer filtresinde iki ladini seç.
Sitka'da iğne demetini 2, White Spruce'ta dal sayısını 35 yap. Yakın
önizlemede iğneler, pullu kabuk ve dallar görünmeli. Düzenlemeyi geri al.
Scatter LOD ve uzak kart geçişinde siluet ile gölgeyi, RTP açılışından
sonra Studio ve Player'da aynı türün korunmasını kontrol et.

## VEG · 21 Aralık · Bileşik yapraklar

Aynı toplu Studio ve Player derlemesini kullan. Katalog IPC testi sekiz
yeni ağacın üçer tohumunu ve ortak parametre listesini de denetler.
Vegetation Studio Leaves altında Carob için tek çift ve uç yaprak,
Sweet Thorn için üç çift ve 12 ikincil yaprakçık dene. Önizleme ve
sahnedeki yaprak silueti güncellenmeli. Değişiklikleri geri alıp özgün
silueti kontrol et. RTP açılışında ve Player'da aynı görünümü doğrula.

## VEG · 21 Aralık · Ara LOD renkleri ve oval yapraklar

- Studio ve Player x64 Release ortak derleme sonunda kontrol edilecek. Bu VEG
  değişikliği yeni shader gerektirmiyor. Diğer ekiplerin shader güncellemeleri
  için kendi derleme notlarını izleyin.
- Studio açıkken harici terminalde `python -B scripts/test/test_vegetation_catalog.py`
  ile yeni ağaçların 1, 7 ve 42 tohumlarında yaprak sayısı, geometri ve sınırları
  doğrulanmalı. Two-needle Pinyon iğne yapraklı, Sacred Fig yayvan görünmeli.
- Scatter'da English Oak varyasyonunu belirginleştirip aynı ışık ve sabit rüzgâr
  ile LOD0, LOD1, LOD2 ve uzak kart arasında gez. Ara seviyelerde yaprakların
  tek renge düşmediğini ve gölgeleri kontrol et. Yalnız rengi değiştirip tekrar
  dene. RTP açılışı ve Player'da önbellek isabetinde aynı renkler beklenir.
  Normal bir scatter modelinin materyali de değişmeden kalmalı.

## Water W6a · akarsu çevresiyle etkileşiyor — DERLENDİ, RF1–RF6 PASS (2026-12-22)

Canlı ölçüldü (raster, 1680×945): pişirme 1,85 ms (60 m dere, 3 kaya); `water_surface` ortalama 0,33–0,39 ms, p95 ≤ 1,14 ms; iz adımı `water_waves` 0,008 ms, p95 0,027 ms. Kaya kuyrukları, düşen kutunun akıntıyla sürüklenen köpüğü ve su saati 3601 s'de bozulmayan desen ekran görüntüsünde görüldü.

1. **Studio'yu yeniden aç** (C++ derleme GEREKMEZ, `water_river[_mobile]_frag.spv` yenilendi; su shader'ı sıcak yüklenmez). Dalgacıklardaki açık kenarlı düz bej lekeler gitmeli, desen kafes gibi dizilmemeli. Lekeler duruyorsa eski .spv okunuyor.
2. **Yağmur:** derede ≤40 m halkalar. Henüz bakılmadı.
3. **Kendi arazindeki nehir:** paneldeki "Flow: N rocks" satırı ve Rebuild Flow. Henüz bakılmadı.
4. **Yüzen cisim:** W6b partisindeki WF5 sınıyor (`physics.set_fluid_coupling`). Kayanın çevresinden dolanması ayrıca bakılmadı.

`--drop` için zaman çizelgesi paneli açık olmalı (betik açıyor): panel kapalıyken `timeline.play` kareyi ilerletmiyor.
Bilinen sınırlar: yalnız raster; kapalı (halka) nehirde birleşme yerinde akış dikişi; Player'da mesh'e pişmiş eski su yüzeyi zemin sayılır; rüzgârsız statik bitki engel sayılabilir; akıntı dalga taşımada 6,75 m/s'de kesilir.

## Water W4b · dinamik dalgalar — DERLENDİ, WB1–WB4 PASS (2026-12-21)

Kullanıcı düşen kutunun köpüğünü canlı gördü; W4a-3 ıslak kumu da onayladı. WB5 (boşta kapanma) ve GPU maliyeti 2026-12-22'de görüldü. Henüz bakılmadı: ~2 m/s üstünde V izi, oyuncunun suda yürümesi, yağmur halkaları. Komut: `python scripts/test/test_water_w4b_wakes.py` (kamera altında su, saat Realtime).

## Water W4a-3 · ıslak kum (swash izi, kuruma) — DERLENDİ, kullanıcı ıslaklığı gördü (2026-12-21); aşağıdakiler ayrıntı kontrolü

★ **Eski exe yeni shader ile AÇILMAZ:** `material_preview*.spv` (6 varyant) artık materyal setinde **binding 32** (kıyı alanı) ve 272 B frame uniform istiyor; eski exe'nin layout'unda yok → RayFusion pipeline'ı kurulamaz/çöker. Önce derle, exe zaman damgasına bak. Değişen başlıklar: `WaterShoreField.h` (`ShoreFieldData.wetness` söküldü → su dosyaları), `WaterShoreline.h`, `WaterVulkanRenderer.h`; `VulkanBackend.h` DEĞİŞMEDİ. Yeni başlık `Viewport/RayFusionShoreBinding.h` (yalnız 2 .cpp). `closesthit.spv` + `raygen.spv` değişti → RT pipeline arka planda ~7–8 dk yeniden derlenir (`render.rt_pipeline_status` → `ready`). Su shader'ları (`water_clipmap_vert`, `water_raster_slw(_mobile)_frag`, `water_rt_displace`) yalnız ortak formül yeniden düzenlendiği için yeniden derlendi; davranış aynı olmalı.

1. **IPC sayısal (en hızlı, sahneyi değiştirmez).** Kumsallı su sahnesi açıkken: `python scripts/test/test_water_w4a3_wet_sand.py` → `PASS WS1-WS5`. Bozuksa: "no shore field" → `water.rebuild_shore`; WS4/WS5 FAIL → su saati ilerlemiyor (zaman çizelgesi duraklatılmış) ya da `surf` boş.
2. **Raster ıslak kum (RayFusion).** Kumsala bak: swash'ın çekildiği bant koyu ve parlak, birkaç saniyede parlaklık söner (film ~3 s), koyuluk ~45 s'de "nemli bant"a (%55) iner; en yüksek dalga çizgisinin üstü kuru. Her dalga farklı yere kadar ıslatır (gruplar). Bozuksa: hiç koyulaşma yok → binding 32 yazılmadı: frame uniform `shoreMeta.x` yalnız descriptor canlı görüntüyü tutuyorsa 1 olur; yazma `ensureFoliageWindDescriptors` ile birlikte yapılıyor ve o çağrı raster GPU cull hazırsa gelir. Islaklık her yerde (deniz dibinden tepeye) → `shoreMeta.y` (su kotu) yanlış.
3. **RT ile aynı yer.** Rendered (Vulkan RT) modda aynı kare: ıslak bant raster ile aynı yerde (aynı formül, `water_rt_bridge.glsl` `waterV4ApplyShoreWetness`). Bozuksa: RT'de yok → gövde kaydında `shoreWave.y`/`shoreRegion` sıfır (`waterV4ShoreBodySlot` -1).
4. **Kaya/kolon.** Sudaki kayanın dibi R yüksekliğine kadar ıslak (yalnız swash'ın çıktığı kadar). Bozuksa: kayanın tepesi de ıslak → yükseklik `hitPos.y - kot` yerine alan zemini okunuyor.
5. **Yağmurla birlikte.** Yağmur + kumsal: kum iki kez koyulaşır (yağmur ıslaklığı × swash ıslaklığı çarpılır) — bilinen sınır, abartılı koyuysa söyle.
6. ★ **Sinsi:** ıslak bant DONUK kalıyor ama makul görünüyor (zaman çizelgesi duraklatılmış ya da `shoreWave.w` faz ilerlemiyor). Kimse bug demez: 10 s izle, çizgi oynamalı. RT'de `render.start` iki farklı su saatinde farklı ıslak çizgi vermeli.


## Water W4a-2 · tırmanan kıyı dalgası, rüzgâr mirası, terrain hızlı pişirme (DERLENDİ 2026-12-21, kısmen doğrulandı)

Canlı ölçüm (kullanıcı sahnesi, raster): pişirme 460→172 ms, `terrains_sampled=1`, `triangles_used=12`; surf Hb 5,46 m, T 22,1 s (swell baskın), R 2,4 m (tavan). Su çizgisi karelerde ileri-geri gidiyor, gruplar var. Bulunan hata: kıyı "temas halkası" karada da 0,9 veriyordu → tırmanma alanının tamamı opak beyaz örtü. Düzeltildi (yalnız su tarafı + derin kenar), shader'lar iki yere kondu; su shader'ları sıcak yüklenmiyor → UYGULAMA YENİDEN AÇILINCA görülür. `render.start` 0 örnekte beklemesi bug değil: `closesthit.spv` değişince RT pipeline arka planda ~7–8 dk yeniden derleniyor (`render.rt_pipeline_status` → `ready` beklenmeli; arada kısa süre `none` görünüyor). RT doğrulandı (16 spp, su saati 40 ve 45,5 s): su çizgisi kumda farklı yerde, köpük ince ön cephe, beyaz örtü yok. Kalan: raster tarafında düzeltilmiş köpük uygulama yeniden açılınca görülecek; `test_water_w4a_shore.py` boş sahne istediği için koşturulmadı.

★ Struct'lar yine büyüdü (`GpuWaterBodyParams` 128→144, displace push 96→112, su UBO 352→368; clipmap push 128'de dolu, `waveSet` yeniden kodlandı). Tam derleme şart; eski exe yeni .spv ile UYUŞMAZ.

1. **Pişirme süresi** — `water.shore_status` → `bake.ms` ve `bake.terrains_sampled`. Test sahnesinde önceki ölçüm 460 ms; terrain artık yükseklik haritasından okunuyor, beklenen onlarca ms, `terrains_sampled ≥ 1`, `triangles` küçük. Bozuksa: `terrains_sampled=0` → terrain'in `flatMesh`'i `world.objects`'teki mesh değil (eski yol çalışır, yavaş ama doğru).
2. **Surf parametreleri** — `water.shore_status` → `surf`: `breaker_height_m` > 0, `period_s` 5–20 s, `runup_m` ≤ `runup_cap_m` (2,4). Boş `surf` = gövdenin dalga seti yok.
3. **Su kumda tırmanıp çekiliyor mu** (raster ve RT) — su çizgisi periyotla ileri-geri gidiyor, dalgalar gruplar hâlinde farklı boylarda geliyor, kıyı boyunca eş zamanlı değil. Sabit çizgi = `waveSet`/`shoreWave` sıfır gidiyor (gövde yükseltisi alan yükseltisiyle eşleşmiyor olabilir).
4. **Kıyı köpüğü titremesi** — ince köpük çizgisi en az 1–2 piksel, kenar alfası dünya-sütunundan. Kalan titreme bilinen sınır: suyun TAA hareket vektörü yok (bkz. 6).
5. **Rüzgâr mirası** — `water.update_body` ile `inherit_atmosphere:true`, sonra atmosfer rüzgârını değiştir: gövdenin `wind_speed_mps`/`wind_direction_rad`'ı 0,25 m/s / 1° adımlarla izler. ★ Atmosfer varsayılan rüzgârı 0 m/s: açınca rüzgâr denizi SÖNER (swell kalır) — bug değil.
6. ★ **Sinsi:** sahne arkasında alçak bir çukur (kıyıdan 40 m+) her dalgada su ile dolmamalı (`inland` sınırı). Dolup boşalıyorsa makul görünür ama yanlıştır.


## Water W4a · kıyı alanı sahneden pişirilir, kıyı köpüğü + titreme düzeltmesi (TAM DERLEME BEKLİYOR)

★ Struct düzenleri değişti (`GpuWaterBodyParams` 128 B, displace push 96 B, clipmap push 128 B, su UBO 352 B) ve RT set'ine binding 44 eklendi: **artımlı değil TAM derleme**. Yeni shader'lar (raygen, closesthit, su) yerlerinde; eski exe ile açmak doğrulama hatası/çökme demektir — önce exe zaman damgasına bak.

1. **Titreme (en hızlı, bağımsız).** Kullanıcının sahnesinde kıyıdaki ince su tabakasına RayFusion'da sığ açıyla bak, kamerayı yavaşça kaydır. Görmen gereken: kıyı çizgisi sabit, pikseller su↔zemin arasında kare kare zıplamıyor; su kenarı yumuşak sönüyor. Bozuksa: hâlâ titriyorsa sebep derinlik toleransı değil dalga tepesinin zemine gömülmesidir → 3. maddeye bak (sığlıkta dalga sönümü). Nehirde de aynı düzeltme var.
2. **Test betiği (boş sahne, RayFusion modu):** `python scripts/test/test_water_w4a_shore.py`. S1–S5 geçmeli. S2 satırındaki `bake ... ms`'yi not et (küçük sahnede < 50 ms beklenir). Bozuksa: S2 `last_issue` neden alanın olmadığını söyler; S3 sütun örneği kara değilse kontur (su düzlemi kesişimi) yakalanmıyor; S4 zaman aşımı = kare döngüsü pişirme servisini çağırmıyor (Main.cpp su saati bloğu).
3. **Sığlıkta dalga (görsel).** Fırtınalı bir denizde (preset ya da height_scale büyük) kumsala bak. Görmen gereken: kıyıya yaklaştıkça dalga boyu küçülür, su kıyıda düz durur; çukurlar kumu delmez. Bozuksa: kıyıda dalga tam yükseklikte = vertex shader alanı okumuyor (push `shoreRegion` sıfır) — `water.shore_status` `has_field` true mu bak.
4. **Engel köpüğü.** Suyun içine bir kaya/kolon koy (statik mesh). ~0,5 s sonra çevresinde nefes alan bir köpük halkası belirmeli; nesneyi taşıyınca halka onu izlemeli. Bozuksa: hiç halka yoksa `water.shore_status points=[[x,z]]` ile kolonun merkezini örnekle; sdf ≥ 0 değilse pişirme kolonu görmüyor (dinamik rigid body mi? onlar bilerek atlanır).
5. **RT aynı alanı okuyor mu.** Aynı sahneyi Rendered (Vulkan RT) modda render al. Kıyı ve kolon köpüğü raster ile aynı yerde, dünyaya kilitli olmalı; sığlıkta dalga düz. Bozuksa: köpük yoksa binding 44 hâlâ 1×1 boş görüntüye bağlı (`getRtDescriptors` shoreLive false) ya da gövde kaydında `shoreRegion` sıfır (kayıt yeniden paketlenmedi).
6. **Maliyet.** Terrain'li büyük sahnede (RoadValley) sahneyi aç, `water.shore_status` → `bake.ms`. Terrain'e fırça vururken her ~0,35 s sessizlikte bir pişirme olur; yüzlerce ms ise donma hissedilir → bildir (sonraki adım: pişirmeyi iş parçacığına almak).
7. **SWE kapalı.** `water.shore_status` → `swe_running: false`; GPU zamanlamasında su SWE/foam advection dispatch'i yok. Bu bilerek: W4b (hareketli cisim izi) açacak.

★ Sinsi başarısızlık: alan "geçerli" ama içinde kara yok ya da bölge yanlış yerde — su her yerde açık deniz gibi davranır, kıyıda köpük yok, dalga tam boy. Görüntü makul durur, kimse bug demez. `water.shore_status` → `bake.land_nodes > 0` ve kıyıdan alınan bir örnekte `sdf` işaret değiştiriyor mu, ona bak.

## Water W2a · RayFusion suyu gök ve güneşi sahneden alır (DERLENDİ, CANLI — kullanıcı onayı 2026-12-21)

⚠ Yeni `water_raster_slw*`/`water_river*` .spv'leri x64/Release'te; binding 5/3 ekliyorlar.
Yeni C++ derlenmeden ESKİ exe ile su içeren sahne açma (pipeline düzeni uyuşmaz,
su çizilmez ya da sürücü hatası). Derlenecek: `WaterVulkanRenderer.cpp`,
`VulkanViewportBackend.cpp`, `RtApiWater.cpp` (+ `WaterVulkanRenderer.h`'yi içeren her şey).

1. Hızlı/bağımsız: `water.status` → `raster_sky.source`. Physical Sky ya da HDRI
   sahnede birkaç kare sonra **"ibl"** olmalı. "fallback" kalıyorsa IBL hiç hazır
   olmuyor (material_preview_ibl.spv?) ve deniz gökyüzü rengini yine almaz.
   `sun_radiance` = güneş ışığının renk × şiddeti olmalı.
2. Öğle, RayFusion: deniz koyu mavi/yeşil, gök yansıması ufka doğru açılır, güneş
   parıltısı dar ve parlak. Bozuksa: deniz düz gri/siyah → binding 5 bağlanmamış ya
   da `skyEnv.x` 0 (HDRI şiddeti); tüm deniz beyaz/yanık → ışık şiddeti ölçeği
   (önce `sun_radiance`'a bak).
3. Gün batımı (güneşi ufka indir): gök yansıması turuncu/kızıl, arazi ile aynı ton.
   Köpük beyaz değil, gelen ışığın renginde.
4. Güneş battıktan sonra: deniz koyulaşır, parıltı yok, köpük sönük. Hâlâ gündüz
   mavisiyse yeni .spv yüklenmemiş (exe/shader tarihine bak).
5. Su altından bakış: Snell penceresi gökyüzünün renginde; gece karanlık.
6. Nehir varsa: aynı gök rengi, gece karanlık.
7. ★ Sinsi arıza: `source=fallback` iken deniz gün batımında da "makul" loş mavi
   görünür — gök rengi YOK ama kimse fark etmez. Resme değil `raster_sky.source`'a bak.
8. Kalibrasyon (hata değil, karar): öğlen deniz araziye göre çok parlak/koyu ise
   gövdenin `scatteringRgb`'si ilk kez gerçek ışıkla buluşuyor; söyle, ayarlarız.

## Water W3a · path tracer okyanusu (DERLENDİ, görsel onay 2026-12-21 — kalan yalnız sayısal test)

Derleme gerekmez. Boş su dünyalı sahnede, Vulkan RT seçiliyken:

1. `python scripts/test/test_water_w3a_rt.py` (R1–R4). Görmen gereken: alt yarının
   %50'den fazlası okyanusla değişir; `water.rt_status` 1 gövde, `waves_live` ve
   `displace_ready` true, `prepass_count` > 0, `last_issue` boş; aynı zamanda ikinci
   render prepass eklemez, yeni zaman ekler ve görüntüyü değiştirir.
   Bozuksa: R1 düşerse ızgara TLAS'ta yok (B1); R3 "aynı zamanda prepass koştu"
   derse durağan deniz her karede birikimi sıfırlıyor.
2. ★ Sinsi arıza: `waves_live=false` iken deniz yine makul görünür (RT cihazı 1×1
   düz dummy'yi bağlar, ızgara düz ama dielektrik yansıma "su" gibi durur). Resme
   değil sayaca bak.

## VEG · tek x64 Release derlemesi için toplu kabul

ScatterLod.h ve VegetationAsset.h değişti. Özellikle InstanceManager üzerinden
geniş yeniden derleme beklenebilir. Önceki VEG işlerini aynı Studio ve Player
derleme turuna dahil edin. PlantSourceIO.h da değişti. Yeni isteğe bağlı
vegetation.card_material ile aşağıdaki vertex ve fragment varyantları birlikte gerekir.

1. Son test turunda vegetation_scatter_lod_test.cpp, vegetation_asset_test.cpp
   ve aşağıdaki proxy testini çalıştırın. Özel eşiklerde LOD1 96, LOD2 0,
   proxy 180, cull 160 için etkin değerler 96, 0, 96, 96 olmalı. Eşit
   eşiklerde ara seviye görünmeyebilir. Auto geçerli kutuda eski yarıçapı
   kullanmalı. Eksik kutuda izdüşüm düzeltmesi kapalı kalmalı.
2. View içinde Card mip değerini klavye ve fareyle 0–5 arasında değiştirin.
   Dar ve geniş panelde tek kart ve atlası karşılaştırın. 0'a dönünce ilk
   görüntü aynı olmalı. Reçete, sahne, LOD0 ve seçili yön değişmemeli.
3. Dış IPC ile test_vegetation_orbit.py çalıştırın. Meşe, çam ve söğütte
   sekiz açı için alfa ≥128 piksel oranını ilk seviyeye göre karşılaştırın.
   5 px kartta tek piksel 4 yüzde puanıdır. GPU kart geçişini bu ölçümle
   kabul etmeyin.

### Sekiz yönlü çalışma zamanı kartı

- SPIR-V derleme ve dağıtımı tamamlandı. Vulkan 1.2 için 12, Android 1.1
  için 8 çıktı doğrulandı. Kaynak, x64/Release/shaders ve shaders_vk11
  klasörlerindeki 32 kopyada SHA-256 ve spirv-val geçti. Vertex tarafında material_preview,
  material_preview_skinned_motion, material_preview_shadow ve
  material_preview_depth_prepass var. Fragment tarafında material_preview_frag,
  material_preview_covered, material_preview_sphere_frag, material_preview_shadow_frag
  ve masaüstünde bu dördünün _pages64 sürümleri var. Eski fragment kodu üst bitleri
  malzeme indeksine katabilir. Eski ve yeni SPV'leri karıştırmayın.
- check_plant_card.py, check_raster_motion.py, check_leaf_cost.py ve
  check_vegetation_bands.py geçti. RTX 3060 üzerinde ayrı compute denemesinde
  1.440 açıda renk ve sentetik alfa maskeleri, GPU yayı ve sabit kök kontrol edildi.
  C++ testleri /Zs ile sözdizimi kontrolünden geçti, yürütülmedi.
- [Parti 10](VEG_MIP_ALPHA_LOSS_BATCH.md) referansında Aleppo Pine, seed 42,
  315° ve 12×12 hücrede %24,8716 kapsam kaybı var. Bu aday referansını yerel
  kart sonucu saymayın. Canlı kontrolde seyrek taçlı Scots Pine'a da bakın.
- Yeni boş projede test_vegetation_scene.py scatter senaryosuyla ilk ekleme,
  düzenleme, undo/redo, bağımsız kopya ve RTP yeniden açılışında card_material
  ve ortak dokuları karşılaştırın. İlk karede malzeme tablosu yenilenmeli.
- Material Preview ve Player'da asimetrik bir bitkiyi 0° ve 90° dönüşle
  yerleştirin. Uzak LOD'da iki üçgen/örnek beklenir. +Z'den +X'e ilerleyen
  kamerada yönler 0, 1, 2 olmalı. 22,5° sınırının iki tarafını, 337,5° sarımını,
  ortografik panı, eşit olmayan ölçeği ve üstten görünümü inceleyin.
  Derinlik ön geçişi açık/kapalı siluet aynı kalmalı. Alfa boşlukları
  arkasındaki yüzeyi kapatmamalı. Güneş ve yerel ışık gölgelerini ayrı sınayın.
- 11,25°–33,75° ve 326,25°–348,75° aralıklarını yavaşça tarayın. İki yön
  arasında ani siluet değişimi, komşu hücre sızıntısı ve sabit kamerada
  titreşim olmamalı. Merkez açı ile karışım bandının GPU sürelerini karşılaştırın.
- Rüzgârı açıp yönü değiştirin ve gücü sıfırlayın. Taç hareketi mesh ile
  aynı yayı izlemeli, kök kaymamalı. GPU rüzgârını kapatınca yeni bir CPU
  salınımı başlamamalı. Yay kaydı olmayan kısa kart sabit kalmalı.
  Kamera ve rüzgâr birlikte hareket ederken TAA izi ve gölge ayrışmasını izleyin.
- Eski RTP ve eksik kartta profil geri dönüşünü, Solid/Matcap'te kenardan
  görünürlüğü, mip sızıntısını ve kamera hareketinde iz kalmasını gözleyin.
  Sekiz çekimin sahneye ekleme süresine ve ortak RTP boyutuna etkisini ölçün.

## Uzak proxy ve sekiz yönlü atlas kabulü

Son toplu testte tests/vegetation_proxy_uv_test.cpp ile karışık malzeme,
boş dilim ve eksik UV davranışını sınayın. Uzak proxy üçgen sayısı geçerli son
LOD seviyesinden yüksekse otomatik ekran geçişi oluşmamalı. Dar ve geniş panelde,
desteklenen ölçeklerde klavye ve fare ile View içindeki atlası açıp kapatın.
0° ile başlayıp 45° adımlarla ilerleyen sekiz yön aynı ölçekte görünmeli.
Tek yön görünümüne dönüş açıyı korumalı. Geçiş ve iptal reçeteyi değiştirmemeli.

## VEG son toplu kabul · scatter LOD ve impostor

Kullanıcı testleri sona bıraktı. Studio ve Player x64 Release artımlı derlemeden
sonra aynı kamera ve seed ile ilk oluşturma ve ikinci yüklemeyi ayırın.
Önbellek v4 ilk geçişte yeniden oluşur. English Oak, Scots Pine ve Weeping Willow
LOD0 çıktılarını koruyun. Flat Lawn, Daisy, Compact Boxwood ve Sword Fern için
sahne, GLB, RTP ve bağlı scatter renklerini LOD0/1/2 ve uzak proxy'de karşılaştırın.
Özellikle gövde ve petalin aynı yükseklik bandına girdiği yerleri inceleyin.
İmpostor önizlemesinde 10° ve 20° aynı, 30° farklı, 360° ve 0° aynı kartı
göstermeli. Aynı kart içindeki sürükleme yeni önizleme işi başlatmamalı.
Sekiz yönlü önizlemeyi çalışma zamanı proxy geçişiyle ayrı değerlendirin.

## Reçete kurtarma kabulü

Studio x64 Release derlemesinden sonra dış terminalde
`python scripts/test/test_vegetation_repair.py` çalıştırın. Test yalnızca kendisinin
oluşturduğu benzersiz Daisy paketini ve yedeğini kullanır. Panel taramasının
bitmesini bekleyin. İlk tarama sonrası kapat/aç ve önayar kurtarma turunu da
yalıtılmış kütüphanede deneyin. LOD ölçümü için Pillow kurulu ortamda
`python scripts/test/bench_vegetation_lod.py` çalıştırın. Çıktıda skipped boş
olmalı. Siluet, üçgen, bellek ve süreyi birlikte değerlendirin.

Yalıtılmış test kütüphanesinde ilk kayıt, üzerine kayıt, eski kaydın yedeklenmesi,
tek dosya ve tüm Generated klasörü kaybını sınayın. Mevcut dosyaların zaman ve
içerikleri değişmemeli. Uyumsuz sürüm, yanlış isim, bozuk JSON ve kaynak çakışması
açıklanmalı. Yeniden tarama işlemsiz kalmalı. Saved plants içinde dar/geniş dock,
DPI, klavye ve fareyle yeniden tara, iptal et, durum ve hata metinlerini denetle.

## Parti 1–4 kabul ölçütleri

Studio x64 Release artımlı derleme. Recipe.h ve VegetationBuild.h değiştiği
için Vegetation bağımlıları yeniden derlenir. Shader değişikliği yok.
Geliştirici PowerShell oturumunda `scripts/vegetation/run_branch_overlay_test.ps1`
ve `scripts/vegetation/run_asset_test.ps1` çalıştır. Studio açıkken dış terminalde
`python scripts/test/test_vegetation_catalog.py` ve
`python scripts/test/test_vegetation_orbit.py` çalıştır.
Boş test projesinde `python scripts/test/test_vegetation_branches.py` ile Edit
regresyonunu kontrol et. 14 türde reference/scatter ölçümlerini kaydet.

Dar ve geniş dock, desteklenen DPI ölçekleri, klavye ve fareyle tür filtresi,
arama ve seçim birlikte çalışmalı. Çim, çalı, çiçek ve eğrelti yalnız kendi
sayısal alanlarını, renklerini ve iki kaliteyi sunmalı. Dal araçları ağaçlara
özgü kalmalı. Değeri yaz, sürükle, geri al ve iptal et. Önizleme, sahne, GLB,
reçete ve RTP yeniden açılışında renk, seed, siluet ve konumu karşılaştır.
Bağlı scatter kaynağının yerleşimlerini koru. Ağaç parite testlerini tekrarla.

## Sıradaki kontrol · Edit nokta yoğunluğu

Düz ve kıvrımlı çizilmiş dallarda kök, uç ve önemli dönüşlere erişilebilmeli.
Seçim ve yakınlaştırma eğriyi değiştirmemeli. Sürükle, iptal et, geri al ve
RTP kayıt/aç turunu eski ve yeni dallarda doğrula.

## VEG7b · 21 Aralık 11.51 x64 Release · IPC, kullanıcı testi ve kayıt/aç geçti

Dal kurtarma, kısmi kesim, opaklık, yeni dal ve iki ağaç arasında seçim IPC
üzerinden doğrulandı. Ayrıntılar VEG_HANDOFF.md içinde. Aşağıdaki kontroller
ileride regresyon testi için saklanıyor.

- x64 Release artımlı derleme. PttGrow.h kullanan birimler de yenilenmeli.
- Açık Studio ile harici terminalde python -B scripts/test/test_vegetation_branches.py
  çalıştır. --scene yalnız ayrı, boş ve atılabilir yeni oturumda kullanılmalı.
- Meşede 12 ana daldan bir üst dala çiz, bük ve kısmen buda. Sayıyı 2'ye
  indir, Height ve Lean değiştir, tekrar çiz. 12'ye dönünce bağlantı ve kesim
  geri gelmeli. Geri al, yinele ve proje kayıt/aç turunu dene.
- Prune ile dalın ortasını çapraz kes. Kırmızı uç ve ötesindeki sürgünler
  gitmeli, dipteki kalmalı. Regrow, tümünü kaldır ve Esc kontrollerini dene.
- Edit ile üstteki üretilmiş dalı bük, çizilmiş iki dalın çizgi ve liste
  seçimini, nokta taşıma ve kök taşıma işlemlerini kontrol et.
- Done sonrası iki ağacı sahne ve Outliner üzerinden sırayla seç. Height, dal
  kayıtları ve Leaves değerleri yalnız kendi ağacına ait olmalı. Materyal
  görünümünde yoğunluk, en, boy, renk ve opaklığı dene. Dar/geniş panel,
  desteklenen UI ölçekleri, klavye ve fare kabulü bekliyor.

## Water W1c · su kendi derinliği (Claude, 2026-12-21) — ✔ CANLI, kullanıcı görsel onayı 2026-12-21

**Neden:** Üçgenler gittikten sonra büyük dalgada çukurlarda düz gökyüzü renginde alanlar kaldı. Canlı ölçüldü (Hm0 8,8 m): **choppiness 0'da da aynı** → katlanma değil. Kök: su yüzeyi pipeline'ı derinlik YAZMIYORDU (`depthWriteEnable = FALSE`, cull yok, karıştırma açık) → su su'yu örtemiyordu; bir tepenin arkasındaki çukur ve arka yüzler de çiziliyor, en son çizilen halka kazanıyordu. Küçük dalgada yüzey kendini örtmediği için görünmüyordu — W0'dan önce de vardı.
**Düzeltme:** yüzey geçişinin derinlik eki artık suyun KENDİ D32'si (her kare temizlenir, yazılır). Sahne örtmesini fragment shader'lar `uSceneDepth` ile kendisi yapıyor (`discard`). Canlı sahne derinliği hiç değişmiyor (Hi-Z batık nesneleri gizlemesin; Android derinliğinde TRANSFER_SRC yok, kopya mümkün değildi). Shader'lar (`water_raster_slw*`, `water_river*`) iki yerde; eski exe ile de uyumlu (ek `discard` zararsız).

1. **Derleme sonrası aynı sahne** (Hm0 ~9 m, kamera ~6 m, sıyıran açı): çukurlarda düz gri/beyaz alan YOK; arkadaki dalga öndeki tepenin arkasında kalıyor.
2. **Kıyı ve batık nesne:** kıyı çizgisi eskisi gibi keskin (sahne örtmesi doğru). Su altındaki bir taş suyun içinden görünmeye devam ediyor. Görünmüyorsa su canlı derinliğe yazılıyor demektir (olmamalı).
3. **Nehir:** arazinin arkasındaki nehir görünmemeli (nehir shader'ındaki `discard`).
4. **Su altından bakış:** yüzeyin alt tarafı hâlâ çiziliyor (cull yok, kendi derinliği temiz başlıyor).
5. ★ **Sinsi:** sakin denizde fark yok gibi görünür; hata yalnız dalga kendini örtünce çıkar. Testi büyük dalga + alçak kamerayla yap.

## Water W1 · tek dalga gerçeği (Claude, 2026-12-21) — ✔ CANLI, kullanıcı görsel onayı 2026-12-21

**2026-12-21 durumu:** 1, 4, 5 GEÇTİ, shader'lar x64'e kopyalandı. Canlı (Studio 21.12 09:44 derlemesi): `test_water_w1_acceptance.py` 5/5, `test_water_w0_acceptance.py` 6/6, `test_water_v4_ipc.py` 2/2. CPU↔GPU uzun/orta bant max hata Hm0'ın %1,8–2,5'i (sakin 0,016–0,020 m, fırtına 0,085–0,100 m); ince bant dışı rms artık %0,6–1,1. Göl set 1 / okyanus set 0, oranlar 1,035 / 1,014, göl CPU↔GPU 0,0004 m. W0 Hm0 oranı ort. 0,996 / 1,003, hash belirlenimli, `water_waves` 0,27 ms (4 kaskad; W0'da 0,20). Not: 60 m derinlikte 1,5 m swell 1,35 m'ye iniyor (TMA, beklenen); test eşiği ilk koşuda yanlıştı (tüm kaskad rms'inde CPU'nun bilerek atladığı kılcal bandı hata saydı), düzeltildi. Görsel: beyaz üçgen (3) ve W1c kullanıcı tarafından onaylandı 2026-12-21; 2, 6–10 ayrıca raporlanmadı.

**Derlemeye girenler:**
- Yeni `src/Water/WaterWaveSet.cpp` ve `src/Water/WaterVulkanWaves.cpp`. Dalga geçişi, 2000 satır kuralı için renderer'dan ayrıldı. Özel başlık `src/Water/WaterVulkanInternal.h`.
- Studio vcxproj'a eklendi; Player ve Android listeleri yeniden üretildi.
- `WaterTypes.h` değişti, bu yüzden su ve su kullanan dosyalar yeniden derlenir:
  - `WaterWaveSpectrumDesc` gövdesine `seed` ve `swell_*` eklendi, `frequencyScale` silindi.
  - `WaterQuerySample` gövdesine `waveSet` eklendi.
  - Yeni sabitler: `kWaterMaxDrawnBodies` ve `kWaterMaxClipVolumes`.
- `WaterInteractionQueue.h` değişti (probe sonucu dizileri 3→4, texels).

**Push ve binding değişiklikleri:**
- Spektrum push'u 48 → 32 B. Spektrum binding 3, h0 storage buffer'ı.
- Clipmap vertex push'u 96 → 112 B.
- RT gövde `identity.z` bit 4..7 artık wave set'i taşıyor.

**★ SHADER SIRASI:**
- Yeni `.spv`'ler yalnız `RayTrophiStudio/source/shaders/`'ta: `water_fft_spectrum`, `water_clipmap_vert`, `water_raster_slw_frag`, `water_raster_slw_mobile_frag`, `closesthit`, `raygen`.
- `x64/Release/shaders/`'a C++ derlendikten SONRA kopyalanacak. Eski exe yeni shader'la çalışırsa binding 3 ve push boyutu uyuşmaz.
- Derledim deyince ajan kopyalar. Elle kopyalamak için bu 6 dosyayı `source/shaders`'tan `x64/Release/shaders`'a kopyala.
- Not: beyaz üçgen düzeltmesinin ilk hâli (W1a) x64'te zaten duruyor ve eski exe ile uyumlu.

1. **Derleme ve açılış.** Studio ve Player hatasız bağlanmalı.
   - Bozuksa, `vkd::` sembolü çözülmüyorsa: `WaterVulkanWaves.cpp` projede yok demektir.
   - Player'da `WaterWaveSet` eksikse Player vcxproj eskidir.
2. **Boş sahne + Stormy Ocean, panel.**
   - "Waves & Spectrum" altında Wave Seed, Swell bölümü ve "Wave set 1 of 4" görünmeli.
   - Seed değişince deniz desenini değiştirmeli, yüksekliğini değiştirmemeli.
3. **Beyaz üçgenler (kullanıcının raporu).** ★ 2026-12-21 ikinci tur (YALNIZ SHADER, uygulama yeniden açılınca): ilk düzeltme yetmedi, Hm0 10,8 m'de (height_scale 2,8) uzakta düz beyaz levhalar canlı yeniden üretildi. İki kök: (a) yatay kayma ağı KATLIYORDU (ters dönen üçgen = düz levha) → `water_clipmap.vert` köşe aralığında ayrık Jacobian'ı ölçüp yatay kaymayı J ≥ 0,2'ye kadar kısıyor; (b) aşağı bakan yansıma ışını `abs(y)` ile en parlak ufka katlanıyordu → artık su rengini görüyor. Bakılacak: aynı ayarda levha yok, tepeler hâlâ sivri (kısma yalnız katlanacak yerde). Sakin denizde görüntü değişmemeli; değişiyorsa sınır gereksiz yere devrede.
   - Kamerayı yüzeye paralel yap. Rüzgâr 18 m/s, fetch 500 km, Height Scale 2.8 olsun.
   - Uzakta düz beyaz üçgen ya da yüzeyden fırlayan sivri uç kalmamalı.
   - Neden: kaba halkalar artık taşıyamadıkları kısa dalgayı geometriye koymuyor, o dalga normalde kalıyor. Köpük de piksel başına.
   - Kalıyorsa dalga boyu push'a gelmiyordur (`cascadeOriginSpan.z` 0 ya da eski).
4. **`python scripts/test/test_water_w1_acceptance.py`** (boş sahne, viewport açık).
   - B1: CPU ve GPU uzun/orta bantlar max hata Hm0'ın %3'ünden az olmalı (çekirdek testinde tam toplamla %1,4). Tüm kaskadlarla rms hata da %3'ten az olmalı.
   - B2: göl ve okyanus farklı wave set'te olmalı ve her ikisinin oranı ~1 olmalı.
   - ★ **En sinsi arıza:** B1'de `max_error_long_m` büyük ama Hm0 oranları doğruysa, faz ya da yarım texel kayması kopmuştur (`texelShift`). Tekne doğru genlikte ama yanlış zamanda sallanır ve gözle görülmez.
5. **`python scripts/test/test_water_w0_acceptance.py`** yeniden koşmalı (A2 artık 4 kaskadı ölçer).
   - Oranlar ~1 olmalı. `water_waves` süresi ~0,20 ms'den ~0,27 ms'ye çıkabilir (4. kaskad).
   - İki farklı deniz varsa, set başına bir FFT eklenir.
6. **Göl + okyanus görsel.**
   - Göl kendi küçük dalgasını göstermeli; eskiden okyanusun dalgası gölde çiziliyordu.
   - RT modunda da göl normalleri gölün setinden gelmeli.
7. **Ölü dalga.** Calm Ocean'a swell 1.5 m / 14 s eklenince yerel rüzgâr dalgasının altında yavaş, uzun (~300 m), rüzgârdan farklı yönde dalgalar görünmeli. 1024 m kaskadı sayesinde 256 m'de tekrar etmemeli.
8. **Eski sahne (W0 dosyası, sürüm 5).**
   - Açılmalı. `frequency_scale` sessizce düşer; zaten GPU'ya hiç ulaşmıyordu.
   - Deniz aynı yükseklikte olmalı, deseni farklı (seed tamsayı oldu).
9. **Kaldırma kuvveti / sorgu maliyeti.**
   - `water.query` artık gerçek dalgayı döndürür.
   - Ölçüm nokta başına ~14 µs, set ve zaman başına ~55 µs kurulum. Toplu sorguda kurulum bir kez ödenir.
   - Tekne sahnesinde fizik süresi belirgin artarsa toplu sorguya geçilmeli.
10. **Sınırlar (K12).** 17. gövde ya da 5. clip hacmi eklenince konsolda `[Water] ... over the renderer limits` görünmeli. `water.status limits` id'leri listelemeli.

W0'dan açık kalan görseller (yön, tepe, su altı, sığ su, zaman modları, RT birikimi) bu derlemede de bakılabilir. Ayrıntıları için `WATER_V4_ARCHITECTURE_PLAN.md` W0 devir notuna bak.

## VEG7 · VEG6b ile birlikte derlendi, 21 Aralık 2026

11.30 oturumunda üç tür, boş sahne IPC, Fan out, Undo/Redo, Draw, alt dal,
canlı Lean/Radius, Shape ve Prune geçti. Ayrıntılar VEG_HANDOFF.md başında.
Edit, taban taşıma, basılı tutma, RTP ve farklı düzenlerde görsel kabul açık.

1. Harici terminalde python -B scripts/test/test_vegetation_branches.py çalıştır.
   --scene yalnız yeni ve harcanabilir boş oturumda çalışır. Dal ailesi, kesim,
   kopyalama, düzenleme geçmişi, referans eğri noktası ve bağlantı takibini sınar.
2. Draw ile dal ve alt dal çiz. Edit ile tabanı başka dala taşı. Araya nokta ekle,
   kaldır ve Fan out ile iki kopya al. Bir Undo tüm kopyaları kaldırmalı.
3. Shape ile doğal dalı bük. Çocuklar bağlı kalmalı. Prune ile basılı tutunca
   kesilecek kısım vurgulanmalı. Esc iptal etmeli. Bırak, RTP kaydet/aç, Regrow
   ve Unbend dene. Dar/geniş, farklı ölçek, ortografik/perspektif, fare ve klavye
   kontrolleri açık. Budamadan sonra komşu dal yaprak yerleşimini karşılaştır.

## VEG6 · Studio x64 Release, ana sahne ve dallar

1. Recipe.h değişti. Vegetation kaynaklarını birlikte derle. Studio açılınca
   harici terminalden `python scripts/test/test_vegetation_branches.py` çalıştır.
   Boş ve harcanabilir yeni oturumda `python scripts/test/test_vegetation_branches.py --scene`
   spline oluşturma, güncelleme, kılavuz silme, Undo ve Redo işlemlerini dener.
2. Ayrı boş taslakta `python scripts/test/test_vegetation_draft.py` çalıştır.
   İlk görünüm Scene olmalı. Grid ve List tıklaması yeni ağacı Position noktasında
   seçmeli. Bir Undo yeni ağacı kaldırmalı. Compare seçimi nesne eklememeli.
3. VEG6b için Edit selected ile aç. Lean ve Height değişiminde aynı nesne
   güncellenmeli. Draw ile boşluk, tek tık ve Esc dal oluşturmamalı. Gövde
   ve ince dal üzerinde sürükle. Önizleme, bırakınca tek kayıt ve Edit ile
   nokta sürükleme/XYZ kontrolü yap. %300 kalınlıkta bile taban ana dalı
   aşmamalı. Leafy/Twig/Bare, Vary, yan sürgün, uç, yaprak ve Undo/Redo dene.
   Ana dalı taşı, çocuğun izlemesini ve çocuk varken silmenin reddini dene.
   RTP kaydet/aç, eski revision, Scatter, dar/geniş düzen, UI ölçeği, ortografik
   ve perspektif, dönüşmüş ağaç, klavye ve fare kabulü henüz açık.
4. Önceki VEG5b maddelerindeki Mesh etiketi artık Compare. Varsayılan sahne
   olduğu için eski Mesh açılış beklentisi geçersiz. Önceki derlemede orbit,
   A/B, dokuz kalite, dokuz örnek ve 24 impostor yönü geçti.

## VEG5b · Ortak x64 Release derlemesi sonrası

### VEG5b devamı

- Studio ve Player x64 Release. Studio boş oturumda harici terminalden
  `python scripts/test/test_vegetation_orbit.py`, `python scripts/test/test_vegetation_compare.py`
  ve `python scripts/test/test_vegetation_presets.py --bundled` çalıştır.
  Refresh dokuz örneği göstermeli. Uyuşmayan dosyada Unavailable recipes neden belirtmeli.
- Mesh ve Focus içinde yatay/dikey sürükle, View... ile ±90° ve Perspective dene.
  A/B merkez ölçeği, Fit, Reset view ve Esc kontrolü yap. Tek modelde Impostor preview
  sekiz yönde dönmeli. Aynı açıya dönüş önbelleği kullanmalı. Seed değişince eski
  görüntü kalmamalı. Dar ve geniş panelde klavye ve fareyle kontrol et.
- Add ve Apply sonrası Frame in scene uygulanmış modeli göstermeli. Taslak ve Pin A
  korunmalı. Taslak değişimi tek başına sahne kamerasını oynatmamalı.
- Ayrı boş oturumda `python scripts/test/test_vegetation_scene.py --scatter` çalıştır.
  Rüzgâr kapalı bağlı gruplarda foliage=true, kayıt sonrası aynı yerleşim beklenir.
  Studio ve Player raster görünümünde LOD0/1/2, uzak çapraz kart, Off, karma grup
  ve farklı kamera mesafelerinde silüet, sayılar ve kare sürelerini karşılaştır.
- Kullanıcı bağımsız C++ karşılaştırmalarında scripts/vegetation altındaki
  run_wood_test.ps1, run_foliage_test.ps1, run_asset_test.ps1 betiklerinin her birini
  `-Candidates` ile çalıştırır. Mevcut türlerde gerileme, Halep çamında seed 1/7/42
  konum, normal, UV, renk, indeks, doku ve GLB MASK 0.5 farklarını incele.
  Yalnız tolerans içindeki PASS sıfır fark kanıtı değildir.

### Önceki UI kabulü

1. Boş oturumda test_vegetation_draft.py ve test_vegetation_quality.py çalıştır.
   Workspace, geçmiş, inspector ve üç kalite kontrolü geçmeli.
2. Water → Vegetation Studio → Scatter. Varsayılan Mesh'te iki yan panel ve
   ortada tek büyük ağaç görünmeli. Timeline veya Console seçimi korunmalı.
   Scene'e geç, tür ve seed korunmalı. Focus ve Esc son çalışma alanına dönmeli.
3. Grid ve List içinde klavyeyle ve fareyle tür seç. Arama, boş sonuç ve temizleme,
   simgeler, hızlı sekme geçişi ve Undo sırasında görüntüyü kontrol et. Kartlar
   geometri üretmemeli. Quick edit alanlarını sürükle ve Ctrl+tıklama ile sayı gir.
   Sürükleme tek Undo adımı olmalı. Reset quick edit malzeme ayarını korumalı.
4. Material'da leaf rengini ve Shape'te leafSize değerini değiştir. Bir sekmedeki
   Reset section diğerini etkilememeli. Pin A, kalite değişimi, True scale,
   sürükleyerek döndürme ve Fit akışını doğrula. Tekli ve ikili görünümde sürgü
   hareketi sırasında önceki ağaç soluk kalmalı, eski sayılar gösterilmemeli.
5. Kayıtlı ve sıfırlanmış düzende dar/geniş pencere ve desteklenen UI ölçeklerini
   dene. Merkez görünümü döndürürken sahne kamerası ve seçili obje sabit kalmalı.
   Scene'de ikincil önizleme açılmamalı. Mesh'e dönünce son taslak ve Pin A
   korunmalı. Dock bulunamadığında Focus view açılabilmeli.

## VEG4 · Studio x64 Release artımlı kabulü

20 Aralık 22.54.20 sürümünde 1 ve 2 geçti. A/B ve kayıt yapmayan preset kontrolleri
de geçti. 3 ve 4 açık. VEG4a sonrası kalite değişirken denetçideki girişler sabit
kalmalı. A/B etiketlerinde iki kalite adı da görünmeli. VEG4b ile Timeline veya Console açıkken
Vegetation Studio alt sekmeyi değiştirmemeli. Preview katlandığında denetçi
sayıları güncellenmeli. View... menüsünde Zoom, Yaw ve Reset view çalışmalı.

1. Açık Studio'da ayrı terminalden `python -B scripts/test/test_vegetation_quality.py` çalıştır.
   Üç türde Reference > Game > Scatter, sabit seed, sınırlar ve hatalı seçenekleri kontrol et.
2. Temiz oturumda `python -B scripts/test/test_vegetation_draft.py` ile tekrar açmayı dene.
   Ayrı, boş ve kaydedilmemiş oturumda `python -B scripts/test/test_vegetation_scene.py --scatter`
   ile bağlı kaynak, geri al, yinele, ayır ve RTP yeniden yükleme adımlarını doğrula.
3. Varsayılan ve eski kayıtlı düzende Water → filiz → Scatter sırasını incele.
   Menü, ana sekme ve Scatter üzerinden geçişlerde taslak korunmalı. Geniş ve dar
   pencerede desteklenen UI ölçeklerini dolaş. Soldaki tür listesi altında Preview ve sağda
   denetçi viewport'u örtmemeli. Dar düzende sol sekmeden denetçiye erişilmeli.
4. Fare ve klavyeyle kalite değiştir, üçgen dökümünü ve A/B önizlemeyi karşılaştır.
   Focus ve Esc ile dön. Söğüdün yaprak boyutunu yakından kontrol et.
   Reçeteyi kaydet ve yeniden yükle. Reference eski geometriyi geri getirmeli.

## VEG3b · Dağıtım ve panel (IPC geçti, görsel ve Player kabulü açık)

20.12.2026 22.28.16 derlemesiyle aşağıdaki 1–2 ve ek maske denemeleri geçti.
[Ayrıntı ve 29 adayın ölçümleri](VEG_HANDOFF.md). Sıradaki adım 3–5.

1. Studio x64 Release artımlı derle. InstanceGroup.cpp ortak dosyadır. Player
   kontrolü için onun x64 Release sürümünü de güncelle.
2. Yeni, kaydedilmemiş, boş bir Studio oturumuyla dış terminalde
   `python -B scripts/test/test_vegetation_distribution.py --distribution` çalıştır.
   Test mevcut proje ve grupları reddeder. Geçici sahneyi docs/dev/.captures altına
   kaydeder ve son kopyayı açık bırakır. Bilinen arazi alanını bağlar, sıfır
   kapsama ihtimaline karşı tekrarlı dolgu testinde yoğunluk maskesini kapatır.
3. RoadValley kopyasında mevcut bir ağacı Edit selected ile aç. Dar ve geniş panelde
   her desteklenen UI ölçeğinde klavye, fare, Ctrl+tık kesin değer, sekme ve Esc
   dene. Reçete filtreleme, Pin A, Edit, Distribute, Library ve Export erişimi açık olsun.
4. Yeni boş arazi grubu oluştur. İkinci gruba aynı kaynağı bağla. Foliage Layer
   aynı grubu okurken biome.forest, exclusion ve scale alanlarını seç. Apply rules
   konumları korumalı. Geçersiz yükseklik, eksik maske ve eski durum reddedilmeli.
   Refill terrain onayını iptal et, sonra uygula. Scene Undo/Redo ve Refresh group
   ile adet, maskeler ve boyanan konumları doğrula.
5. İki kaynağın ağırlıklarını değiştir, aynı seed ile aynı backend üzerinde tekrar
   doldur. Sahne ağacını silip bağlı kaynağı üçüncü gruba ekle. Detach, RTP kaydet/aç,
   raster/RT ve Player kontrollerini yap. Android Player görsel kabulü ayrıca açık.

## VEG2h · Reçete kitaplığı ve grup sıfırlama (kabul açık)

1. Studio x64 Release artımlı derlemesini al. RoadValley kopyasında Plant Generator aç.
2. Boş geçmişle dış terminalde `python -B scripts/test/test_vegetation_presets.py --save Check_01`
   çalıştır. Her çalıştırmada yeni ad kullan. Dosya kalır. Test taslak değerlerini geri
   yükler, geçmiş değişir. Sonraki taslak testinden önce temiz oturum aç.
3. Dar ve geniş panelde desteklenen UI ölçeklerinde klavye ve fareyle Save new, Refresh,
   filtre ve Load recipe dene. Aynı adın reddini, türler arası yükleme ve Undo/Redo'yu
   kontrol et. Farklı seed ve leafSize gir. Leaves → Reset group yalnız yaprağı sıfırlamalı.
4. Hatalı sürüm ve bilinmeyen tür içeren test dosyalarında taslak değişmemeli.
   Edit selected açıkken yükle, Apply öncesinde sahne değişmemeli. Apply sonrası bağlı
   grup yerleşimi ve yeniden açılan RTP tarifini kontrol et.

## VEG3a · Ortak kaynak varyantları (kabul açık)

Altı Studio /Zs denetimi, IPC yetki ve yöntem eşliği, RtApi başlık kontrolü,
check_vegetation_bands.py ve check_scatter_library.py geçti. Yeni C++ varyant
testi için `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_asset_test.ps1`
çalıştırılmalı. Testte 10.000 seçim, şekil ve renk bağımsızlığı ile üç tür kontrol edilir.

1. Yeni Studio x64 Release ile boş adsız projede ayrı terminalden
   `python -B scripts/test/test_vegetation_variants.py --variants` çalıştır.
2. Scatter ve Foliage içinde bağlı kaynağın Plant menüsünü aç. Kaynak sayısını,
   çeşitliliği, biçim ve renk etkisini dar ve geniş düzende, desteklenen ölçeklerde
   fare ve klavyeyle değiştir. Uygulamadan çıkınca grup değişmemeli.
3. İki türü farklı ağırlıkla dağıt. Birine varyant ekle. Diğer türün yerleşimleri,
   toplam kaynak ağırlığı, tüm konumlar, dönüşler ve ölçekler korunmalı. Undo ve Redo
   ile geri dönüşü, RTP kaydet/aç, Fill, raster, RT ve gölge uyumunu kontrol et.
4. Yalnız renk ve yalnız biçim için ayrı denemelerde çekim mesafesi, bellek ve kare
   süresini kaydet. Çok düşük çeşitlilikte renk yuvarlaması aynı sonucu verebilir.

## VEG2g · Üç tür ve geri alınabilir seçim (canlı kabul açık)

1. Yeni x64 Release Studio'da ayrı terminalden `python -B scripts/test/test_vegetation_catalog.py`
   çalıştır. Katalog sırası English Oak, Scots Pine, Weeping Willow olmalı.
2. Plant Generator'da meşe boyunu değiştirip A'yı sabitle. Çam ve söğüde geç.
   Her tür kendi varsayılanlarıyla açılmalı. Undo ve Redo hem türü hem değerleri
   geri getirmeli. A, kamera ve sahne Apply öncesinde değişmemeli. Dar ve geniş
   düzende desteklenen ölçeklerde klavye ve fareyle dene.
3. Temiz meşe taslağında `python -B scripts/test/test_vegetation_draft.py` çalıştır.
   Üç tür için sahneye ekleme, Edit selected, Apply, Cancel, RTP kaydet/aç ve bağlı
   scatter yenilemeyi dene. Ayrı adlarla isteğe bağlı GLB dışa aktarımını doğrula.

## 20 Aralık 2026 · Studio x64 Release 17.02.56 test sonuçları

- VEG2a sahne IPC ve VEG2b gecikmesiz scatter testi geçti. Yeni RTP'de iki grubun
  yerleşimleri, hedefi ve kaynak bilgileri korundu. Yeniden açtıktan sonra iki grupta
  da Fill dört örnek üretti. Bu koşuda hızlı redo çökmesi tekrarlanmadı.
- Eski Oak.rtp test kopyası farklı adla kaydedildi. material_preview_lighting_preset
  3 kaldı. Slot 3 dokusuz yer tutucuya döndü. Doku sayısı 18'den 6'ya, ikili veri
  22.615.125 bayttan 15.465.083 bayta indi.
- VEG2d A/B önizleme IPC geçti. Gerçek ölçek ve ayrı kadraj karşılaştırıldı.
  Python üzerinden scene_get ve gerçek ölçekli A/B de geçti. Seed 42 için 216.444
  üçgen bildirildi. Seed 7 referansıyla JPEG çıktıları farklıydı.
- VEG2e/f canlı test_vegetation_draft.py geçti. 60 adım sınırı, geçersiz değer,
  eski revizyon, geri alma sonrası yeni düzenleme, odak ve shuffle doğrulandı.
  Python focus, shuffle, undo ve restore geçti. Dar/geniş görünüm, fare ve klavye
  etkileşimleri ayrıca sınanmalı.
- VEG1g ALL PASSED. Toplu koşuda araç ortamı komut uzunluğu uyarısı verdi.
  run_asset_test.ps1 ayrı süreçte uyarısız geçti. Üç türde alfa eşiği geçişi %0.
  Canlı katalog hâlâ yalnız English Oak döndürüyor.

## VEG2f · Odak görünümü ve seed varyasyonları (kabul açık)

1. Studio x64 Release sonrası Plant Generator'da A'yı sabitle. Kamera, filtre ve boyu
   değiştir. Focus view ile yalnız önizleme ve hızlı kontroller kalmalı. Dar ve geniş
   yerleşimlerde, desteklenen UI ölçeklerinde fare ve klavye ile dene.
2. Shuffle seed yalnız B'nin seed değerini değiştirmeli. Hızlı tekrarlarda son seed,
   kesin sayı girişi, Undo ve Redo sonuçlarını karşılaştır. A, kamera, sahne ve dosyalar
   değişmemeli. Odak geçişi tarif geçmişine adım eklememeli.
3. Sayı girişi sırasında Esc önce girişi iptal etmeli. Plant Generator odaktayken
   Esc veya Show panels ile ayarlar ve filtre geri gelmeli. Başka pencerede Esc
   düzeni değiştirmemeli. Python örneği VEG_HANDOFF.md içinde. Alttaki taslak IPC
   testi odak ve seed kontrollerini de içerir.

## VEG2e · Tarif geçmişi (kabul açık)

1. Studio x64 Release sonrası temiz bir Plant Generator taslağında ayrı terminalden
   `python -B scripts/test/test_vegetation_draft.py` çalıştır. Test yalnız taslağı
   değiştirir ve sonunda geçmişte test adımları bırakır.
2. A'yı sabitle. B'de bir sürükleme, bir kesin sayı girişi ve bir renk düzenlemesi yap.
   Undo ve Redo her hareketi tek adımda izlemeli. Defaults geri alınabilmeli.
   Geri aldıktan sonra yeni değer girince Redo kapanmalı. 61 ayrı değişiklikte
   son 60 adım kalmalı. Arama, kamera ve A geçmişe girmemeli.
3. Dar/geniş düzen ve desteklenen ölçeklerde fare ve klavye odağıyla düğmeleri dene.
   Edit selected, Cancel edits ve başarılı Apply changes yeni geçmiş başlatmalı.
   Taslak işlemleri sahneyi ve sahnenin undo sırasını değiştirmemeli.

## VEG2d · A/B önizleme (kabul açık)

1. Studio x64 Release sonrası ayrı terminalden `python -B scripts/test/test_vegetation_compare.py`
   çalıştır. Python örneği VEG_HANDOFF.md içinde. Kütüphane ve sahne değişmemeli.
2. English Oak seed 7 önizlemesini Pin A ile sabitle. B seed 42 ve farklı boyla
   güncellensin. A'nın seed, boy, üçgen ve yaprak değerleri korunmalı. Her iki
   görünümden sürükleme, yaw, zoom ve Reset view aynı kare çiftini güncellemeli.
   True scale açıkken metre başına piksel sayısı eşit, kapalıyken kadrajlar bağımsız olmalı.
3. Dar ve geniş panelde desteklenen ölçekleri, klavye ve fareyi dene. Hızlı değişiklik,
   duraklatma, yeniden sabitleme, karşılaştırmayı kapatma ve iş sürerken paneli kapatıp
   açma sonrasında eski çift görünmemeli. Edit selected ve Cancel edits sahneyi korumalı.

## VEG2c · Plant Generator hızlı düzenleme (kabul açık)

Studio x64 Release artımlı derlemesinden sonra English Oak ile dar ve geniş panelde,
desteklenen UI ölçeklerinde fare ve klavyeyle kontrol et.

1. Seed, Height, Crown spread ve Leaf density ilk kartta birer kez görünmeli.
   Sürükle ve Ctrl+tıklama ile sayı gir. Sınır dışı giriş şema sınırında kalmalı.
   Hızlı seed değişiminde yalnız son tarif önizlenmeli.
2. Aramada hem leafSize hem Leaf size aynı alanı bulmalı. Değiştirilenleri filtrele,
   varsayılana döndür ve filtreleri temizle. Filtreleme taslağı değiştirmemeli.
3. Edit selected ile aç, bir hızlı alan ve bir ayrıntı değiştir. Cancel edits eski
   ağacı korumalı. Tekrar düzenleyip Apply changes, undo/redo ve RTP kaydet/aç dene.
   vegetation.scene_get ile parametreleri karşılaştır. GLB kaydı gerekmemeli.

## VEG2b · Bağlı scatter ve kullanılmayan malzemeler

**2026-12-20 · İlk canlı koşu.** Gecikmesiz undo/redo sırasında Studio 0xc0000005 ile kapandı. PDB konumu EmbreeBVH::build OpenMP vertex kopyası (+0x683e75 RVA). 1,25 s aralıklı tanı koşusunda iki grupta dörder yerleşim, her grubun 84 baytlık verisi, maskeler, LOD ve rüzgâr ayarları korundu. Bağımsızlaştırma, ana nesneyi silme, gruptan düzenleme ve yeniden açma geçti. Material görünümünde ağaçlar göründü. Aynı dağıtım seed'i nedeniyle konumlar çakıştı. Yeniden açınca hedef adı ve türü kayıptı, Fill başarısız oldu.

**Malzeme ölçümü.** Eski Oak.rtp kopyasında 18 doku 9'a düştü. material_preview_lighting_preset=3 yanlışlıkla ID 3'ü korudu. Yalnız bu ayarın 0 yapıldığı ayrı kopyada 6 doku kaldı ve .bin 22.615.125 bayttan 15.465.083 bayta indi. Bu ölçüm düzeltme öncesi tanı koşusudur.

1. Yeni x64 Release Studio derlemesi bekliyor. Async BVH okuması ve bitki geometri değişimi eşzamanlı çalışmayacak şekilde korundu. Malzeme ID alanları ayrıldı. Scatter hedef türü ve adı her iki RTP okuyucusuna eklendi. Geçersiz hedefte Fill mevcut dağılımı silmez. Eski RTP'de kayıpsa hedef yeniden seçilmeli. Player ortak InstanceManager.cpp değişikliğini sonraki derlemede alır.
2. Yeni ve boş Studio projesinde ayrı terminalden `python -B scripts/test/test_vegetation_scene.py --scatter` çalıştır. Açık panel denemesi sırasında çalıştırma. Test yalnız boş veya tek Default_Cube bulunan adsız projeyi kabul eder. docs/dev/.captures içinde benzersiz dizine üç RTP yazar ve sonuncusunu açar. Beklenen son satır `VEG2b scatter and material save PASSED` ile başlar.
3. Testi gecikme eklemeden çalıştır. Artık dağıtım seed'leri farklı, önceki iki malzeme slotu boşaltılıyor ve yeniden açılışta hedef doğrulanıyor. Sonra tekrar Fill dene. Eski Oak.rtp kopyasını önizleme ışık ayarı 3 olarak farklı adla kaydet. Yalnız iki etkin ağaç malzemesinin 6 dokusu kalmalı. Aradaki sayısal kimlikler dokusuz yer tutucu olarak kalabilir.
4. Scatter ve Terrain Foliage katmanlarında birer kaynağı sahneden bağla. Elle boya ve sil. Ana ağacı taşı, ölçekle, adını değiştir ve Apply yap. Dağılım, kök teması, silinen alanlar ve bağımsız kaynak korunmalı. Raster ve RT görünümünü yakın/uzak LOD geçişinde denetle. Plant... menüsünden Edit plant, Refresh linked groups ve Make independent işlemlerini dene. Dar/geniş panel, farklı UI ölçekleri, fare ve klavye açık kabul.
5. Player için Water testi tamamlandıktan sonra orphan.rtp'yi aç. Harici GLB olmadan iki grup görüntülenmeli, orijinde fazladan ağaç görünmemeli. Gömülü Python kabulünde VEG_HANDOFF içindeki bağlantı çağrılarını dene.

## VEG2a · GLB olmadan sahne

**2026-12-20 canlı sonuç** · Studio x64 Release ile 2. adım geçti. Ayrı deneme RTP'sinde English Oak seed 7 tek mesh, 215508 üçgen, 273967 vertex. UUID, revizyon, dönüşüm ve sınırlar yeniden açılışta aynı. Kabuk, yaprak ve opacity bağlantıları ile viewport görünümü doğrulandı. Birincil seçimden okuma, seed 8 uygulama, undo ve silmeyi geri alma geçti. GLB yazılmadı. Panel, gömülü Python, Player ve tür paritesi açık.

**Takip** · Seed 42 ve 43 sonrası seed 7 kaydında bulunan eski malzemeler için kayıt filtresi VEG2b ile eklendi. Canlı karşılaştırma üstte.

1. Alttaki VEG1g parite testini çalıştır. Studio x64 Release artımlı derle. Yeni VegetationScene.cpp yalnız Studio projesindedir. Ortak ProjectManager.cpp Player derlemesinde de yeniden işlenecek.
2. Boş bir deneme sahnesinde başka değişiklik yapmadan ayrı terminalden `python -B scripts/test/test_vegetation_scene.py` çalıştır. Beklenen `VEG2a scene IPC PASSED`. Test ekleme, konum, düzenleme, hatalı istek, eski revizyon, undo/redo, ad değiştirme, kopya ve kütüphaneyi kontrol eder. Oluşturduğu nesneleri siler, geçmiş değişir.
3. Plant Generator → Add to scene. Dosya yazmadan tek ağaç oluşmalı. Taşı, döndür, ölçekle, adını değiştir. Hiyerarşiden seçip Edit selected ile aç. Seed değiştir, Cancel edits ile doğrula. Tekrar açıp Apply changes yap. Transform korunmalı. Undo/redo, çoğaltma, silme ve geri alma sonrasında tarifi kontrol et. Dar/geniş panel, UI ölçekleri, klavye ve fare ile tekrarla.
4. Deneme projesini yeni RTP olarak kaydet, kapat ve yeniden aç. UUID, revizyon, yaprak saydamlığı, kabuk, dönüşüm ve tekrar düzenlemeyi denetle. Python'da `rt.vegetation.scene_get()` ile seçimi doğrula. Player'da aynı proje GLB olmadan açılmalı. Tek ağaçta otomatik mevsim ve scatter rüzgârı henüz beklenmiyor. `Cd` vertex renklerinin yeniden açılışta kaybı bilinen sınırlama.
5. Save to library ile isteğe bağlı GLB akışını ayrı bir adla doğrula. Var olan Smoke_Oak varlıklarını değiştirme.

## VEG1g · Scots Pine ve Weeping Willow

Depo kökünde `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_species_tests.ps1` çalıştırılır. Studio açık kalabilir. Betik bağımsız C++ testlerini geçici dizinde derler. Kütüphaneye yazmaz. Beklenen son satır `VEG1g ALL PASSED`. Bir fark çıkarsa ilk başarısız tür, dal veya tampon adıyla fark miktarını kaydet.

1. Odun testi dal izlerini, RNG akışlarını, indeksleri, geometriyi ve dal kimliklerini denetler.
2. Yaprak testi konum, normal, renk, UV ve doku kanallarını karşılaştırır.
3. Varlık testi üç GLB dosyasını geri okur. Seed 1 için meşe 215.772, çam 144.976, söğüt 178.860 üçgen beklenir.
4. Parite ve meşe kabulü geçince tür listesini aç, Studio x64 Release artımlı derlemede keşif, önizleme, ayrı isimle kayıt, yeniden açma, sahneye yerleştirme ve scatter kontrollerini tekrarla. Player üretici içermiyor.

## VEG2 · Plant Generator canlı önizleme · 2026-12-20

**1. adım geçti.** Kullanıcının derlediği Studio'da Test-VegetationPreview.ps1 ALL PASSED. Harici rt_ipc.py ile 320 × 320 JPEG çözümü, seed 7 tekrarı, açı, zoom ve seed farkları doğrulandı. Kütüphane listesi değişmedi. English Oak için 1, 7, 8 ve 42 seed değerlerinde 0–165° arası 15° aralıkla 48 görüntüde preview_ms medyanı 69 ms, en yüksek 77 ms. Bu süre yalnız çizim ve JPEG kodlamasını ölçer. Panel FPS ölçümü değildir. 2–5 ve bağımsız test açık.

Bağımsız C++ testi için geliştirici terminalinde `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_asset_test.ps1` çalıştırılabilir. Kamera hareketiyle geometri tekrar kullanılmalı, iptal edilmiş tarif mevcut ağacı korumalı. Bu betik kendi test yürütülebilirini derler. Studio derlemesinden bağımsızdır.

1. Studio x64 Release artımlı derleme. Yeni shader veya proje girdisi yok. Studio açıkken ayrı terminalde `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ipc/Test-VegetationPreview.ps1` çalıştır. Son satır `ALL PASSED` olmalı. Eski meşe testi bu kontrolü kapsamıyor.
2. View → Plant Generator. Kaydetmeden meşe görünmeli. Seed ve boyu hızlı değiştir, son tarif görünmeli. Fare ile yatay sürükle, Zoom ve Yaw değerlerini klavyeden gir, Reset view ile geri dön. Live preview kapalıyken görüntü sabit kalmalı. Tekrar açınca güncellenmeli.
3. Dar ve geniş panelde tüm UI ölçeklerinde fare ve klavyeyi dene. Üretim sırasında kapatıp aç. Kütüphane ve sahne önizleme boyunca değişmemeli. Kayıt için Output bölümünü aç. Sahneye ekleme ve mevcut dosyayı değiştirme başlangıçta kapalıdır.
4. Python için `rt.vegetation.build("English Oak", {"seed": 7}, save=False, preview={"yaw": 32, "zoom": 1})` yanıtında `jpeg_hex`, `preview_ms` ve `stats` olmalı. IPC aynı alanları kabul eder. Geçersiz zoom için hata alanı `preview.zoom` olmalı.
5. Boş test sahnesinde yeni bir adla kayıt başlatırken Place in scene seç. Kayıt sırasında konumu değiştir. Ağaç ilk konuma eklenmeli. Yazım başladıktan sonra iptal edilirse dosya kalabilir, sahneye eklenmemeli.

## Bitki üreticisi uygulamada (VEG1 · 1b–1f + panel) — 2026-12-20 (GENİŞ ARTIMLI: `scene_ui.h`)

**20 Aralık kontrolü.** Kullanıcı Studio IPC testinin tüm kontrollerden geçtiğini bildirdi. Codex oluşan Smoke_Oak.glb dosyasını English Oak, seed 7 referansıyla tekrar okudu. `check_asset.py` başarılı, alfa eşiğinde taraf değiştiren piksel oranı %0. Panel, RT görünümü, sahneye scatter yerleşimi ve ayrı bir saydam modelin yeniden dışa aktarımı henüz canlı doğrulanmadı.

**Açık kabul** · Studio IPC için 2. adım geçti. Player derleme sonucu ayrıca teyit edilmeli. 3–7 yanında boş bir test projesinde kütüphaneden eklenen meşeyi kaydet, kapat ve yeniden aç. Konum, boyut, materyaller ve tarif bağlantısını karşılaştır. Python üzerinden de aynı seed ile kayıtsız üretimi ve hatalı alan yanıtını doğrula. 1g referans testi çevrimdışıdır ve Windows derlemesi gerektirmez.

Ajan Studio'yu derlemedi; değişen dosyalar `cl /Zs` sözdizimi denetiminden ve dört bağımsız bitki testinden geçti.
Aşağıdaki 1b ve 1c maddelerinin Studio derlemesi adımları bu partinin içindedir. Sıra: bağımsız ve hızlı görülen önce.

1. **Derleme 0 hata** (Studio ve Player). Bozuksa: LNK2019 `rtapi::vegetation…` ya da `Vegetation::…` = proje dosyasında
   eksik kaynak; yalnız Player'da `dispatchVegetationIpc` = `StudioOnlyIpcHost.cpp` derlenmemiş.
2. **Boş sahnede duman testi** (Studio açık):
   `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/ipc/Test-VegetationBuild.ps1`
   Görmen gereken: son satır `ALL PASSED`. Kütüphanede `Smoke Oak` kalır, sahnedeki ağaç silinir (`-Keep` bırakır). Bozuksa:
   - `refuses, field` satırı = hata yanıtında `field` yok; IPC taşıması (`errorResponse`) ya da eski exe.
   - `visible to the scatter library` = katalog yenilenmedi. `bounds match` = içe aktarmada pivot ya da ölçek kaydı.
   - `leaf material is cut out` = glTF `MASK` okunmadı; yaprak kartları dikdörtgen görünür.
3. **Panel.** View → Plant Generator, Seed değiştir, Generate and save. Görmen gereken: pencere donmaz, meşe sahnede ve
   Asset Browser'da görünür, Edit tarifi geri yükler. Bozuksa: donma = üretim arka planda değil; Asset Browser'da yok =
   `rescanAssetLibrary` çalışmadı.
4. **Yakından ve uzaktan bak** (Solid/Material, sonra RT). Gövde dibi yere oturmalı, yaprak kenarları kesik olmalı.
   Kabuk ışığı ters kabartıyorsa normal haritasının yeşil yönü yanlıştır.
5. **Scatter:** meşeyi kütüphaneden bir gruba ekle. Gövde tabanı yüzeyde olmalı. Havada ya da gömülüyse `asset-origin` okunmuyor.
6. ★ **Sinsi:** ağaç doğru görünür ama **taç içi koyuluğu ve renk çeşitliliği yoktur.** Bunlar köşe rengindedir (`COLOR_0`),
   renderer bunu henüz çizmez (Codex, VEG3). Şimdilik beklenen durum budur, "tamam" sayma.
7. ★ **Sinsi:** mevcut bir `.glb`'yi yeniden dışa aktar. Alfa kesimli malzeme artık `MASK` yazar (önceden `BLEND`);
   gerçekten saydam malzeme `BLEND` kalmalı.

## Meşe gövdesi, dalları, yakası, kökleri ve kapakları (VEG1 · 1c) — 2026-12-20 (ARTIMLI: 4 yeni .cpp)

Ajan Studio'yu derlemedi. Sıra: bağımsız ve hızlı görülen önce.

1. ✔ **2026-12-20 ALL PASSED** (ajan koştu). **Bağımsız test:**
   `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_wood_test.ps1`
   Görmen gereken: beş senaryoda her satır `0 different`. Bozuksa: ilk `limb …` FAIL satırı sapmanın başladığı dalı gösterir;
   `stream` FAIL = RNG çekilişi kaymış; yalnız `position`/`joint` farkı = yaka ya da kabartma.
2. **Studio derlemesi 0 hata.** Yeni `.cpp`'ler: `Vegetation/PttBark`, `PttGrow`, `PttWood`, `VegetationBuild` (1b'nin üçüyle birlikte).
   Hiçbir yerden çağrılmıyorlar, uygulamada görünür değişiklik YOK. Bozuksa: LNK2019 `Vegetation::` = proje dosyasında eksik kaynak.
3. ★ **Sinsi:** `0 different` yerine küçük sayılar eşiğin altında kalıp test yine geçebilir. Bu derleyici ya da bayrak değişimidir;
   sayı büyüyorsa bana söyle.

## Bitki üretici ilkelleri ve meşe tarifi (VEG1 · 1b) — 2026-12-20 (ARTIMLI: 3 yeni .cpp, mevcut dosya değişmedi)

Ajan C++ derlemedi. Sıra: bağımsız ve hızlı görülen önce.

1. ✔ **2026-12-20 ALL PASSED** (ajan koştu). **Bağımsız test** (Studio derlemesi gerekmez, yalnız 4 dosya derler):
   `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_primitives_test.ps1`
   Görmen gereken: tablo ve son satırda `ALL PASSED`. Bozuksa:
   - `rng` / `noise` / `cells` / `normalize` FAIL = port hatası; 1c'ye geçilmez.
   - Yalnız `math …` FAIL = C çalışma zamanı V8'den beklenenden çok ayrışıyor, port hatası değil; tabloyu bana gönder.
   - `recipe …` FAIL = tarif çözümü ya da sayı metni farklı; satır ilk ayrışan yeri gösterir.
2. **Tablodaki `different` ve `max ulps` sütunlarını not et.** `math hypot` 0 olmalı; diğer `math` satırlarında 0–2 ulp beklenir.
3. **Studio derlemesi 0 hata.** Yeni `.cpp`'ler: `Vegetation/PttCurve`, `PttNoise`, `Recipe`. Hiçbir yerden çağrılmıyorlar,
   uygulamada görünür değişiklik YOK. Bozuksa: `PttRecipePresets.inl` bulunamadı = `src/Vegetation` eksik.
4. ★ **Sinsi:** test geçer ama `kind` satırlarından biri yoksa referans dosyası eksiktir. Test bunu FAIL sayar; tabloda 21 tür olmalı.

## MSVC uyarı temizliği — 2026-12-16 (TAM DERLEME: yaygın başlıklar değişti)

Son günlükte 4.808 uyarı satırı = 147 benzersiz yer. Hepsi kapatıldı; davranış değişikliği YALNIZ iki gerçek hatada.
Sıra: bağımsız ve hızlı görülen önce.

1. **Derleme 0 hata, uyarı sayısı.** `x64/Release/RayTrophiStudio.log` içinde `warning C` say. Görmen gereken:
   C4099/C4244/C4305/C4267/C4551/C4834/C4849/C4359/C4005/C4101/C4390/C4530 ve D9035 yok (ya da yalnız bu günlükte hiç
   derlenmemiş dosyalardan birkaç yeni yer). Bozuksa: LNK2019 `SceneData`/`TerrainObject`/`InstanceGroup`/`Mesh` içeren
   bir sembol = eski .obj (MSVC struct/class anahtarını ada gömer) → TAM yeniden derleme; C2xxx = yama hatası, bana söyle.
2. **Player projesi.** `gen_player_vcxproj.py` yeniden üretildi; `/Zc:forScope-` kalktı, 11 UV `.cpp` öğesine
   `ExceptionHandling=Sync` + `RT_PCH_SKIP` eklendi (`UvAttributeUpdate.cpp` ve `MaterialUvSamplingUI.cpp` kaynaklı
   `<chrono>` C4530 kapatıldı) VE Studio'da olup Player'da eksik olan 5 dosya eklendi (GameNpcDecision, HudBriefing,
   HudMenuDefaults, PlayerOperatorDisplayVisualUI, PlayerOperatorLoadingUI; Core sırası değişti). Bozuksa: çift sembol
   = o dosyalar Player'a başka yoldan da giriyor.
3. **★ Sıvı/tane splat boyutu (gerçek hata).** `DomainSplatRenderBridge.inl`: `const float d = ...(domains[d], ...)`
   başlatıcısındaki `d` yeni (başlatılmamış) float'u okuyordu → domain indeksi çöp, UB. Artık `splat_d`. Görmen
   gereken: birden fazla domain'li sahnede splat'lar kendi domain'inin boyut/şeklini alır. ★ Sinsi olan: tek domain'de
   çoğunlukla "doğru" görünüyordu (çöp float → 0'a yuvarlanırsa domains[0]); fark çok domain'li sahnede çıkar.
4. **Model/doku içe aktarma kimliği.** `ProjectManager` model/doku id'si uint64'ten uint32'ye kesiliyordu; artık uint64
   (worker_id hep 0 olduğundan bugün aynı sayı, paket yolu `models/0001/...` değişmez). Bozuksa: içe aktarılan
   model/dokunun paket klasörü numarası farklı = beklenmedik.
5. **OptiX (bakım modu) hızlı bakış.** `OPTIX_CHECK` artık `optixGetErrorName/String`'i doğrudan çağırır; `SbtRecord`
   hizası `max(16, alignof(T))` (önceki fiili düzen aynı). Görmen gereken: OptiX render açılır, aynı görüntü.
6. Geri kalanlar (f soneki, static_cast, ön bildirim anahtarı, `M_PI` #undef, ölü `if (false);`, MSVC'de `collapse(2)`
   yerine düz `parallel for` — MSVC zaten yok sayıyordu) davranışı değiştirmez; ayrı kontrol gerekmez.

## Fener altında karda paralelkenar bloklar = kar ayrıntısı DEĞER gürültüsüydü — 2026-12-16 (YALNIZ SHADER, Player yeniden açılınca)

Önceki madde (türev TBN Gram-Schmidt) canlıda ölçüldü: bloklar SÜRDÜ — o düzeltme doğru ama kök değil.
A/B (fener dairesi, kontrast germe, yüksek geçirgen YOK): TAA kapalı / normal_map kapalı (artık arazi normalini de
kapatıyor) / gölge kapalı → bloklar var; ışık döngüsü kapalı → bloklar ORTAM ışığında en belirgin (normal taşıyor).
Elenenler: üçgen/Gouraud (yükseklik haritasıyla çevrimdışı benzetimde yol ortası pürüzsüz), 8 bit PNG yedeği
(SceneLog: rthm yüklendi), kar alanı hücreleri (field_sample düzgün), TAA.
Kök: `weatherSurfaceHeight` kar dalı 4 oktav `pd_vnoise3` (DEĞER gürültüsü); normal 0,62 m sonlu farktan. Değer
gürültüsünün türevi her kafes düzleminde sıfır → normal kafesi çizer; kafes rüzgâr eksenine dönük → çapraz
paralelkenarlar. Çevrimdışı benzetim: eski = düz kafes çizgileri, yeni = organik.
Düzeltme: `weatherGradNoise3` (Perlin gradyan, tam sayı hash, quintic) + her oktav ayrı açıyla döndürülmüş (drift
rüzgâr boyunca gerili kalır). Dağıtılan spv: material_preview_frag/_sphere_frag/_covered (+vk11), closesthit.
★ Panel yalanları: profil `textures` anahtarı arazi katman dokularını KAPATMIYOR (normal_map'inki bu partide bağlandı).
Not: A/B'ler sırasında malzeme boru hattı her profil değişiminde yeniden kuruluyor (SceneLog, 17 kez, ≤3 s) — beklenen.

1. Fener açık, karlı yol: daire içinde düz kenarlı paralelkenar/şerit bloklar yok; yerine yumuşak dalgalı kar.
2. Güneşli/eğik ışıkta karlı yamaç: rüzgâr sırtları (drift) hâlâ görünür olmalı (kar düzleşmemeli).
3. ★ Sinsi: kar kabartısı belirgin şekilde ZAYIFLADI ya da GÜÇLENDİYSE gradyan gürültüsünün genliği (×0,75) ayarlı
   değil — hata değil kalibrasyon; ölçüp söyle.
4. RT modunda (closesthit) karlı zemin de aynı yumuşak görünmeli.
★ SONUÇ (Player 16:33, spv 16:29; kamera 8.8, 4.0, 100.9): fener dairesinde ve gölgesiz tam karede düz kenarlı
blok/şerit YOK, yalnız organik dalgalanma → raster DOĞRULANDI. RT modu bakılmadı.
Kalan AÇIK: kameranın ~2–2,6 m çevresinde içi daha koyu dairesel sınır, düz görüntüde de seçiliyor — yakın kar
yaması (snow_patch.vert, 5 cm dörtgenler, 2,10–2,60 m solma) ya da 0,1↔0,5 m alan geçişi. → KULLANICI: bu oyuncuyu izleyen ışığın etkisi, KASITLI; hata değil.


## Işıklı karda arazi üçgen kenarları = türev TBN normale dik değildi — 2026-12-16 (YALNIZ SHADER, Player yeniden açılınca)

Kullanıcı: fener açıkken bantlar küçülüp çoğalıyor. Ölçüm (kamera 14.5, 3.6, 93.1; kar 1,0):
- Fener dairesinde ve shadows kapalıyken bütün zeminde keskin kenarlı düz çokgenler; en güçlü kenarlar 1 m arazi
  ızgarasının x / z / köşegen (i0–i2) çizgilerine oturuyor (kesir ≈ 0). Kar alanı field_sample: kar 1,0, yükseklik
  araziyle ±1 cm — alan verisi DÜZGÜN, kaynak değil.
- `applyNormalMapGrad`: T/B = dFdx/dFdy(worldPos) → üçgenin DÜZ yüzünde; aradeğerlenmiş N'ye dik yapılmıyordu.
  xz düzlemsel UV'li arazide T.y = yüz eğimi → her üçgen kenarında sıçrar. Kar albedosu düz olduğu için görünür.
- ★ Panel yalanı: arazi katman normali `MP_PROF_NORMAL_MAP`'e bağlı DEĞİLDİ → "normal_map kapalı" A/B'leri
  çizgileri gösterdi ve yanlış ipucu verdi. Artık bağlı.
Düzeltme: T Gram-Schmidt ile N'ye dik, B = ±cross(N,T) (el yönü korunur) — TÜM normal haritalı malzemeleri etkiler.
Dağıtılan spv: material_preview_frag/_sphere_frag/_covered (+vk11).

1. Fener açık, karlı yolda: daire içinde düz kenarlı çapraz şeritler kaybolmalı.
2. Karsız zemin/duvar normal haritaları eskisi gibi kabartılı görünmeli (yön ters dönmemeli).
3. ★ Sinsi: normal haritalı bir nesnede kabartı İÇERİ/DIŞARI ters döndüyse B el yönü hatalı; tümsek oyuk gibi görünür.
4. Ayrı açık bulgu: kameranın ~2,35–2,95 m çevresinde kar alanı 0,1↔0,5 m geçişinde bir HALKA (yüksek geçirgen
   filtrede belirgin). Gözle görünüyorsa ayrı iş.


## Karda eş parlaklık bantları = 8 bit niceleme, dither yoktu — 2026-12-16 (YALNIZ SHADER, Player yeniden açılınca)

Kar geçici açılıp (surface=snow, amount 0,8, −4 °C; kullanıcı açık bırakılmasını istedi) ölçüldü:
- 1 m üçgen ızgarası karlı kareye izdüşürüldü → çizgiler ÇAKIŞMIYOR (üçgen/Gouraud hipotezi YANLIŞ).
- Çizgiler TAA kapalı, normal_map kapalı, shadows kapalı iken de aynı; light_loop kapalı iken de var.
- Geri okunan karede parlaklık 160→173 arası tam 1 LSB basamaklarla, her basamak 8–24 px → pürüzsüz kar
  gradyanının 8 bit nicelemesi; çıkış zincirinde (raster_post / raster_post_fast / tonemap) hiç dither yoktu.
Düzeltme: `post_chain.glsl::rtDither8` (piksel anahtarlı üçgen ±1 LSB, zamansal değil) üç çıkış yazımında.
Dağıtılan spv: raster_post, raster_post_fast_frag (+vk11), tonemap (+vk11). post_chain'i içeren
material_preview_* yeniden derlenmedi (yardımcıyı kullanmıyorlar, davranış aynı).

1. Aynı yerde karlı yolda/yamaçta sert sınırlı eş parlaklık bantları kaybolmalı; yerine görünmez ince gren.
2. Gökyüzü gradyanı da bantsız olmalı (yan fayda).
3. ★ Sinsi: 1 LSB gren koyu sahnede (gece) görünür "kumlanma" gibi algılanırsa genliği yarıya indir; bantlar
   sürüyorsa çıkış sonradan başka bir 8 bit kopyadan (ör. yükseltici/keskinleştirme) geçiyor demektir.
Not: aynı gün yazılan fieldTap toleransı + smoothstep alan ağırlıkları ayrı ve geçerli (o bloklar weather
kapalıyken yok oluyordu); bu bantlar onlardan bağımsız.
★ SONUÇ (Player 16:13, spv 16:12; kamera 6.5, 4.2, 105.8; kar 1,0, −14 °C, alacakaranlık): yüksek geçirgen
karede yoğun kontur bantları YOK, yalnız ayak izleri ve birkaç yumuşak leke. KESİN DEĞİL: ışık/saat önceki
ölçümden farklı ve viewport.get_screenshot JPEG q80 → ±1 LSB greni siler; render.probe Player'da yok.
Kayıpsız doğrulama için Player'a PNG/ham okuma (veya render.probe) açılması gerekir.


## Karlı yamaçta sert sınırlı bloklar / kontur bantları — 2026-12-16 (YALNIZ SHADER, Player yeniden açılınca)

✔ Önceki madde (yolda şeritli ışık = TAA half derinlik) kullanıcı tarafından DOĞRULANDI.
Bulgu (Player, RoadValley, kar): yüksek geçirgen filtrede yolda/yamaçta eş yükselti benzeri bantlar ve
sert sınırlı bloklar. Profil A/B: light_loop/terrain kapalı → bantlar duruyor; normal_map kapalı → büyük
köşeli bloklar belirginleşiyor. Arazi yüksekliği tam float (256 bin değer, basamak yok), mesh normalleri
alan üzerinden pürüzsüz → geometri değil.
Aday kök: `WeatherSurfaceField.glsl::fieldTap` hücre yüksekliği toleransı sabit 0,12–0,34 m; 0,5 m ve 2 m
ızgaralarda eğimde komşu hücreler bu bandı aşıyor → hücreler eş yükselti bantları halinde genel örtüye
düşüyor. Düzeltme: tolerans + 0,5·aralık (0,1 m ızgara neredeyse aynı; 2 m: 1,12–1,84 m).
Dağıtılan spv: material_preview_frag/_sphere_frag/_covered (+vk11), closesthit. 
★ SONUÇ (Player 15:54 yeniden açıldı, kamera 22.1, 3.3, 86.9): eş yükselti KONTUR bantları gitti. Kalan:
yolu kesen DÜZ KENARLI dünyaya hizalı dikdörtgen bloklar. Profil A/B: weather kapalı → yok; shadows/normal_map/
ambient kapalı → var; light_loop kapalı → zayıf. Yani kar alanı hücreleri (0,5 m / 2 m ızgara) — bilinear
aradeğerlemenin hücre sınırında kırılan eğimi. Önerilen sonraki adım: fieldLevel ağırlıklarını smoothstep
(C1) yapmak — YAZILDI (2026-12-16): fieldLevel ağırlıkları w = f²(3−2f), 0,1 m iz eğimi aynı yamadan
türetiliyor (dw/df = 6f(1−f)). Aynı spv seti yeniden derlendi. Kontrol: aynı açıdan yolu kesen düz kenarlı
dikdörtgen bloklar kaybolmalı; ★ ayak izleri biraz daha "yuvarlak" görünebilir (hücre içi eğim tepe yaptı) —
izler bozulduysa yalnız base 0 (0,1 m) için bilinear'a dönülür.
★ SONUÇ (Player 16:02, kamera 21.1, 3.2, 84.9): yolu kesen dikdörtgen kar blokları GİTTİ. Kalan ince düz
çizgiler weather/normal_map/light_loop kapalıyken de AYNI → kar değil, geometri (üçgen kenarı / vertex normal
aradeğerlemesi). Ayrı iş; açık.
★ Kullanıcı: kar örtüsü kaldırılınca çizgi YOK. Bulgu: arazi 512² yükseklik haritası yol bölgesinde pürüzsüz
(kırık yok); mesh 1 m ızgara, köşegen i0–i2. Karda N ≈ köşe normali (bury 0,96 → support = vWorldNormal),
albedo düz → üçgen içinde doğrusal normal aradeğerlemesinin kenarlarda kırılan eğimi (Gouraud/Mach bandı) görünür;
karsız zeminde normal haritası + doku bunu örter. 1 m ızgara izdüşümü ekran görüntüsüne çizildi; karlı karede
çakışma henüz DOĞRULANMADI (kar kapalıydı).

1. Aynı yerde (kamera ~21.8, 3.3, 86) yol ve yamaçta kar pürüzsüz; sert sınırlı blok/bant yok.
2. Yakın (<3 m) ayak izi / kar izleri eskisi gibi.
3. ★ Sinsi: köprü/masa üstü gibi zeminden 1–2 m yüksek yüzeylerde, 9 m'den uzakta, zemindeki kar/su örtüsü
   görünürse tolerans fazla geniş (2 m ızgara). Bloklar sürüyorsa bu aday YANLIŞ: sıradaki şüpheli normal
   haritası (normal_map kapalıyken bantlar kayboluyordu) — zemin katmanının döşenen normal dokusu.


## Yolda bloklu/şeritli ışık = TAA geçmişi (half derinlik) — 2026-12-16 (YALNIZ SHADER, Player yeniden açılınca)

Kanıt: yola ateş (game.input_inject fire), sonraki karelerde isabet ışığı ince YATAY şeritlerle sönüyor;
`viewport.set_taa enabled=false` iken şerit YOK (ışık temiz söner). Lamba/şimşek/namlu: aynı mekanizma.
Önceki "güneş acne / uzak sırt / bulut interleave" teşhisleri YANLIŞTI.
Kök (raster_taa.comp): geçmiş derinliği raw half; [0.5,1) aralığında adım 2^-11. Birkaç metredeki yol
derinliği ~0,998 → bir half adımı ≈0,4 log2 "sıçrama" → `split` (ağaç/sırt siluet ayrımı) düz yolda
half-eşit bantlarda >0 → mixedSky KIRPILMAMIŞ eski geçmişi %94 geri karıştırıyor → sönen ışık şeritte kalıyor.
Düzeltme: split *= smoothstep(2,4, |Δdepth|·2048) (birkaç half adımından küçük fark siluet değil).
Ek: clipHistory karanlık+durağan luminans geri eklemesi büyük ışık değişiminde (|fazla|/kutu > ~1,75) söner.
raster_taa.spv (+vk11) dağıtıldı. ★ TAA pipeline canlı yeniden kurulmuyor — Player'ı yeniden aç.

1. Yola ateş et / lamba yanıp sönsün: şerit olmamalı; ışık 1–3 karede pürüzsüz sönmeli.
2. Uzak ağaç–sırt siluetlerinde (yaprak arası gökyüzü) eskisi gibi titreme/hayalet OLMAMALI (split hâlâ
   gerçek derinlik boşluklarında çalışıyor).
3. ★ Sinsi: iğne yaprak arası ince parlak boşluklar daha çok kıpırdıyorsa clipHistory eşiği (0,75–1,75) dar.
4. Önceki partideki güneş gölgesi eğim sapması (material_preview_shadow_data) bu hatayla İLGİSİZ çıktı;
   zararsız ama doğrulanmadı — öğlen gölgeleri bozuksa geri alınacak aday o.


## Atış takılması — geçici VFX kaynakları — 2026-12-16 (C++, derleme bekliyor; 2. tur)

Ölçüm (Player, RoadValley 720p, game.input_inject fire): atıştan sonraki karede render CPU 2 → ~150 ms
(frame_timings `taa` evresi CPU p95 149 ms; GPU aynı). Kök: `TransientVfxRaster` alan/descriptor/pipeline
kaynaklarını efekt sönünce bırakıyor, sonraki atışta yeniden kuruyordu. 1. tur 30 s tutma ekledi;
kullanıcı derledi: ilk atış hâlâ takılıyor (beklenen: ilk kurulum).
2. tur: süre sınırı TAMAMEN söküldü (retainUntil yok) — kaynaklar yalnız hedef/çözünürlük değişince veya
viewport kapanınca bırakılır. Ayrıca record() boş karede de kaynakları KURAR (önceden ısıtma): kurulum
viewport'un ilk karesinde, atışta değil. Alan 44³ RGBA8 ≈ 340 KB.

1. Sahne açılıp ilk atış: takılma olmamalı. Ölçüm: viewport.reset_frame_timings, tek atış, 1 s sonra
   frame_cpu_p95_ms ~2–3 ms (önceden ~150). Aralıklı tek atışlarda da aynı.
2. Açılışın ilk karesi bir kez ~150 ms daha uzun olabilir (kurulum oraya taşındı) — normal.
3. ★ Sinsi: pencere boyutu değişince kaynaklar bırakılıp sonraki karede yeniden kurulur; boyut
   değiştirdikten hemen sonra bir takılma regresyon değildir. İlk atış HÂLÂ takılıyorsa artık bu yol
   değil: sıradaki şüpheli tembel derlenen sim çekirdekleri (SceneLog "remaining compile on first
   dispatch") ve namlu ışığının ilk açılışı.
## Alçak güneşte zemin şeritleri — eğime bağlı güneş gölge sapması — 2026-12-15 (YALNIZ SHADER, Player yeniden açılınca)

Belirti (RoadValley, saat ~17.3, güneş ~11°): bozuk lamba (`ss_valley_pole_2`) sönünce kar zemininde
düzenli şeritler. Lamba şeritleri ÜRETMİYOR, yanınca ÖRTÜYORDU. Güneş gölgesi kapalıyken şeritler yok
→ zeminin kendini gölgelemesi (acne): sabit ~6 cm derinlik sapması bu açıda yetmiyor.
Değişiklik: `material_preview_shadow_data.glsl::sunCascadeVisibility` — kademenin dünya texeli cinsinden
normal ofseti (x sinθ) + eğim derinlik sapması (x tanθ, en çok 4). Dağıtılan spv (+vk11):
material_preview_frag, _sphere_frag, _covered, _sdf_surface, _volume.
★★ SONUÇ (Player yeniden açıldı): şeritler SÜRÜYOR. shading profile shadows=off → yok, rayfusion_gi=off → var;
yani kaynak kademe gölgesi ama acne DEĞİL. Aday: güneş ~11°de uzak sırtın gölge sınırı düz zemini
sıyırıyor; sırt siluetinin texel basamakları zemine şerit olarak uzanıyor. Açık.
★★★ GÜNCEL (dik güneş, bulutlu, kuru zemin): şeritler EKRANDA YATAY, her lamba geçişinde (açılış ve
kapanış) ~2 karede tepe, ~8 karede sönüm — güneş gölgesi KAPALIYKEN DE aynı. Yani güneş gölgesi
DEĞİL; 8 kare = 0,125 zamansal karışım. FSR kapalı; TAA zaten her kare sürekli kipte. Aday: aralıklı
(interleave) çalışan bulut/atmosfer sahne katmanının geçmişi her ışık değişiminde (setLights →
resetAccumulation) sıfırlanıyor. Eğim sapması değişikliği bu hatayla İLGİSİZ çıktı. ★ Malzeme shader'ı canlı yeniden
yüklenmiyor — Player'ı yeniden aç.

1. Aynı yerde (kamera ~28, 1.4, 40; akşam güneşi) lamba sönükken zemin şeritsiz.
2. Ağaç/direk gölgeleri zemine hâlâ değiyor. Kopuksa normal ofset fazla.
3. ★ Sinsi: öğlen güneşinde fark OLMAMALI. Öğlen gölgeleri incelip kaybolduysa texelWorld hesabı yanlış
   (atlasRect.z'nin uv genişliği olduğu varsayımı).


## Yağmur şiddetine bağlı damla menzili — 2026-12-15 (YALNIZ SHADER, CANLI, ÖLÇÜLEMEDİ)

`cloud_common.glsl::cloudNearPrecipRange()`: yağmur/çiselemede menzil = near_range_m x
mix(0.3, 1, smoothstep(1, 8 mm/sa, kameradaki şiddet)), en az 2 m; kar tam menzil. Damla
alanı VE perde başlangıcı aynı fonksiyondan okur, aradaki metreler perdeye geçer.
Gerekçe: damla ızgarası şiddetten bağımsız ~4 ms (1080p) ödüyordu; hafif yağmurda görünmüyor.
Dağıtılan spv: cloud_scene, cloud_raster, cloud_sample (+vk11), raygen. ★ cloud_callable,
hair_closesthit, miss, volume_closesthit spv'leri bu değişiklikten ÖNCE de kaynaktan eskiydi;
dokunulmadı — RT yolunda bir sonraki toplu shader derlemesinde gelir.

1. Kamera hafif yağmurun (<2 mm/sa) altındayken damla katmanı maliyeti ~4 ms'den belirgin
   düşmeli (A/B: near_rain açık/kapalı farkı). Şiddetli yağmurda (>8) fark olmamalı.
2. Hafif yağmurda 2–3 m sonrası tek damla çizgileri yerine perde sisi; sınırda "duvar" yok.
3. ★ Sinsi: kar/karla karışık yağışta menzil KISALMAMALI (form id kontrolü). Kar alanı
   kısaldıysa form id okunuşu yanlış (state[0].y).


## cloud_scene yarım çözünürlük + derinliğe duyarlı paylaşım — 2026-12-15 (YALNIZ SHADER, CANLI)

`cloud_scene.comp`: her 2x2 bloğun sol üst pikseli çapa, çapalar grup içi paylaşımlı
bellekte; diğer pikseller kendi/sağ/alt/çapraz çapadan mesafesi en yakın olanı seçip
geçirgenliği kendi mesafesine ölçekler; %25'ten uzak (siluet) ise kendisi hesaplar.
C++ değişmedi. `viewport.reload_shaders` ile aynı oturumda A/B (kalabalık RoadValley,
1080p, fırtına): cloud_scene 15,85/13,59 → 11,44/11,90 ms. Tolerans sonsuz (salt çapa)
8,19 ms = bu yolun tabanı; kalan ~3,5 ms siluet pikselleri.
Ayrıca `material_preview_frag.spv` vulkan1.2 ile yeniden derlendi (betikteki regex; önceki
partide yanlışlıkla 1.3 verilmişti).

1. Yağmurlu sahnede yol/arazi üstündeki sis/perde blok blok değil, düz görünmeli.
   2x2 blok deseni = çapa seçimi yanlış (sAnchorDistance indeksi).
2. Ağaç silueti ile arkasındaki uzak dağ arasında hale/ışıma OLMAMALI. Varsa tolerans
   (CLOUD_SCENE_REUSE_TOLERANCE 0.25) siluetten geçiriyor; 0.1'e indir.
3. ★ Sinsi: şimşek anında paylaşım kapalı (her piksel hesaplar) — flaş karelerinde
   kısa süreli kare düşüşü bu yüzden; hata değil.


## Ana geçiş gölgelendirme profili (viewport.set_shading_profile) — 2026-12-15

Kalabalık RoadValley 1080p: main_pass 13,6 ms. Ne LOD (proxy 32 px dahil) ne ışık
(three_point −1,5 ms) açıkladı; yük malzeme shader'ının içinde. Ölçüm için shader'a
spec sabiti 13 (`RT_SPEC_PROFILE_OFF`) + mevcut sahne özellik sabitlerini zorla kapatma
eklendi. Dosyalar: `material_preview_frag.frag` (+ .spv, covered, sphere, vk11),
`include/Viewport/MaterialPreviewProfile.h` (YENİ, yalnız header),
`MaterialPreviewCoverage.cpp`, `VulkanViewportBackend.h` (**kMpSpecCount 13→14 —
struct düzeni değişti, eski .obj riski: SnowPatch/VulkanViewportBackend/Coverage aynı
derlemede**), `RtApiViewport.{h,cpp}`, `RtIpc.cpp`, `RtPython.cpp`, `RtPlayerIpcPolicy.h`,
overlay + üretilmiş descriptor.

1. **Player açılışı normal görünmeli.** Profil varsayılanı 0 = üretim shader'ı. Açılışta
   ek bir `[MaterialSpec] rebuilt` satırı OLMAMALI (applied başlangıcı 0). Görüntü farklıysa
   spec 13 yanlış okunuyor (entries[13] boyutu/offset).
2. `viewport.shading_profile` → `available` 12 ad, `off` [], `applied` true.
   Reddediliyorsa Player politika listesi (`RtPlayerIpcPolicy.h`) eksik.
3. `viewport.set_shading_profile off=['light_loop']` → bir kare içinde görüntü
   doğrudan ışıksız (yalnız ambient), log'da `rebuilt`, `applied` true. Sonra `off=[]` →
   görüntü birebir geri döner.
4. Ölçüm: `python scripts/test/measure_shading_profile.py --player` — her blok için
   main_pass farkı. Toplam "fark"ların main_pass'i aşması normal (bloklar örtüşür).
5. ★ **Sinsi başarısızlık:** bir bloğu kapatınca main_pass HİÇ değişmiyor ve görüntü de
   değişmiyorsa pipeline yeniden kurulmamıştır (`applied` false kalır veya
   `m_mpSpecFailed` — log'da `[MaterialSpec] Pipeline state not capturable`). Görüntü
   değişip süre değişmiyorsa o blok gerçekten ucuzdur; ikisini karıştırma.
6. Betik bitince `viewport.shading_profile` off=[] olmalı; kalırsa sahne yanlış
   aydınlanmış görünür ama hata vermez (profil kaydedilmez, Player yeniden açılınca sıfırlanır).


## ★★★ Raster/Player dokuları MİPSİZDİ → benekli yüzey, TAA'ya mahkûm (2026-12-15, yalnız `VulkanBackend.cpp`)

Bulgu (TAA kapalı, RoadValley, IPC ekran görüntüsü):
- Yolda ve karlı yamaçta dünyaya sabit tek piksellik koyu benekler vardı: 600x260'lık yol alanında ~3400 piksel. Benekler kareden kareye %97 aynı yerde kaldı.
- Ot gölgesi, ot kümesi gizleme, depth prepass ve kalite modu benek sayısını DEĞİŞTİRMEDİ.
- Kök sebep: `uploadTexture2D`, `VulkanViewportBackend` sahibi için `mipLevels = 1` yapıyordu. Yani raster görüntünün bütün albedo ve normal dokuları uzakta mip 0'dan okunuyordu.
- Gerekçe boyanan maskelerdi, ama yerinde ve bölge güncellemeleri artık mip zincirini yeniden üretiyor.

Değişiklik: viewport sahibi de tam mip zinciri alıyor (VRAM baskısı kademesi aynı). Mip > 1 olunca anizotropik filtre de kendiliğinden açılıyor.

✔ 2026-12-15 kullanıcı gözle doğruladı: benekler gitti. `resident_vram_mb` 3190'da kaldı; bu sayaç mip'leri saymıyor, VRAM artışını ölçmez. Ölçüm (TAA kapalı, sürekli mod): GPU karesi 7,80 ms (p95 8,77): main_pass 5,13, depth_prepass 1,42, shadow_atlas 0,80. Player sürecinin GPU belleği (Windows sayacı, ayrılmış) 3842 MB / 12288 MB. Mipsiz eski exe ile A/B yapılmadı.

Sırayla bak:
1. TAA KAPALI iken yol, kar ve iç mekân duvarında benek kayboldu mu? Kaybolmadıysa: exe eski ya da doku önbelleği eski oturumdan.
2. `viewport.texture_streaming_status` → `resident_vram_mb` yaklaşık 3190 → ~4250 (+%33) beklenir. Çok daha fazlaysa VRAM baskısı kademesine bak.
3. Boyama odası: fırça darbesi uzaktan bakınca da görünüyor mu? Görünmüyorsa: bir boyama yolu mip zincirini yeniden üretmiyor.
4. ★ Sinsi olan: geç yüklenen dokular VRAM baskısı yüzünden 4 mip'e kırpılabilir. Uzakta yine hafif benek görünür ve yarım düzelme sanılır.

---

## ★★ TAA yakın detay: Catmull-Rom geçmiş + yakında hafif ön bulanıklık (2026-12-15, yalnız `raster_taa.comp`)

Değişiklik (C++ yok, shader derlendi):
- Geçmiş okuması bilinear yerine 5 dokunuşlu Catmull-Rom. Sallanan yakın yaprak her kare yeniden süzülüp yumuşamıyor.
- 3x3 ön bulanıklık 10 m içinde KAPALI (0.45 → 0, hareketli kenarda 0.34 → 0); 10–25 m kademeli, 25 m ötesi eskisi gibi.
- Uzak (25 m+) ön bulanıklık 0.45 → 0.18, hareketli kenar 0.34 → 0.15: mip'ler gelince yalnız gerçek parıltıları eziyordu. Bozuksa: uzak yamaçta piksel kaynaması geri gelir.
- 10 m içinde kameraya göre hareket eden (sallanan) piksellerde blend tabanı 0.22: geçmiş ~4–5 kare. Kuru ot sallanırken yumuşamasın diye. Bedeli: sallanan yakın otta biraz daha alias/pırıltı; durgun içerik etkilenmez.
- Karışık gök (mixedSky) tutma yolu bilinear kopyayı kullanmaya devam ediyor (HDR gökte aşmayı önlemek için).

Sırayla bak:
1. Yakın köknar iğneleri/ince otlar TAA açıkken TAA kapalıya yakın keskin mi? Bozuksa: değişiklik yüklenmemiş (Player yeniden başlatılmadı).
2. Gökyüzü önünde ince dal kenarında parlak/koyu hale (halo) var mı? Varsa: Catmull-Rom aşması kırpılmıyor.
3. ★ Sinsi olan: durgun kamerada yakın yapraklarda ince 'kaynama' (piksel pırıltısı) geri gelmesi. Keskin görünür, ilk bakışta iyileşme sanılır. Varsa yakın katsayıyı 0 → 0.12'ye geri al (önceki onaylı değer).

---

## ★★★ Ders: gölge/prepass shader'ı `compile_shaders.ps1`'deki bayraklarla derlenmeli (2026-12-15)

Ne oldu:
- `material_preview_shadow.vert` elle `-O` olmadan ve yanlış hedefle derlendi.
- Aynı kaynaktan üretilen `material_preview_depth_prepass.spv`, ana geçişle (`material_preview.vert`, `-O`) son bitlerde farklı derinlik yazdı. `invariant gl_Position` ancak aynı optimizasyonla tutuyor.
- Belirti: ince köknar iğnelerinde benekli, ani beyaz/gri parlama. TAA açıkken azalıyor; gölge sanılıyor.

Doğru bayraklar:
- `material_preview_shadow` ve `material_preview_shadow_opaque`: `--target-env=vulkan1.3 -O`.
- `material_preview_depth_prepass`: `--target-env=vulkan1.2 -O -DRT_DEPTH_PREPASS=1`.
- `shaders_vk11` (Android): aynı bayraklar, `--target-env=vulkan1.1` ile.

Hepsi yeniden derlendi. Player yeniden başlatılınca beneklerin kaybolması gerekiyor.

---

## ★★ Ağaç gölgeleri rüzgârda sallanmıyordu (2026-12-15, Claude — C++ DERLEME: `MaterialPreviewShadow.cpp`; shader'lar DERLENDİ)

Neden (bugünkü gölge önbelleği değişikliğinden bağımsız):
1. 2026-12-14'ten beri sun kaskadları scatter'ı doğrudan global örnek tamponundan çiziyor. Rüzgâr paketi (`col3.w`) ise yalnız `raster_cull.comp`'un sıkıştırılmış kopyasına yazılıyor; yani gölgede rüzgâr yoktu.
2. Opak gölge shader'ı rüzgârı hiç uygulamıyordu (gövdeler).
3. Karo imzasında rüzgâr saati yoktu: sahnede başka bir şey değişmezse gölge karosu yeniden çizilmiyordu.

Değişiklik:
- Rüzgârlı scatter caster'ı (`windSway`) alfa (rüzgârlı) pipeline'dan çiziliyor.
- Doğrudan çizimde `materialMeta.z` = LOD seviyesi + 1. Shader paketi `gl_InstanceIndex*4+seviye` ile kuruyor.
- Rüzgâr saati karo imzasına eklendi.
- (Opak shader'daki `col3.w = 1` değişikliği GERİ ALINDI: eski exe ile çalışınca rüzgârlı gövde/yaprak gölgelerini dinlenik pozda çizdirdi; yapraklarda hızlı yanıp sönme oldu. Yeni C++ rüzgârlı caster'ı zaten alfa yoluna gönderiyor.)

Sıra:
1. Rüzgârda ağaç gölgeleri yakında sallanmalı. Orta/uzak kaskadda daha düşük hızla sallanır; bu beklenen.
2. `viewport.frame_timings`: `shadow_atlas` GPU süresi bir miktar artar (rüzgârlı karolar her kare çiziliyor). 1 ms'den fazla artarsa haber ver.
3. ★ Sinsi durum: gölge sallanıyor ama gövdeden kopuk ya da ağaçla senkron değilse, LOD seviyesi yanlış eşleniyor demektir. Gölge ağaçla aynı yöne ve aynı anda eğilmeli.

---

## ✔ Toplu CPU partisi CANLI (exe 15:38) + osiloskop iç döngüsü (C++ DERLEME bekliyor: yalnız `DynamicTextures.cpp`)

Ölçüm, fırtına açık:
- HUD sim 6,7 → 3,75 ms; fps 53.
- Player işlemi tek çekirdeğin %56'sından %45'ine indi.
- `shadow.atlas.caster_cache` 1,4 ms/kare → listede yok. Kare başına `caster_cache_partial` ~1, `_full` 0.
- `player.advance.audio` 2,0 → 0,35 ms (`weather_reactions` 0,14 ms; `thunder` listede yok).
- Yeni zamanlayıcılar (kare başına):
  - `live_tick.game.dynamic_textures` 0,42 ms: osiloskobu CPU'da çiziyor, 131k piksel × 30 fps. Ayrıca yükleme `publish_material.114` 0,51 ms/çağrı.
  - `live_tick.game.combat` 0,07 ms.
  - `anim.model.5/10/12` 0,16–0,20 ms (NPC'ler); `anim.model.8/9` ~0,07 ms; `anim.bone_attachment` 0,02 ms.
- Yükselenler (sonraki adaylar):
  - `simulation.timeline` 0,24 → 0,56 ms.
  - `shadow.atlas.record` 0,70 → 0,92 ms.

Bu derleme:
- `drawScope` iç döngüsü: sütun terimleri önceden hesaplanıyor; gürültü sıfırken rastgele sayı yok.
- Beklenen: `live_tick.game.dynamic_textures` 0,42 → ~0,15 ms.
- Görsel: Relay 07 osiloskobu aynı görünmeli: ızgara, tarama çizgisi, ışın.

---

## ★★★ Toplu CPU partisi: ses 2 + gölge önbelleği kısmi + modül/animasyon ölçümü (2026-12-15, Claude — TEK DERLEME)

Bu derlemeye girenler:
- Ses 2. partisi (aşağıdaki bölüm).
- Gölge caster önbelleği hedefli güncelleme.
- Tehlike bölgesi kancasındaki kopya.
- Modül kancaları ve animasyon için model başına zamanlayıcılar.

Değişiklikler:
1. **Gölge caster önbelleği**: yeni başlık `include/Viewport/ShadowCasterDirty.h` (vcxproj'a eklendi).
   - Neden: dönen taret ve NPC'ler her kare `markRasterShadowCacheDirty()` çağırıyordu. Her kare bütün mesh'ler ve bütün örnekler geziliyordu (1,4 ms/kare), ayrıca sahne sınırları ve materyal özeti yeniden hesaplanıyordu.
   - Artık hangi mesh'in değiştiğini bilen dört yol yalnız o mesh'i işaretliyor: `uploadRasterInstanceBuffer`, `setRasterInstanceTransformsForNodes`, refit, patch/update triangles.
   - Önbellek yalnız o girdileri yeniliyor. Sahne sınırları yalnız büyüyor.
   - Tam yeniden kurulum şu durumlarda sürüyor: yapısal değişiklik, mesh sayısı değişimi, bayat yerel özetler.
   - `VulkanBackend.h` DEĞİŞMEDİ.
2. **Tehlike bölgeleri** (`GameHazards.cpp`): her tick alınan `components().snapshot()` kaldırıldı; yerine kayıt revizyonuna bağlı bir kimlik listesi var.
   - `addTag` yeni varlık oluşturunca artık revizyonu da artırıyor.
3. **Zamanlayıcılar**:
   - `runtime.clock.live_tick.<modül>`
   - `anim.model.<model>`
   - `anim.bone_attachment`
   - `shadow.atlas.caster_cache_full` / `_partial` sayaçları.

Sıra:
1. `perf.list`: `shadow.atlas.caster_cache_partial` kare başına ~1 olmalı; `_full` ~0 olmalı. `shadow.atlas.caster_cache` 1,4 ms'den belirgin düşmeli.
   - `_full` hâlâ her kare artıyorsa başka bir yol tam işaret koyuyor demektir. Önce `syncRayFusionSpheresFromGroups` ve `refreshRasterScatterInstances`'a bak.
2. `audio.tick.weather_reactions` ve `audio.tick.thunder` ~0,1 ms altına inmeli (ses 2. partisi).
3. `runtime.clock.live_tick.*` ve `anim.model.*`: hangi modül ve hangi modelin pahalı olduğunu oku. Bu bir sonraki partinin hedefi.
4. Görsel: taret dönerken gölgesi de dönmeli; NPC yürürken gölgesi onu izlemeli; dönen taretin yakınındaki çimen gölgesi bozulmamalı.
5. ★ Sinsi durum: hareket eden nesnenin GÖLGESİ eski yerinde donup kalırsa hedefli işaret o mesh'e ulaşmıyor demektir.
   - Nesnenin kendisi doğru yerde çizilir, yalnız gölgesi kalır. Uzaktan bakınca "gölge biraz geride" gibi makul görünür.
   - Taret dönerken gölgesi de dönmeli; bunu yakından kontrol et.

---

## Ölçüm: Player CPU envanteri, toplu optimizasyon için (2026-12-15, exe 14:33)

İşlem toplamı 16 çekirdeğin %3,5'i, yani tek çekirdeğin %56'sı.
- Ana iş parçacığı %42,5.
- Kalan ~%14 yaklaşık 60 işçi iş parçacığına dağılmış; her biri ≤%1.
- Ana iş parçacığı, `perf.list` 5 s penceresi (ms/s ≈ binde bir çekirdek; ~52 kare/s):

| Kalem | ms/s | Kare başına | Not |
|---|---|---|---|
| `player.advance.audio` | 103 | 2,0 ms | Ses 2. partisi derlenince ~10 bekleniyor |
| `shadow.atlas.caster_cache` + `record` | 72 + 38 | 2,1 ms | Önbellek HER KARE kirli sayılıyor: dönen taret ve NPC'ler; bütün mesh ve scatter örnekleri baştan geziliyor |
| `runtime.step.animation` | 40 | 0,77 ms | NPC iskelet animasyonu |
| `player.advance.raster_transform_sync` | 30 | 0,59 ms | |
| `runtime.clock.module_live_tick` | 29 | 0,55 ms | Oyun modülü kancaları; hangi modül olduğu henüz ayrılmadı |
| osiloskop dokusu (`publish_material.114`) | 16 | 0,31 ms | 30 fps, 512×256 |
| `skinned_vertices` | 15 | 0,30 ms | |
| `simulation.timeline` | 12 | 0,24 ms | |
| Jolt | 6 | 0,12 ms | |

- Ana iş parçacığının geri kalanı GPU'yu bekliyor: sahne GPU'ya bağlı, GPU karesi 13,8–18,3 ms.
- Toplu turda öncelik sırası: gölge caster önbelleğinin kısmi güncellenmesi (yalnız hareket edenler) → modül kancalarının ayrıştırılması → animasyon.

---

## Ölçüm: fırtınanın maliyeti artık yalnız GPU'da (2026-12-15, exe 14:33; ses 2. partisi bu exe'de YOK)

`viewport.frame_timings`, 5 s pencere, fırtına açık | kapalı:
- GPU karesi 18,33 | 13,80 ms (+4,5 ms); CPU karesi 3,43 | 3,25 ms.
- `cloud_scene` 5,81 | 2,41 ms (+3,4); `cloud_raster` 1,97 | 0,84 ms (+1,1). Diğer aşamaların hepsi ±0,02 ms.
- CPU tarafında fırtına çağrı başına hiçbir kalemi büyütmüyor. `player.advance.audio` iki durumda da 2,8–3,3 ms; HUD sim 6,5 | 5,9 ms.

Sonraki aday: `cloud_scene` içinde fırtına hücresinin hacim adımlaması. Ölçmek için `viewport.reload_shaders` ile shader A/B yapılabilir.

---

## ★★ Ses: tepki döngüsü + tick başına belge kopyaları (2026-12-15, Claude — C++ DERLEME: `AudioService.h` → ~52 TU)

Ölçüm (14:25 exe): `audio.tick.weather_reactions` 1,34 ms, `audio.tick.thunder` 0,76 ms.

Değişiklik:
1. `AudioService::tickReactions`: belge revizyonu değişince bir atlama listesi kuruluyor.
   - "Boşta" yayıcı: sürücüsü manual, otomatik değil, fiziksel üretici değil. RoadValley'de 125 yayıcının 123'ü böyle.
   - Boşta yayıcının kontrolü ve zarf sıfırlaması yalnız bir kez yapılıyor (eski `evaluate` de her tick bunu yapıyordu).
   - Sesi çalan veya yönetilen boşta yayıcı yine tam yoldan geçiyor (`apply`, durdurma).
2. `AudioService::document()`: canlı belgeye salt-okur başvuru.
   - `tickCloudThunder` (şimşek açıkken her tick) ve `tickDomainAudioInputs` (her tick) artık `snapshot()` ile bütün belgeyi kopyalamıyor.

Sıra:
1. `perf.list`: `audio.tick.weather_reactions` ve `audio.tick.thunder` ~0,1 ms altına inmeli; `player.advance.audio` 0,5 ms altına.
2. Manuel bir sesi IPC ile çal (`audio play`): ses çalarken gain/konum güncellenmeli, durdurunca susmalı.
   - Çalmıyorsa ya da donuk kalıyorsa atlama listesi sesli yayıcıyı da atlıyor demektir.
3. Fırtınada şimşekten sonra gök gürültüsü gelmeli.
4. ★ Sinsi durum: bir yayıcının sürücüsü IPC ile manual'dan wind'e çevrilince rüzgârla tepki vermeye başlamalı.
   - Başlamıyorsa revizyon artmamış ve yayıcı boşta listesinde kalmış demektir. Hata vermez; ses sadece sessiz kalır.

---

## ✔ Ses syncScene düzeltmesi CANLI (exe 14:25)

- `player.advance.audio` 3,3 → 2,3 ms/çağrı; `audio.tick.sync_scene` 0,20 ms.
- HUD sim 5,6 ms; fırtına açıkken fps 52,9.
- Kalan ses maliyeti:
  - `weather_reactions` 1,34 ms/çağrı: `AudioService::tickReactions` her tick 250 yayıcının hepsini geziyor (string kopyası, `reactions.evaluate`, JSON okumaları), otomatik olmayan ve çalmayan yayıcılar dahil.
  - `thunder` 0,76 ms/çağrı.
- Görsel/işitsel kontroller (taret sesi yönü, IPC ile bağlı yayıcı konumu) kullanıcıda.

---

## ★★ Ses tick'i: bağlı yayıcı varken her tick 250 yayıcı yeniden yayınlanıyordu (2026-12-15, Claude — C++ DERLEME: `AudioService.h` → ~52 TU)

Ölçüm: `player.advance.audio` 3,3 ms/çağrı, 0,6–1/tick. Artık en büyük CPU kalemi.

Kök neden (kod okuması; bu partideki zamanlayıcılar doğrulayacak):
- `audio::syncScene` için bir yayıcının nesneye bağlı olması yetiyor (RoadValley'de taretlere bağlı olanlar var). O andan itibaren her tick:
  - `snapshot()` bütün ses belgesinin derin kopyasını çıkarıyor: 250 yayıcı, `generator_history` dahil;
  - HER yayıcı için `resolvedPose` çağrılıyor. Her çağrı JSON yazıyor ve yayıcıyı doğrusal olarak arıyor (`find("emitters", id)`): toplam O(n²).

Değişiklik:
1. `AudioService::documentRevision()`: her authoring işleminde (`isAuthoring`), ayrıca restore ve clear'da artıyor.
   - `generation()` kasıtlı olarak değişmedi; bake ve history işleri onunla anahtarlı.
2. `syncScene`: tam geçiş yalnız revizyon değişince, ya da Studio'da bir ses kaynağı seçiliyken çalışıyor.
   - Aradaki tick'lerde yalnız bağlı yayıcılara bakılıyor; ebeveyn matrisi değişmediyse yayın atlanıyor.
3. `audio::tickRuntime` adım zamanlayıcıları: `audio.tick.{transport,sync_scene,listener,weather_reactions,acoustics,thunder}`.

Sıra:
1. `perf.list` → `audio.tick.sync_scene` ~0,05 ms altına inmeli; `player.advance.audio` ise kalan adımların toplamı olmalı.
   - Hâlâ büyükse `weather_reactions` adayı: `tickReactions` her tick 250 yayıcıyı geziyor.
   - `acoustics` adayı: 250 ms'de bir çalışan GPU akustik sorgusu.
2. Taret dönerken ona bağlı ses (rifle-shot vb.) yönüyle birlikte dönmeli.
   - Ses eski yönden geliyorsa matris karşılaştırması yanlış atlıyor.
3. ★ Sinsi durum: bağlı bir yayıcının yerel konumu IPC ile (`audio update`) değiştirilince ses yeni yere geçmeli.
   - Geçmiyorsa revizyon artmıyor ve önbellek eski konumu kullanıyor. Hiçbir hata vermez; ses sadece biraz yanlış yerden gelir.

---

## ✔ Player "sim" zinciri CANLI ölçüldü (2026-12-15 14:05 exe)

| | Başlangıç | Şimdi (fırtına açık / kapalı) |
|---|---|---|
| HUD sim | 18–19,5 ms | 6,7 / 5,5 ms |
| fps | ~45 | 53 / 59 |
| simulation_tick | 11,6 ms | 2,2 / 2,1 ms |
| lights | 9,1 ms/çağrı | 0,17 ms/çağrı |
| osiloskop dokusu | 10,6 ms/çağrı | 0,50 ms/çağrı |
| surface_cache_rebuild | 1,95–2,9/tick | 0 |

- `bounds_rigid_reuse` 15/tick ve `obb_rigid_reuse` 25/tick; ikisi de bedava.
- Fırtına artık yalnız GPU'da maliyetli: fps farkı 53 → 59.
- Görsel kontroller (kullanıcıda bekliyor): namlu ışığı zamanında ve doğru yerde mi? Kıvılcımlar dönen taretin doğru noktasından mı çıkıyor? Osiloskop akıyor mu?

Açık:
- `player.advance.audio` 3,3 ms/çağrı (0,6–1/tick): en büyük CPU kalemi.
- Taret ölçek kayması.
- Fırtınanın GPU maliyeti: cloud_scene ve cloud_raster.

---

## ★★★ Işık yüklemesi beklemesiz + bounds için rigid yeniden kullanım (2026-12-15, Claude — C++ DERLEME: `VulkanBackend.cpp` + `scene_data.h` GENİŞ)

Önceki parti CANLI ve ölçüldü (exe 13:44):
- `publish_material.114` 10,6 → 0,49 ms/çağrı; `module_publish` 7,5 → 0,3 ms/tick.
- HUD sim 19,5 → 13,2 ms (fırtına açık) / 11,7 ms (kapalı). Fps 50 / 55.

Bu partide:
1. `VulkanBackendAdapter::setLights` artık `waitIdle` yapmıyor.
   - Önce: 0,28 çağrı/tick, 9,1 ms/çağrı fırtına açıkken, 7,4 ms kapalıyken; GPU yüküyle uzuyordu.
   - Şimdi: ışık tamponu yerinde ve beklemesiz güncelleniyor (`uploadLightsAsyncImpl`). Staging'den kopya, önceki tüm gönderimlere karşı bariyer, fence ile serbest bırakma.
   - Yalnız tampon büyümek zorundaysa ya da tüm ışıklar silindiyse eski senkron yol çalışıyor.
   - `VulkanBackend.h` DEĞİŞMEDİ.
2. `resolveObjectBoundsForSimulation`: düğüm matrisi önbellek kurulduğundan beri katı biçimde değiştiyse önbellekteki kutunun 8 köşesi yeni poza taşınıyor.
   - Merkez tam korunuyor; kutu muhafazakâr, yani gerçek sınırdan hiç küçük değil.
   - Yeni sayaçlar: `sim.collider.bounds_rigid_reuse` ve `bounds_reuse_not_rigid`.
   - Önce: `rebuild_by.bounds` 1,25/tick, çağrı başına ~1,1 ms; aynı istek OBB önbelleğini de siliyordu (`obb_skip_no_memo` 1,1/tick).

Sıra:
1. `player.advance.lights` ms/çağrı: 7–9 → <0,5.
   - Bozuksa: ateş sırasında namlu ışığı bir kare geç ya da yanlış yerde görünebilir. Bu bir sıralama sorunu demektir; ışık tamponu bu bariyerle örtülmeyen başka bir kuyrukta okunuyor olabilir.
2. `sim.collider.surface_cache_rebuild` ~0/tick; `bounds_rigid_reuse` ~1,25/tick; `obb_skip_no_memo` ~0.
   - `bounds_reuse_not_rigid` çıkıyorsa kaynak ölçekleniyor ya da eğiliyor.
3. Fırtına aç/kapa: HUD sim'in iki durumda eşit olması beklenir.
4. Görsel kontrol: taret ateş ederken kıvılcım ve namlu efekti, dönen taretle birlikte doğru yerden çıkmalı.
   - Efekt taretin eski yönünde kalıyorsa yayıcı konumu bounds'tan okunuyor ve delta ters tarafta.
5. ★ Sinsi durum: muhafazakâr kutu döndükçe biraz büyür; yalnız 45°'de belirgin. Bu kutuyu SINIR olarak kullanan bir tüketici (ör. bir domain kutusu) dönen kaynakta biraz geniş olur. Bu bir HATA DEĞİL, ama görsel bir "şişme" olarak raporlanabilir.

Açık: ses 3,4 ms/çağrı (0,8/tick); taret ölçek kayması.

---

## ★★★ Dinamik doku yüklemesi GPU'yu BEKLİYORDU + yüzey yeniden kurulumunun tüketicisi (2026-12-15, Claude — C++ DERLEME: `VulkanBackend.cpp` + `scene_data.h` GENİŞ)

Ölçüm (exe 13:18 + yayın ölçümleri):
- `module_publish` 7,5 ms/tick. Tamamı TEK malzemeden: `publish_material.114`, 0,7/tick × 10,6 ms/çağrı.
  - Kaynak Dynamic Textures: `relay_scope`, 512×256 osiloskop, 30 fps.
  - Tümünü yeniden yükleme yolu (`renderer.material_update_fallback_all`) TETİKLENMEDİ.
- Kök neden: `VulkanBackendAdapter::updateTexture2DInPlace` → `m_device->waitIdle()` + üç senkron submit. CPU her doku karesinde bütün GPU karesini bekliyordu.
  - Fırtına "sim" süresine +5 ms ekliyordu çünkü bekleme GPU işiyle birlikte uzuyor.
  - Kullanıcının "NPC'ler ölünce 50 fps" gözlemi muhtemelen osiloskop girişinin (`ss_relay_channel`) ya da ateşin durmasıyla ilgili. Bu derlemeden sonra doğrulanacak.

Düzeltme:
- `updateTexture2DInPlace` artık `updateTexture2DRegion` (Faz 4A) deseninde:
  - tek komut tamponu, sırayla bariyerler, mip zinciri `regenerateMipChainRegion`;
  - `endSingleTimeCommandsAsync(cmd, staging)`; `waitIdle` YOK.
- Ayrıca `getSurfaceMeshCacheForObject` artık çağıranı etiketliyor: `sim.collider.rebuild_by.{obb,bounds,surface_sample,mesh_resolver,mesh_volume,sdf_bake,other}`.
  - Gerekçe: yeniden kurulum 2,86/tick ama yalnız 1,64'ü OBB yolundan. Ötekini başka bir tüketici yapıyor ve OBB önbelleğini de siliyor.

Sıra:
1. `publish_material.114` ms/çağrı: 10,6 → ~0,3 ms (paketleme + staging yazımı); `module_publish` ~0,3 ms/tick.
   - Bozuksa: `material_update_fallback_all` > 0 ise `updateTexture2DInPlace` false dönüyor demektir (format/boyut uyuşmazlığı).
2. Görsel kontrol: Relay 07 osiloskop ekranı akmaya devam etmeli.
   - Donuk görünüyorsa yükleme sıralanmıyor.
   - Uzaktan bakınca eski görüntü görünüyorsa mip zinciri yeniden üretilmiyor.
3. Fırtına aç/kapa: paneldeki "sim" artık fırtınayla değişmemeli.
   - Değişiyorsa başka bir CPU→GPU beklemesi var. Bilinen biri: `setLights` da `waitIdle` yapıyor, çağrı başına ~2,9 ms, 0,3/tick.
4. `sim.collider.rebuild_by.*`: obb dışında ~1,2/tick çıkan etiket ikinci tüketicidir.
5. ★ Sinsi durum: kare süresi düzelir ama osiloskop yüklemesi bir kare geç görünebilir. Bu beklenen bir durum, hata değil.

Açık: `setLights` `waitIdle`; ses 3,9 ms/çağrı; taretlerin ölçek kayması.

---

## ★★ `module_publish` 11 ms → modül ve malzeme başına ölçüm (2026-12-15, Claude — C++ DERLEME: yalnız `RuntimeSceneViewer.cpp` + `Renderer.cpp`)

Taret düzeltmesi CANLIDA ÇALIŞTI (exe 13:18):
- `surface_cache_rebuild` 1,95 → 0,2/tick; `obb_resolve` 4,0 → 0,4 ms; `simulation_tick` 11,6 → 3,1 ms.
- Kalan 0,2/tick `obb_skip_no_memo`: ilk derleme ya da başka bir tüketici. Küçük, ayrıca bakılmadı.

Yeni en büyük kalem: `player.advance.module_publish` 10,6–11 ms/tick (önceki ölçümlerde 1,3–2,8).
- Islak boya boşta (`paint.wet_status`: host download 0, yeni kopya yok). Kalan yayıncılar Dynamic Textures ve LightEmission.
- İkisi de yalnız malzeme kimliği listeliyor. Maliyet `Renderer::updateBackendMaterial` içinde olmalı.
- Bu fonksiyon `backend->updateMaterial` reddederse BÜTÜN malzemeleri yeniden yüklüyor (`updateBackendMaterials`).
- Kullanıcı: NPC'ler ölünce fps 50'ye çıkıyor. Taret/NPC ateşi (namlu alevi, ışık yayımı) her tick malzeme ve ışık güncellemesi üretiyor olabilir.
- `player.advance.lights` ayrıca çağrı başına ~3,7 ms (0,32 çağrı/tick).

Ölçüm eklendi:
- `player.advance.publish.<modül>`: hook süresi.
- `player.advance.publish_material_from.<modül>`: modülün tick başına bildirdiği malzeme sayısı.
- `player.advance.publish_material_sync` ve `player.advance.publish_material.<id>`: malzeme başına senkron süresi.
- `renderer.material_update_fallback_all`: tüm malzemeleri yeniden yükleme yolu.

Sıra:
1. NPC'ler canlıyken `perf.list`: hangi `publish_material.<id>` her tick, kaç ms? `material_update_fallback_all` sayımı > 0 mı?
   - fallback ≈ tick sayısı ise: bir malzemenin tekil güncellemesi her tick reddediliyor ve hepsi yeniden yükleniyor. Asıl düzeltme, reddin nedeni.
2. NPC'leri öldür, tekrar ölç. 11 ms kaybolmalı; kaybolmazsa kaynak NPC değil.
3. ★ Sinsi durum: `publish_material.<id>` toplamı küçük ama `module_publish` büyükse, maliyet hook'un kendisinde (Dynamic Textures `collect` / kamera kaynağı).

---

## ★★ Taret düzeltmesi 1. tur ETKİSİZ çıktı → atlama dalları sayaçlandı (2026-12-15, Claude — `scene_data.h`, GENİŞ yeniden derleme)

Derleme sonrası ölçüm (exe 12:54, header 12:31; düzeltme içinde): `surface_cache_rebuild` hâlâ 1,95/tick, 4,66 ms; `pose_or_handle_miss` 1,95/tick.
Yeni `obb_node_rigid_reuse` ve `obb_reuse_not_rigid` sayaçlarının HİÇBİRİ çıkmadı. Yani taret çağrıları yeniden kullanım bloğuna ya hiç girmiyor ya da sessizce atlıyor.

Bu turda:
- Bloktan her çıkış sayaçlı:
  - `sim.collider.obb_skip_no_memo`: OBB önbelleği yok. Başka bir çağıran yüzeyi kurup önbelleği silmiş olabilir.
  - `obb_skip_epoch`
  - `obb_rest_expired`
  - `obb_skip_no_source_matrix`
  - `obb_skip_transform_unresolved`
  - `sim.collider.build_transform_unresolved`: yeniden kurulumda düğüm matrisi çözülemedi.
- Dinlenik poz kaydı bozuksa artık düğüm matrisine düşülüyor.

Sıra:
1. Taretler dönerken `perf.list` → `sim.collider.*` sayaçlarına bak.
   - Beklenen: `obb_node_rigid_reuse` ~1,9/tick, rebuild ~0.
   - Değilse tick başına ~1,9 çıkan `obb_skip_*` sayacı nedeni söyler:
     - `no_memo` → yüzeyi doğrudan isteyen başka bir tüketici var.
     - `no_source_matrix` / `build_transform_unresolved` → `resolveObjectTransformForSimulation` taret düğümünü bulamıyor.
2. Önceki bölümdeki görsel kontrol ve ölçek kayması notu geçerli.

---

## ★★ Taret çarpıştırıcısı her tick yüzey kuruyordu (2026-12-15, Claude — C++ DERLEME, `scene_data.h` → GENİŞ yeniden derleme)

Ölçüm, RoadValley Player, yeni `player.advance.*` zamanlayıcılarıyla:
- HUD "sim" 18 ms; bölümlerin toplamı artık bunu karşılıyor.
  - `simulation_tick` 11 ms. Bunun 8,3 ms'si: `sim.collider.surface_cache_rebuild` 4,6 + `obb_resolve` 3,7.
  - `player.advance.audio` 3,6 ms.
  - `player.advance.module_publish` 1,3–2,3 ms.
- Fırtına açık/kapalı bu ölçümde fark yaratmadı (18,1 / 18,4 ms).

Kök neden:
- Üç parçacık sistemi (kıvılcım, atış efekti, toz) aynı 42 ObjectOBB çarpıştırıcıyı kullanıyor; ikisi taret: `ss_sentry` ve `ss_sentry_east`.
- Taretler içe aktarılmış modelin DÜĞÜMÜ; düz mesh değiller, facade üçgenlerinden okunuyorlar.
- Hızlı yol (`obb_rigid_reuse`) yalnız düz mesh'in dinlenik poz kaydıyla çalışıyordu.
- Taret döndükçe `pose_or_handle_miss` 1,9/tick → 35 bin üçgen her tick yeniden kuruluyordu.
- Aralıklı görünmesinin nedeni: taretler yalnız nişan alırken dönüyor.

Düzeltme: `resolveObjectOBBForSimulation`. Dinlenik poz kaydı yoksa, önbelleğin kurulduğu andaki düğüm matrisi (`surface_cache_source_matrix_`) ile canlı düğüm matrisi arasındaki katı fark OBB'yi yeni poza taşıyor. Yeni sayaçlar: `sim.collider.obb_node_rigid_reuse` ve `sim.collider.obb_reuse_not_rigid`.

Sıra:
1. Taretler dönerken `perf.list` → `surface_cache_rebuild` ~0/tick olmalı; `obb_node_rigid_reuse` ~1,9/tick; `simulation_tick` ~2,5 ms; HUD sim ~10 ms düşmeli.
   - Bozuksa: `obb_reuse_not_rigid` artıyorsa delta katı değil (ölçek ya da eğim). `pose_or_handle_miss` sürüyorsa memo ya da epoch düşüyor.
2. Kıvılcım/atış görsel kontrolü: kıvılcımlar dönmüş taretin gövdesinden sekmeli. Taretin eski yönünde, havada sekiyorsa delta yanlış tarafta çarpılıyor demektir.
3. ★ Sinsi durum: taretlerin ölçeği yavaşça küçülüyor (x/z 0,999928 → 0,999926, 3 saniyede). Yaw dönüşü muhtemelen matrisi yeniden normalize etmeden biriktiriyor. Bu düzeltme bundan etkilenmez: ölçek farkı eşiği aşınca tek bir yeniden kurulum olur. Ama taret saatler içinde gözle görülmeden küçülür. Kaynağı ayrıca bulunmalı.

Sıradaki CPU kalemleri: `player.advance.audio` 3,6 ms (sahnede 250 ses yayıcısı var) ve `module_publish` 1,3–2,3 ms.

---

## ★ Player HUD "sim" süresinin ölçülmeyen ~10 ms'si (2026-12-15, Claude — C++ DERLEME GEREKİR)

Ölçüm, RoadValley, aynı oturum:
- HUD "sim" değeri `advance_ms_avg`, yani bütün `RuntimeSceneViewer::advanceRuntime`.
  - Fırtına kapalı: 13 ms. Fırtına açık: 18 ms.
- İçindeki `player.advance.simulation_tick` yalnız 2,4–2,6 ms. Kalan ~10,5 ms'nin zamanlayıcısı yoktu.
- Fırtınayla gelen +5 ms, GPU'daki cloud_scene + cloud_raster artışıyla aynı büyüklükte. Bu, advance içinde bir GPU beklemesine işaret ediyor.
- Kullanıcının "fırtına kapanınca sim yarıya iniyor" gözlemi bundan geliyor. Fırtına CPU işi eklemiyor.

Değişiklik: `src/Core/RuntimeSceneViewer.cpp` `advanceRuntime` içindeki her bloğa `RTPERF_FRAME_SCOPE("player.advance.*")` eklendi:
- atmosphere, post_tick, deform_refit, rt_scene_geometry, raster_rebuild, skinned_vertices
- particle_upload, scatter_refresh, audio, cloud_push, world_sync, gas_volumes
- materials, module_publish, lights
- Yalnız ölçüm; davranış değişmedi.

Sıra:
1. `perf.list` → `player.advance.*` toplamı, `player.display` `frame.advance_ms_avg` değerine ±1 ms yaklaşmalı.
   - Hâlâ büyük bir boşluk varsa bekleme `advanceRuntime` dışında, ya da zamanlayıcısı olmayan bir yerde (sinyal/önbellek döngüsü).
2. Fırtına aç/kapa. ~5 ms oynayan bölüm, GPU'yu bekleyen yerdir.
3. ★ Sinsi durum: bir bölümün ms'i büyük ama çağrı sayısı tick başına <1 ise ortalama yanıltır. ms/tick ile çağrı/tick'e birlikte bak.

Ayrı ve aralıklı bulgu: bir dönem `sim.timeline` 9 ms/tick ölçüldü (`sim.collider.surface_cache_rebuild` 4,6 + `obb_resolve` 4,0); kendiliğinden geçti. Hangi düğüm olduğu açık; bu derlemede ele alınmadı.

---

## ★ `viewport.reload_shaders`: shader sıcak yeniden yükleme (2026-12-15, Claude — C++ DERLEME GEREKİR)

Gerekçe: hava rüzgârla sürükleniyor, bu yüzden Player yeniden açılışları arası shader A/B'si farklı bir gökyüzünü ölçüyordu (aynı durum 1,06 ve 2,72 ms). Önce/sonra AYNI oturumda ölçülmeli.

Dosyalar:
- `Backend/CloudShaderReload.h`: yeni başlık.
- `VulkanDeviceClouds.cpp`: uygulama. İki projede de derleniyor; yeni .cpp yok, vcxproj değişmedi.
- `RtApiViewport.h/.cpp`: `reloadShaders`.
- `RtIpc.cpp`, `RtPython.cpp`: `viewport.reload_shaders` ve `rt.viewport.reload_shaders(names=None)`.
- `RtPlayerIpcPolicy.h`: Player izni.
- Overlay girdisi ve yeniden üretilmiş descriptor'lar. Audit OK.

Kapsam: `cloud_scene`, `cloud_raster`, `cloud_resolve`, `cloud_shadow`, `cloud_cells`, `cloud_volume_gen`.
- Bunların layout'ları ve descriptor set'leri modülden ayrı kuruluyor; pipeline yerinde değiştirilebiliyor.
- Yeni .spv aynı bağlamaları ve push bloğunu korumalı.
- Yükleme öncesi cihaz `waitIdle` ile boşa alınıyor.
- Bilinmeyen ad ya da okunamayan dosya, hiçbir cihaza dokunmadan reddediliyor.
- Derlenemeyen modül eski pipeline'ı bırakıyor ve çağrı başarısız dönüyor.

Sıra:
1. `viewport.reload_shaders {}` → `reloaded` altı adı içermeli, `devices` ≥ 1.
   - Bulutsuz sahnede pipeline'lar kurulmamış olabilir; o durumda adlar `skipped`'te görünür. Bu bir hata DEĞİL.
2. `names:["cloud_scene"]` ile çağır. Görüntü ve `frame_timings` değişmemeli.
   - Bozuksa: siyah ya da bozuk bulut görürsen pipeline yanlış layout'la kuruluyor demektir.
3. `names:["yok"]` → hata: `not reloadable: yok`.
4. ★ Sinsi durum: Player `x64/Release/shaders`'tan okur. Dosyayı yalnız `source/shaders`'a koyarsan yeniden yükleme başarılı döner ama ESKİ .spv'yi yükler. Yanıttaki `directory` alanına bak.

✔ CANLI DOĞRULANDI (derleme sonrası): `{}` → 6/6 reloaded, devices 1, directory `shaders`; `names:["cloud_scene"]` → yalnız o; `names:["yok"]` → hata.

Fırtına ve sim (CPU) ölçümü, aynı oturum:
- `storm_enabled` açma/kapama CPU bölümlerinde FARK YARATMIYOR. Sim/tick: kapalı 2,25 ms, açık 2,6 ms. Çarpıştırıcı yeniden kurulumu: 0.
- Kare hızı: kapalı ~61 tick/s, açık ~45 tick/s. Fark GPU'dan: cloud_scene 2,2 → 5,5–6,2 ms, cloud_raster 0,7 → 1,9–2,2 ms.
- ★ Asıl CPU yükü ARALIKLI ve fırtınadan BAĞIMSIZ. Bir dönem sim 11–13 ms/tick ölçüldü. Kaynağı `sim.timeline`, 9,1 ms:
  - `sim.collider.surface_cache_rebuild`: 4,6 ms, tick başına 1,9 kez.
  - `sim.collider.obb_resolve`: 4,0 ms.
- Dakikalar sonra kendiliğinden kayboldu. Muhtemel neden: hareket eden bir çarpıştırıcı (NPC?) her tick yüzey önbelleğini yeniden kuruyor.
- Kullanıcının "fırtına kapanınca sim yarıya iniyor" gözlemi muhtemelen bu aralıklı yükle çakıştı.
- Sıradaki adım: hangi düğüm? Player'ı `RT_PERF_COLLIDER_NODE=<ad>` ile aç; ya da düğüm başına sayaç ekle.

---

## ★ "post" GPU aşaması üçe bölündü (2026-12-15, Claude — C++ DERLEME GEREKİR)

`RasterStage` enum'ına Taa ile Post arasına iki aşama eklendi. `viewport.frame_timings` artık bunları ayrı satır olarak veriyor:
- `aerial_froxel`: froxel inşası
- `cloud_scene`: bulut, yağmur perdesi ve kamera önü damlaların opak piksellere uygulanması
- `post`: yalnız HDR→LDR dönüşümü ve DoF

Dosyalar:
- `RasterGpuTimers.h`: enum
- `RasterStageTimings.h`: `kStageCount` 18→20
- `RasterGpuTimers.cpp`: aşama adları
- `RasterStageInstrumentation.cpp`: render pass dışı aşama listesi
- `VulkanViewportBackend.cpp`: iki yeni işaret

⚠ Başlık değişikliği: `RasterStageTimings.h` `IBackend.h` içinden dahil ediliyor; geniş bir yeniden derleme bekle. Eski .obj'lerle karışık link edilirse dizi boyutları uyuşmaz, bu yüzden temiz artımlı derleme gerekir.

**Canlı sonuç (derlendi, 2026-12-15):**

| durum | cloud_scene | post | aerial_froxel |
|---|---|---|---|
| hava kapalı | 0 | 0,09 | 0 |
| bulut 0,84 | 0,96 | 0,09 | 0 |
| yağmur 48,6 | **3,96** | 0,10 | 0 |
| yağmur, kamera önü damla kapalı | 3,54 | 0,09 | 0 |
| sahnenin tüm havası | 6,27 | 0,09 | 0 |

Sonuç: yağmur maliyetinin tamamı `cloud_scene`'de. Kamera önü damlalar ~0,4 ms, perde ~3 ms. Post ve froxel maliyetsiz.

**Kök sebep ve düzeltme (shader dağıtıldı, C++ gönderimi derleme bekliyor):**
- Eski düzende 8×8 grubun ilk 16 iş parçacığı çapaydı. Bu, uzun march'ı her 32'li warp'ın yarısına (64'lü wave'in tamamına) koyuyordu; diğer iş parçacıkları onu bekliyordu. Yeniden kullanım işi en fazla yarıya indirebiliyordu.
- Yeni düzende her iş parçacığı bir 2×2 bloğa sahip ve bloğun sol üst pikseli çapa. Bütün iş parçacıkları çapa, paylaşımlı bellek ve barrier yok.
- Gönderim: `VulkanDeviceClouds.cpp` artık `(w+15)/16` grup açıyor.
- Yeni shader eski exe ile de doğru çalışır (fazla gruplar hemen çıkar).
- ★ Tersi güvenli değil: yeni exe eski `cloud_scene.spv` ile ekranın yalnız ¼'ünü kaplar. Sol üst çeyrek dışında bulut ya da yağmur yoksa spv eski demektir.

**2×2 blok düzeni canlı (derlendi):**
- Görüntü tam ekran, blok ya da hale yok.
- Kamera bir önceki ölçümden farklı (main_pass 4,1 → 5,3 ms); oranlar yine de anlamlı.

| durum | cloud_scene önce | sonra |
|---|---|---|
| yalnız bulut | 0,96 | **0,45** |
| yağmur | 3,96 | 3,50 |
| yağmur, kamera önü damla kapalı | 3,54 | 2,67 |
| sahnenin tüm havası | 6,27 | 6,26 |

Sonuç:
- İş parçacığı doluluğu bulutta maliyeti yarıya indirdi, yağmurda indirmedi.
- Yağmurda kalan ~2,7 ms, çapa başına perde hesabının kendisi: en az 6 yoğunluk örneği, 1 güneş optik derinliği (4 adım) ve gök ambiyansı.
- Kamera önü damlalar ~0,8 ms ve her pikselde hesaplanıyor.
- Sonraki adayları ölçmeden sıralamıyorum. Seçenekler: perdeyi ¼ çözünürlüğe indirmek ya da zamansal biriktirme; perdede örnek sayısının alt sınırı (6); damlaların çapa ile paylaşılması.

**★★ ÖLÇÜM GEÇERSİZLİĞİ (2026-12-15, son):**

Bulutlar rüzgârla (8,8 m/s) sürükleniyor. Yağmur yalnız yoğun taban izinin altına düşüyor (`cloudPrecipSampleForm` footprint), bu yüzden kameranın üstündeki yağmur alanı dakikalar içinde değişiyor.

Kanıt: aynı "fırtına kapalı, yağmur" durumu bir Player açılışında 1,06 ms, sonrakinde 2,72 ms ölçüldü; ikinci karede yağmur görünür biçimde zayıftı.

Sonuç: Player YENİDEN AÇILIŞLARI arasındaki shader karşılaştırmaları güvenilir DEĞİL. Bu oturumdaki şu kazançlar bu yüzden kesinleşmedi:
- 2×2 düzeni (bulut 0,96→0,45; yağmur 3,96→3,50)
- kısa segment 6→2 örnek (3,50→3,12)

Aynı oturum içindeki A/B'ler (fırtına açık/kapalı/uzak) geçerli. Fırtına hücresi `cloud_scene`'de yerel, `cloud_raster`'da küresel maliyet.

Son deney (240 m altı 1 örnek + 2 adım gölge) ölçülebilir kazanç göstermedi ve görsel riski vardı: GERİ ALINDI.

Doğru yöntem iki seçenekten biri:
- Rüzgârı (`wind_mps 0`) ve saati dondurup aynı kareyi ölçmek,
- daha iyisi, Player'da shader'ı yeniden yükleyen bir IPC ile önce/sonrayı aynı oturumda ölçmek.

**Fırtına maliyetinin yeri (2026-12-15):**

Ölçüm (yağmur 48,6, sis yok, şimşek 0):

| durum | cloud_scene | cloud_raster |
|---|---|---|
| hücre kameranın üstünde | 3,19 | 1,71 |
| hücre 200 km uzakta | 1,07 | 1,75 |
| fırtına kapalı | 1,06 | 0,69 |

- `cloud_scene` maliyeti YEREL (+2,1 ms).
- `cloud_raster` maliyeti KÜRESEL (+1 ms, hücre nerede olursa olsun). Ayrı konu, incelenmedi.

Kod:
- `cloudPrecipSampleForm` her perde örneğinde `cloudLayerDensityResolved(0, ...)` çağırıyor (footprint).
- Hücre dışında potansiyel 0 olduğu için fonksiyon erken çıkıyor. Hücre içinde her örnek fırtına bölgesinin ağır yoğunluk yolunu çalıştırıyor.
- Çapa başına 2–4 perde örneği ve 4 adımlık güneş gölgesi, yani 6–8 fırtına yoğunluğu.

Değişiklik (yalnız `cloud_scene`, `CLOUD_PRECIP_SHORT_SEGMENT`; shader dağıtıldı):
- 240 m'den kısa segment 1 örnek.
- 600 m'den kısa segmentte güneş gölgesi 2 adım (eskiden 4).

Kontrol:
1. Fırtına içinde yağmurda `cloud_scene` 3,2 ms'den belirgin biçimde düşmeli.
2. ★ Sinsi durum: perdenin parlaklığı fırtına altında biraz değişebilir (gölge 2 adım). Düz bir ton farkı kimsenin hata diye raporlamayacağı türden; önce/sonra karesini aynı açıdan karşılaştır.

**★ ASIL KAYNAK: fırtına hücresi (kullanıcının sorusuyla bulundu, 2026-12-15):**

Sahnede `storm_enabled` açık: yarıçap 3,5 km, merkez 0,0, şiddet 0,59, dakikada 4 şimşek.

| durum | cloud_scene | cloud_raster | kare GPU |
|---|---|---|---|
| yağmur, fırtına açık | 3,46 | 2,10 | 16,0 |
| yağmur, fırtına kapalı | **1,23** | 0,84 | 12,6 |
| sis + yağmur, fırtına açık | 6,07 | 2,09 | 18,7 |
| sis + yağmur, fırtına kapalı | **2,20** | 0,77 | 13,5 |
| sis + yağmur, fırtına açık, şimşek 0/dk | 5,58 | 1,76 | 17,8 |
| aynısı, şiddet 0,2 | 4,99 | 1,77 | 17,1 |

- "Sis + yağmur toplamsal değil" bulgusu aslında fırtına hücresinin bedeliydi. Fırtına kapalıyken sis + yağmur, ikisinin toplamından AZ tutuyor (1,51 + 1,23 > 2,20).
- Şimşek ~0,5 ms. Hücrenin kendisi `cloud_scene`'de ~3,4 ms, `cloud_raster`'da ~1,3 ms.
- Önceki iki deney (opak sis kısayolu, sis ışığında yağmur önbelleği) yanlış yeri hedefliyordu. Önbellek geri alındı, opak sis kısayolu kaldı.
- Sıradaki adım: fırtına hücresinin `cloud_scene`'de piksel başına ne eklediğini bulmak (aralıklar? perde yoğunluğu? hücre sütunu?).

**Sis+yağmur deneyi + 2×2 düzeltmesi (yalnız shader: `cloud_scene.spv`, `cloud_raster.spv`, vk1.2 + vk11 dağıtıldı):**
- ★ HATA DÜZELTMESİ: global `frontFog`, march başında sıfırlanmıyordu.
  - 2×2 blok düzeninde bir iş parçacığı dört piksel march edebiliyor. Kenardaki ikinci piksel, sis aralığı yakın menzilde başlamıyorsa, yağmuru önceki pikselin sisinin arkasına yerleştiriyordu.
  - Belirti yalnız nesne kenarlarında ve sis + yağmur birlikteyken görülür. Sessiz bir hata: "kenarda hafif ton farkı".
  - Artık `cloudMarchLimited` başında sıfırlanıyor (`CLOUD_FOG_TERRAIN`).
- Deney: önündeki sis %99'dan fazla opaksa (`frontFog.a < 0.01`) perde march'ı atlanıyor. Katkısı %1'in altında olduğu için görsel değişiklik beklenmiyor.

**Canlı sonuç:**

| durum | cloud_scene |
|---|---|
| sis | 1,50 ms |
| yağmur | 3,06 ms |
| sis + yağmur | **6,18 ms** (değişmedi) |

- Opak sis kısayolu etkisiz: vadi sisi bu sahnede opak değil. Kod doğru olduğu ve zararı olmadığı için yerinde kaldı.
- Sisli yağmurda görüntü temiz: kenarda ton farkı ya da hale yok.
- Toplamsal olmayan pay şimdi ~1,6 ms. Sebebi DOĞRULANMADI.
- Sıradaki aday: sis örneklerinin güneş ışığı. Yağmur varken her yenilemede yağmur yoğunluğu ve `fogTerrainSun` hesaplanıyor; yenileme aralığı `max(150, 0,05·t)`.

Kontrol (Player yeniden açıldıktan sonra, aynı kamera):
1. Sis + yağmur durumunda `cloud_scene` 6,13 ms'den düşmeli.
   - Düşmezse: ek pay perdede değil, sis ışığının yağmur örneğinde ya da başka bir yerde.
2. Görsel: sisli yağmurda nesne kenarlarında ton farkı ya da hale olmamalı. Gökyüzü bulutu eskisi gibi görünmeli (cloud_raster de yeniden derlendi).

**Tüm havanın ayrımı (`cloud_scene`, ms; aynı kamera, her durum hava kapalıdan kuruldu):**

| durum | cloud_scene | cloud_raster | kare GPU |
|---|---|---|---|
| vadi sisi 0,68 | 1,56 | 0,11 | 11,4 |
| bulut 0,84 | 0,19 | 1,59 | 11,7 |
| yağmur 48,6 (+bulut 0,84) | 3,44 | 1,95 | 15,9 |
| sis + bulut | 1,93 | 1,69 | 13,6 |
| sis + yağmur (+bulut 0,84) | **6,13** | 2,01 | 18,6 |
| sis + yağmur, bulut 0,45 | 5,60 | 1,35 | 17,1 |

Sonuçlar:
- Sis ve yağmur birlikteyken, tek tek toplamlarından (5,0 ms) ~1,1 ms FAZLA tutuyor.
- Sis + bulut neredeyse toplamsal (+0,2 ms).
- Koddaki iki ortak yol bunu açıklamaya yetmiyor gibi görünüyor:
  - sis güneş ışığı yenilemesinde bir perde yoğunluğu örneği (`cloud_rt.glsl` ~906);
  - perdenin, önündeki opak sise rağmen hesaplanması (`cloudPrecipMarch` yalnız `fromAbove && T<0.01` iken çıkıyor).
- Sebep doğrulanmadı. Player'da shader yeniden yükleme yolu yok, her deney bir yeniden açılış gerektiriyor.

**Kısa segment örnek tabanı (yalnız raster `cloud_scene`, `#define CLOUD_PRECIP_SHORT_SEGMENT`, canlı):**
- 600 m'den kısa perde segmentlerinde en az 6 yerine en az 2 örnek. RT shader'ları değişmedi.
- Yağmurda `cloud_scene` 3,50 → **3,12 ms**. Toplam yağmur kazancı 3,96 → 3,12 ms (−%21); bulutta 0,96 → 0,45 ms.
- Görüntüde fark yok; kullanıcı da görmedi.
- Sahnenin tüm havası (bulut 0,84 + yağmur + vadi sisi) hâlâ ~6,3 ms. Kalan pay sisle yağmurun birlikte march'ında; ayrı ölçülmedi.

Kontrol (Player yeniden açıldıktan sonra):
1. Yağmurda `cloud_scene` 3,96 ms'den belirgin biçimde, ~1,5–2 ms'ye inmeli.
2. Görsel: ekranın tamamında yağmur perdesi ve bulut. 2×2 blok ya da kenar halesi olmamalı.
3. Şimşek anında her piksel kendi march'ını yapar (eskisi gibi).

Sıra:
1. **`frame_timings` aşama listesi:** `aerial_froxel` ve `cloud_scene` görünmeli; toplam kare süresi önceki derlemeyle aynı kalmalı.
   - Bozuksa: liste boş ya da tüm aşamalar 0 ise işaret sırası enum'la çelişiyor demektir (`mark` geriye gidince o karenin ölçümünü düşürür).
2. **Hava kapalı:** `cloud_scene` ≈0 ve ran=false olmalı. `aerial_froxel` küçük ama sıfırdan büyük olmalı (Nishita).
3. **Yağmur 48,6 mm/sa:** üçünün toplamı ~3,45 ms olmalı (eski post değeri). Asıl soru, bunun hangisinde olduğu.
   - Beklenen: büyük kısmı `cloud_scene`'de. `post`'ta kalıyorsa yavaş post hattı (aerial açıkken fast-frag kapanıyor) sorumludur.
   - ★ Sinsi durum: `cloud_scene` 0 ama `post` hâlâ ~3,4 ms ise işaret yanlış yerde, bir koşullu yolda atlanıyor demektir. Bunu bulgu sanma.

---

## ★ 2B gök bulutu yedeği SÖKÜLDÜ + hava maliyeti ölçümü (2026-12-15, Claude)

Kullanıcı: "bulutu sıfırlayınca 2D basit bulut devreye giriyor, olmamalı".
Kök sebep: `CloudState::raster_dome_enabled` varsayılanı `true` idi (2026-12-09'da eklenmişti). Hiçbir hacimsel katman çizilmeyince
`material_preview_sky.frag` stilize 2B kubbe bulutu çiziyordu. Sıfırlama varsayılana döndüğü için bulut "sızıyordu".

Sökülenler:
- shader: `compositeStylizedDomeClouds` ve gürültü yardımcıları
- `SceneGlobals` bayrağı 256 (artık boş)
- gökyüzü saatinin `lightDir1.x` push değeri
- `CloudState::raster_dome_enabled`: JSON, lerp, `applyCloudPreset`, panel

Ek temizlik:
- Eski RTP'deki `raster_dome_enabled` anahtarı yok sayılır, çünkü `cloudsFromJson` bilinmeyen anahtarı reddetmez.
- `scripts/son_sinyal/exterior_weather.py` (iki kopya) ve `BALLOON_CLOUDS.md` güncellendi.

Shader `material_preview_sky.spv` (vk1.2 + vk11) dağıtıldı. Shader tek başına yeterli: Player/Studio yeniden açılınca 2B bulut gider,
C++ derlemesi yalnız alanı söker. `AtmosphereClouds.h` struct'ı değişti, içeren ~11 dosya yeniden derlenir.

Sıra:
1. **Görsel:** Bulut katmanlarını kapat ya da sıfırla. Gökyüzü düz, bulutsuz kalmalı.
   - Bozuksa: hâlâ 2B bulut varsa eski `material_preview_sky.spv` yükleniyor (exe yeniden başlatılmadı).
2. **Hacimsel bulut:** Bir bulut ön ayarı uygula. Hacimsel katman eskisi gibi çizilmeli.
   - Bozuksa: `pc.materialMeta.x` dalı etkilenmiş demektir.
3. **IPC:** `world.get_clouds` çıktısında `raster_dome_enabled` artık yok. `world.set_clouds raster_dome_enabled=true` hata vermemeli (yok sayılır).

**Yağmur post maliyeti (yalnız shader, `cloud_scene.spv` vk1.2 + vk11 dağıtıldı, ölçüm bekliyor):**

- "post" ölçüm bölümü froxel (ucuz, 32×32), `cloud_scene.comp` ve post geçişini birlikte sayıyor.
- `cloud_scene.comp` normalde her 8×8 grupta 16 yarı çözünürlüklü çapa pikseli ray-march ediyor; diğer pikseller çapanın sonucunu derinliğe göre ölçekliyor.
- Bu yeniden kullanım yalnız `cloudFogActive()` iken açıktı, `precip.x > 0` ya da kamera önü yağmur açıkken açıkça kapatılıyordu. Yağmurda her piksel perdeyi tam march ediyordu.
- Düzeltme: sis VEYA yağış varken yeniden kullanım açık. Şimşek ve derinlik süreksizliği istisnası kaldı.
- Kamera önü damlalar her piksel için ayrıca hesaplanmaya devam ediyor.

**Canlı ölçüm (2026-12-15, Player 10:02'de yeni spv ile açıldı, aynı kamera):**

| durum | post | kare GPU |
|---|---|---|
| hava kapalı | 0,11 ms | 8,4 ms |
| bulut 0,84 | 0,28 ms | 10,1 ms |
| yağmur 48,6 mm/sa (önce 4,15) | **3,45–3,51 ms** | 11,4–11,6 ms |
| sahnenin tüm havası (önce 6,54) | 5,81 ms | 16,0 ms |

Sonuç: yeniden kullanım yalnız ~0,7 ms kazandırdı. Görüntüde blok ya da hale yok, saklanabilir.

Kalan ~3,2 ms yağmura özgü. Elenenler:
- Bulut tek başına post'a yalnız 0,17 ms ekliyor.
- Lens hava efekti zaten kapalı.
- `steps` 32→16 etkisiz, çünkü perde örnek sayısı 16'da sabitleniyor.
- `near_rain false` etkisiz.

Sıradaki adım: "post" bölümünü üçe bölen GPU zaman damgaları (froxel / cloud_scene / post), sonra çapa march'ının iç maliyeti.
Dikkat: yağmur uygulanınca örtü kendiliğinden 0,45'e çıkıyor. Ayrıca `atmosphere.undo` tek adımlık; iç içe apply'ı geri alamaz.

Kontrol (Player'ı yeniden aç, pencere önde, kamera sabit):
1. Yağmur 48,6 mm/sa açıkken `post` önceden 4,15 ms. ~1–1,5 ms'ye inmeli.
   - Bozuksa: hâlâ ~4 ms ise eski spv yükleniyor ya da maliyet kamera önü damlalarında (`near_rain false` ile ayır).
2. Görsel: zeminde/dağda yağmur perdesi blok blok (2×2) görünmemeli. Nesne kenarlarında hale olmamalı (derinlik eşiği %2,5).
   - Bozuksa: kenarda hale varsa eşik gevşek demektir.

**Hava maliyeti (Player, RoadValley, 720p).** Kullanıcının ayarı tek tek açılıp geri alınarak ölçüldü; `atmosphere.apply` ve `atmosphere.undo`, durum geri yüklendi.

| durum | FPS | kare GPU | belirgin geçiş |
|---|---|---|---|
| şu an (bulut/sis/yağmur kapalı) | 71 | 7,2 ms | main 4,5 · prepass 1,3 · shadow 0,8 |
| + bulut örtüsü 0,84 | 66 | 9,5 ms | cloud_raster 1,4 · shadow +0,4 |
| + yağmur 48,6 mm/sa | 57 | 12,7 ms | **post 4,15** · cloud_raster 1,2 |
| + ıslak zemin | 71 | 7,1 ms | **maliyetsiz** |
| + vadi sisi 0,68 | 75 | 9,1 ms | post 1,7 |
| sahnenin tüm havası | 48 | 16,9 ms | post 6,5 · main 5,3 · cloud 2,0 |

Sonuçlar:
- Zemin kuruması FPS'i etkilemiyor.
- Sıçramanın kaynağı GPU'daki hava geçişleri, en büyüğü yağmurun post'taki 4,15 ms'si.
- Hava kapalıyken kare CPU'ya bağlı: `simulation_tick` 7,4 ms, bunun içinde `game_tick` 5,7 ms ve ~4 ms'si adlandırılmamış. 70 FPS tavanı bu.

---

## ★★ YENİ C++ (derleme bekliyor): güneş gölgesi menzili — `sun_shadow_distance_m` (2026-12-15, Claude)

✔ **DERLENDİ + CANLI (Player 02:31, RoadValley):**
- Kullanıcı: gölge sınırı artık görünmüyor.
- IPC çalışıyor: `distance_m 80`; 1000 istenince 500'e kırpılıyor.
- Maliyet, serpiştirilmiş A/B (4 tur, sıra her turda ters, sabit kamera; atmosfer kayması dağılıyor):

| distance_m | shadow_atlas | kare GPU |
|---|---|---|
| 30 | 0,81 ms | 9,80 ms |
| 40 | 0,81 ms | 9,81 ms |
| 80 (varsayılan) | 0,99 ms | 9,98 ms |
| 150 | 1,31 ms | 10,31 ms |

- Tur içi yayılma ≤0,02 ms.
- 30 ile 40 m aynı, çünkü uzak kademenin 30 m'lik taban yarıçapı baskın.
- main_pass ve prepass mesafeden etkilenmiyor (6,26 / 2,00 ms).
- 80 m'nin bedeli **+0,18 ms**.

Kullanıcı: "30–40 m ilerideki ağaçlara gölge düşmüyor, yaklaşınca belirgin gölge oluşuyor."
Ölçüm: FPS kamerada kameradan bakış noktasına uzaklık 1,0 m. Kademeler bu orbit uzaklığından boyutlanıyordu: yarıçaplar 5 / 12 / 30 m,
uzak kademenin merkezi yalnız 1,5 m ileride. Gölge kameranın ~31 m önünde bitiyordu ve kapsamın yarısı oyuncunun arkasındaydı.

Değişiklik:
- `ShadowCascadeTuning::sun_shadow_distance_m`, varsayılan 80 m (20..500).
- Perspektif kamerada orta kademe yarıçapı ≥ 0,2·D ve merkezi yarıçap/2 ileride.
- Uzak kademe yarıçapı ≥ 0,6·D ve ön kenarı D'de (D=80: orta 16 m → 24 m'ye kadar, uzak 48 m → 80 m'ye kadar).
- Yakın kademe değişmedi (merkezi 2,5 m ileride).
- Ortografik kamera ve editör orbit davranışı aynı kaldı: büyük orbit uzaklığında eski formül baskın.
- ★ `shadowCascadeTuning()` / `setShadowCascadeTuning()` başlıkta bildirilmiş ama hiç TANIMLANMAMIŞTI. Yorum IPC/panel/RTP diyordu, yoktu. Şimdi tanımlı ve dört katmana açık:
  - `viewport.shadow_cascades` / `viewport.set_shadow_cascades` (Studio + Player)
  - Python `rt.viewport.shadow_cascades` / `set_shadow_cascades`
  - Viewport > Quality'de "Sun shadow distance" kaydırıcısı
  - RTP anahtarları `shadow_cascade_*`

Değişen dosyalar:
- `ShadowDirtyReasons.h` (struct'a alan eklendi; içeren dosyalar yeniden derlenir)
- `MaterialPreviewShadow.cpp`, `RtApiViewport.h/.cpp`, `RtIpc.cpp`, `RtPython.cpp`, `RtPlayerIpcPolicy.h`
- `viewport_realtime_quality_panel.hpp`, `ProjectManager.cpp`
- overlay ve üretilmiş descriptor tablosu

Sıra:
1. **IPC:** Player'da `viewport.shadow_cascades` → `distance_m 80`. `set_shadow_cascades distance_m=1000` → `500` dönmeli (kırpma).
   - Bozuksa: `unsupported_in_player` dönüyorsa Player politikası eski exe'de.
2. **Görsel (asıl kontrol):** RoadValley'de 30–60 m ilerideki ağaçlar gölgeli olmalı. Yaklaşınca gölge "belirmemeli", yalnız keskinleşmeli.
   - Bozuksa: 30 m'de hâlâ kesiliyorsa kamera ortografik ya da exe eski.
3. **Maliyet (kullanıcının önceliği):** `viewport.frame_timings` içinde `shadow_atlas` değerini `distance_m` 40 / 80 / 150 için ölç. Önceki değer ~1,7–1,9 ms.
   - Bozuksa: 80 m'de belirgin artış varsa (>1 ms), 50–60 m dene. Ayar projeye kaydolur.
4. **Yakın gölge keskinliği:** yakın kademe değişmediği için oyuncunun hemen önündeki gölgeler aynı netlikte olmalı.
   - Bozuksa: 10–25 m'de gölge yumuşadıysa, orta kademe texel'i büyüdü demektir (D=80'de 3,1 cm, önceden 2,3 cm).
5. **Kayıt:** ayarı değiştir, projeyi kaydet, yeniden aç → aynı değer.
   - Bozuksa: başka bir projeyi açmak değeri taşıyorsa, yükleme varsayılana dönmüyor demektir.

★ Sinsi başarısızlık: uzak kademe büyüdüğü için 40–80 m'deki gölgeler biraz bulanık. Bu hata değil, 9 cm texel'in sonucu.
Sertleştirmek için `distance_m`'yi düşür; kademe sayısı sabit (3).

---

## ★★ YENİ C++ (derleme bekliyor): yaklaşınca yamaç güneşleniyor + ağaç gölgesi LOD (2026-12-15, Claude)

Değişen C++: `MaterialPreviewShadow.cpp` (tek satır menzil), `SunCasterRange.h` (parametre adı), `ScatterShadowPolicy.h` (inline).
Shader: `material_preview_shadow_data.glsl`. Beş varyant (`material_preview_frag`, `_sphere_frag`, `_covered`, `_sdf_surface`, `_volume`)
vk1.2 + vk11 derlenip dağıtıldı. Shader eski exe ile önceki davranışı korur; düzeltme exe ile birlikte devreye girer.

**A. Arazi gölgesi (kullanıcının asıl gördüğü):** yakın kademe (~5 m yarıçap) ve orta kademe güneşe doğru yalnız 2 × yarıçap uzanıyordu,
derinlik kenetleme (depth clamp) de yok. Güneş alçakken daha uzaktaki sırt ön düzlemde kırpılıyordu: yaklaşınca gölgeli yamaç
güneşleniyor, geri çekilince yine gölgeleniyordu. Artık bütün kademeler sahne sınırına uzanıyor (önceden yalnız uzak kademe);
sapma her kademede `sunDepthScale` ile dünya biriminde sabit.

**B. Ağaç gölgesi LOD'u:** kademe başına LOD adımı söküldü (yakın LOD1, ötesi LOD2 → her yerde `lod_bias`).

Sıra:
1. **Görsel (asıl kontrol):** RoadValley'de alçak güneşte gölgeli bir yamaca yürü ve geri çekil.
   - Gereken: gölge yaklaşınca da yerinde kalmalı.
   - Bozuksa: hâlâ güneşleniyorsa eski exe çalışıyordur, ya da verici sahne sınırı dışındadır (`m_rasterSceneBoundsValid`).
2. **Acne / peter-panning:** yakın zeminde benekli öz-gölge (acne) ya da gövde dibinden kopuk gölge olmamalı.
   - Bozuksa: sapma ölçeği kademe başına uygulanmamış demektir (shader eski).
3. **Ağaçlar:** ladinlerin arasında güneş lekeleri yaklaşınca kapanmamalı. `scatter.get_shadow group=ss_hl_fir` → `effective_lod_bias 1`.
4. **Maliyet:** `shadow_atlas` önce ~1,7 ms. Yakın kademeler artık güneş yönündeki bir şeridi de çiziyor, ağaç LOD1 her yerde: birkaç 0,1 ms artış beklenir.
   - Bozuksa: ms'lerce artış varsa, menzil kovası (2'nin kuvveti, ≤1024 m) çok fazla verici çekiyordur.

★ Sinsi başarısızlık: gölge kaybolmaz ama **kayar**. Sapma yanlış ölçeklenirse gölgeler birkaç cm–dm vericisinden ayrılır;
uzaktan doğru görünür, ağaç dibinde ve duvar köşesinde görülür.

---

## ★★ Hiyerarşik çalı/ağaç rüzgârı (2026-12-15, Claude) — Studio + Player derleme

Not: [FOLIAGE_HIERARCHICAL_WIND.md](FOLIAGE_HIERARCHICAL_WIND.md). Shader'lar derlendi ve dağıtıldı
(`raster_cull`, `material_preview`, `_shadow`, `_depth_prepass`, `_skinned_motion`; vk1.2 + `shaders_vk11`).
Studio derlemesi ajan tarafında **0 hata** geçti, ama exe proje klasörüne düştü (`RayTrophiStudio/x64/Release`)
ve köke kopyalandı. **Player derlenmedi.** `IBackend.h`, `VulkanBackend.h` ve `InstanceGroup.h` değişti, bu yüzden
derleme geniş. Yeni `.cpp`: `Backend/VulkanBackend_FoliageWind.cpp`, `Viewport/FoliageWindBake.cpp` (Player vcxproj
yeniden üretildi, Android cmake'e eklendi).

✔ **STUDIO CANLI PASS (01:4x, ajan, RoadValley):** `rt_foliage_hier_wind_live.py` 11/11.
- 637 hiyerarşik bitki, 29.674 çim instance'ı, 15 grup, 140 kayıt (35'i yalnız başlık), statik tablo 1,5 MB.
- Ladin (H 29,7 m): `synthetic` modda, 24 sentetik dal (dal yaprak kartlarının içinde). Şimşir, gelincik, buğday: `topology`.
- Gövde eğikliği, güç 5° → 25° ile ortalama 2,02° → 10,19° (beklenen 2,07° / 10,6°), en çok 15,2°. `trunk_bend 0` ile 0,01°.
- Rüzgâr düzenlemelerinde yaylar hiç sıfırlanmadı.
- `gpu_cull`: GPU rüzgârı açık ya da kapalı aynı (~1,07 ms, Studio tabanı). Maliyet Player'da ölçülecek.

✔ **PLAYER KABUL PASS (kullanıcı derlemesi 01:40, RoadValley 720p):** pasif mod (Player'da `scatter.get/set_wind` politika dışı).
- Sahne rüzgârında yük 0,72–0,82, yay saati ilerliyor, eğiklik zamanla değişiyor.
- Maliyet (rüzgâr açık − kapalı): `gpu_cull` +0,013 ms, `depth_prepass` +0,15 ms, `main_pass` +1,2 ms.
  `shadow_atlas` A/B'de gürültülü, çünkü geçiş gölge önbelleğini bozuyor.
★ **Kullanıcı gözlemi → kalibrasyon (yalnız shader, dağıtıldı):** ağaçlar çimden çok etkileniyor, dallar çok hızlı titriyordu.
- Ölçüm: 30 m ladin 8–12° eğiliyordu.
- Faz hızı rüzgâr hızından geliyordu (~1,5 Hz); dal ×2 ve yaprak ×7 çarpanıyla 3–12 Hz'e çıkıyordu.
- Düzeltme:
  - gövde uyumu ×0,4: ladin artık ortalama 3–3,5°, en çok 5°
  - ritim 0,35–0,9 Hz
  - küçük dal ×1,45 (oktav değil)
  - yaprak 2,5–4,1× ve genlik 0,4–4 cm
  - dal açısı ≤ 0,30 rad, genlik 0,30 → 0,10
  - atalet terimi 0,20 → 0,06 ve kırpılmış
- **Görsel ritim onayı kullanıcıda.** Hâlâ hızlıysa: `sway_frequency`; hâlâ çoksa: `trunk_bend` / `branch_bend`.
  (Player'da şu an yalnız RTP/panelden ayarlanıyor, IPC politikası kapalı.)

★ **Kullanıcı gözlemi 2 → eşzamanlı "dönüş" (yalnız shader, dağıtıldı):** bazı ağaçlarda dallar aynı anda ani bir pozisyona sıçrayıp sonra normal salınıma dönüyordu.
- Kök sebep: faz 2π'de sarıyordu, ama tepe şader'ı fazı tam sayı olmayan çarpanlarla (1,45 / 2,5 / 4,1) kullanıyor. `sin(faz·1,45)` her turda süreksiz sıçrar. Aynı rüzgâr hızındaki bütün ağaçlar aynı fazda olduğu için hepsi birlikte sıçrıyor.
- Düzeltme: faz 20·2π'de sarıyor (`RT_HWIND_PHASE_PERIOD`). Bütün çarpanlar 0,05'in katı (kural shader'da yorum olarak duruyor). Probe ile ölçüldü: faz 125,35'e çıkıp sarıyor.
- Aynı turda iki ek kapanış:
  - 0,25 s'yi aşan takılma artık yayları sıfırlamıyor; adım kırpılıyor. Eskiden bütün bitkiler aynı karede dengeye ve başlangıç fazına atlıyordu.
  - Yük tavanı `min(..,2)` yerine `2·tanh(güç/50·u²)`. Fırtınada bütün ağaçlar sabit eğiklikte kilitleniyordu (ölçüm: 3 s boyunca 8,47–8,50°).
- Doğrulama: Player kabul PASS. Sahne rüzgârında ladin ortalama 3,0°, en çok 4,7°. Görsel onay kullanıcıda.

★ **Testte bulunup düzeltilen birim hatası (yalnız shader):** `strength` bir **derece** açısı (CPU yolu onu
rotasyona ekliyor, CUDA yolu 25'e bölüyor). Yay onu boyutsuz yük sanıyordu, bu yüzden yük hep 2 tavanında
kalıyordu. Artık yük = strength/25. Yeni `raster_cull.spv` vk1.2 ve vk11 olarak dağıtıldı. C++ değişmedi.

Not: Studio'da rüzgâr yalnız zaman çizelgesi oynarken ilerler. Test bunu kendisi oynatır ve aralığı geçici olarak uzatıp geri yükler.

Sıra:
1. **Açılış, çökme yok:** RoadValley (Player `--project ... --width 1280 --height 720 --continuous`).
   Bozuksa: material preview set'i 32 binding'e çıktı. Bir yerde set 30/31 yazılmadan çiziliyorsa
   validasyon hatası ya da device lost görülür. Önce `[FoliageWind]` ve `[RasterCull]` log satırlarına bak.
2. **Bake raporu:** `scatter.wind_hierarchy`. `plants > 0`, `active=true` olmalı, ağaç kaynakları `topology` ya da
   `mixed` modda, `branches > 0`. Bütün kaynaklar `synthetic` ise dal ayrımı tutmadı (odun adası eşiği). Bütün
   kaynaklar `trunk_only` ise yaprak bulunamadı. Bu durumda yalnız gövde sallanır.
3. **Tek komut test:** `python -B scripts/test/rt_foliage_hier_wind_live.py --player`. Beklenen:
   - güç 0,2 → 1,0 ile `theta_deg` en az 2,5 kat artar
   - `trunk_bend 0` ile eğiklik ~0 olur
   - `all_initialized` hep true kalır (rüzgâr düzenlemesi bağlamayı yeniden kurmaz)
4. **Görsel:** güçlü rüzgârda (strength ~1) gövde taçla birlikte eğilmeli, dallar ayrı salınmalı, yapraklar çırpınmalı.
   Çim eskisi gibi olmalı ama artık grubun yönüne uymalı.
5. **Maliyet:** `viewport.frame_timings` → `gpu_cull`'a bitki başına pass 2 eklendi (~17k bitki, birkaç
   on µs beklenir). `depth_prepass` ve `main_pass`, vertex başına bir tablo okuması kadar artar.
   **Ani sıçrama** görürsen: shader vertex yolu her vertex için çalışıyor, bu da `vcount` kontrolünün tutmadığı
   anlamına gelir.
6. **Gölge/ön geçiş eşleşmesi:** ağaç kenarında titreşen z-fighting ya da "delik" görürsen ana geçişle ön geçiş
   konumları ayrışmış demektir. `invariant` yol ve iki vertex shader aynı çağrıyı yapıyor olmalı.

★ **Sinsi başarısızlık:** her şey çalışıyor görünür ama ağaçlar **eskisi gibi** tek parça kayar. Bu,
`wind_hierarchy` boş ya da `active=false` demektir: tablo yüklenmedi ve shader sessizce çim/sıfır yoluna düştü.
Görsel olarak "biraz sallanıyor" diye kabul edilir. Madde 2'yi atlama.


**14 Aralık · Gölge ve scatter ölçümleri için** [RoadValley gece sonuçları](SON_SINYAL_ROADMAP.md#roadvalley-perf-1214).
Yakın kar denemesinde ana çizim ve derinlik sabit kalırken post süresi değişti.
İlk obje karı aç/kapat farkı yaklaşık +0,19 ms GPU. Yeni kontur ve rüzgâr
sürümü henüz ölçülmedi. Karşılaştırmalarda hava, rüzgâr ve shader sürümünü sabitleyin.

## ★ Spot gölgesi: değişmemiş bitki kümesi statik önbelleğe (2026-12-14, Claude) — artımlı derleme (tek .cpp)

Değişen yalnız `src/Viewport/MaterialPreviewShadow.cpp`: `dynamicIn(caster, view)` — yerel (spot/nokta) yüzde
iskeletsiz scatter alt kümesi artık statik derinlik tarafında (anahtarı `subset->hash`); iskeletli karakter
üstüne çizilir. Güneş kaskadları DEĞİŞMEDİ. Ölçüm sahnesi: RoadValley Player 720p, hava `atmosphere.apply`
{temperature_c −26.4, surface snow, rain_mm_h 48.6, coverage 0.84}, kurallar yüklü (NPC'ler yürüyor).

★ **İLK ÖLÇÜM (21:00 exe, Claude):** atlas GPU 4,56 → **1,59 ms**, kare GPU 24,0 → 20,4 ms, CPU kaydı 3,1 → 2,85 ms;
spot 6/7/8/11 üçgeni 13–22 bin. Spot 13 hâlâ 1,92 M: statik tampon sabit 32 MiB = 1024² karodan yalnız 8 slot,
spot 13 karo 9'da → bölme yok. **İkinci düzeltme:** `RasterShadowDepthCache::create(..., atlasSide)` tamponu
atlasın tamamı kadar (4096² → 64 MiB VRAM, +32 MiB), her karo slotlu. Yeniden derle (tek .cpp) ve tekrar ölç:
spot 13 de on binlere inmeli, atlas ~1,59 ms'nin altına.
✔ **İKİNCİ ÖLÇÜM (21:06 exe):** spot 13 1,92 M → 22 bin; atlas GPU **1,22 ms** (ilk 4,56), kare GPU 20,3 ms,
advance 20,2 ms. Sayı tarafı (madde 1) GEÇTİ. Kalan: madde 2–4 GÖRSEL (NPC'nin spot altında iz bırakmaması) —
kullanıcı gözü. Atlasın CPU kaydı hâlâ 2,1 ms (imza/hash işi, çizim değil) → sonraki kaldıraç, kaskad tarafıyla birlikte.

1. **Sayılar (hızlı, bağımsız):** `viewport.frame_timings.shadow_lights` — 6,7,8,11,13 numaralı spotlarda
   `triangles` öncesi 1,2–3,8 M → sonrası yalnız karakter üçgeni (on binler). `shadow_atlas` GPU 4,56 ms →
   ~1–1,5 ms, CPU 2,38 ms düşmeli. Düşmediyse: `split` kurulmuyor (atlas <4096 ya da `RT_SHADOW_STATIC_DEPTH=0`)
   veya alt küme hash'i her kare değişiyor (rüzgâr politikası Rigid değil → `scatter.get_wind`
   `local_shadow_invalidation`).
2. **Görsel (asıl risk):** NPC spot ışığının altında yürürken eski karakter silueti KALMAMALI (geri yükleme
   eskiyi siler); bitki gölgeleri yerinde. Yanlışsa: statik geçişte karakter çiziliyor demek.
3. **★ Sinsi olan:** rüzgârlı bitkinin spot gölgesi zaten donuktu; şimdi de donuk olmalı, ama NPC geçerken bir kare
   "zıplayıp" donmamalı. Rüzgâr salınımlı gölge ile donuk gölge arasında NPC'ye bağlı titreme görürsen alt küme
   hash'i ile çizilen alt küme ayrışıyor demektir — kimse bunu bug diye raporlamaz, rüzgârsız sanılır.
4. **Gerileme:** güneş kaskadı sayaçları (`shadow_dirty_reasons.cascades`) eskisiyle aynı dağılımda.

## ★ RtApi bölme (A0+A1+A2) + STL PCH + LTCG kapatma (2026-12-14, Claude) — TEK TAM DERLEME (Studio + Player)

> `Api/RtApi.h` SİLİNDİ → 19 dilim `Api/RtApi<Alan>.h` + `Api/RtApiResult.h`. ~300 dosyada yalnız `#include`
> satırları değişti; imza, struct düzeni, davranış DEĞİŞMEDİ (tek istisna: `rtapi::renderJobActive()` satır içi
> değil, `RtApi.cpp`'de). Proje: x64'te `RtPch.h` PCH (STL), Release|x64'te `/GL`+`/LTCG` kapalı.
> Player `.vcxproj` + Android cmake üreticiden yenilendi (`--check` PASS). Plan: `docs/dev/RTAPI_HEADER_SPLIT.md`.
> Bir dilim düzenlemesinde yeniden derlenen .cpp: ortalama ~23 (eskiden her RtApi değişikliğinde 331).
> ⚠ Derlemeye başlamadan **Build → Clean** (ya da `x64/Release` .obj/.pch silinsin): /GL ile üretilmiş eski
> .obj'ler LTCG'siz bağlamada karışırsa "C1047/LNK1257 farklı derleyici seçenekleri" hatası çıkar.

0. **Bellek (ilk derlemede yaşandı, 2026-12-14):** 323× `C3859 PCH için sanal bellek oluşturulamadı` +
   `C1076/C1060`, sistem kodu **1455 "disk belleği dosyası çok küçük"**. Kod hatası DEĞİL: sayfa dosyası 3 GB,
   Studio + Player aynı anda ~2×16 `cl.exe`, her biri 133 MB PCH eşliyor → commit sınırı aşılıyor. Çözüm:
   sayfa dosyası "sistem tarafından yönetilen" (ya da ≥16 GB) **veya** iki projeyi sırayla derle
   (VS → Araçlar → Seçenekler → Projeler ve Çözümler → Derleme ve Çalıştırma → paralel proje derlemesi = 1).
   Bu hatalar görünürken altındaki gerçek C2065/C2027 hataları da karışır; önce belleği çöz.
1. ✔ (2026-12-14, sayfa dosyası düzeltildikten sonra) **Studio TAM derlemesi 0 hata.** Bozuksa iki tür beklenir:
   - `C2065/C2039/C3083 undeclared / not a member` (genelde `rtapi::...`): bir dosya eskiden RtApi.h'den aldığı
     bir şeyi kaybetti. Çözüm o dosyaya doğru dilimin `#include "Api/RtApi<Alan>.h"`'si. Hata listesini ajana ver.
   - `C2855/C2859/C1853` PCH tutarsızlığı: dosya bazlı derleyici seçeneği farklı bir dosya PCH kullanıyor.
     Çözüm o dosyaya `PrecompiledHeader=NotUsing` + `RT_PCH_SKIP`. Listeyi ajana ver.
2. ✔ **Player TAM derlemesi 0 hata** (aynı anlam; Player'a özgü dosyalar).
3. ✔ (kullanıcı: "kod üretme/linkleme çok hızlı") **Bağlama süresi:** Release bağlaması eskisinden belirgin kısa olmalı ("Generating code" aşaması YOK).
   Bozuksa (hâlâ uzun ve "Generating code" yazıyorsa): bir .lib `/GL` ile derlenmiş ya da Clean yapılmadı.
4. **Artımlı ölçüm:** `include/Api/RtApiTerrain.h`'ye boş satır → 2–3 .cpp derlenmeli. `include/Api/RtApiRender.h`
   → ~50. `include/Api/RtApiResult.h` → ~310 (beklenen; Result değişmez). Bozuksa (Terrain yüzlerce derletiyorsa):
   `python scripts/rtapi_include_map.py RayTrophiStudio/source` çıktısını ajana ver.
5. ◐ (2026-12-14 21:xx, Claude) **KARARSIZ ama pratikte önemsiz.** RoadValley Player 720p, sabahki (11:23, LTCG açık)
   ölçümle aynı hava (kar, −26,4 °C, 48,6 mm/h) ve kamera, `rt_player_foliage_shadow_ab.py --live`:
   CPU kayıt 2,2/2,9 → 3,0/3,6 ms; ama arada kod da değişti (görünür üçgen 13,7 M → 6,2 M scatter LOD;
   oyun kuralları artık yükleniyor → yeni `runtime.clock.game_tick` 4,2 ms; foliage_wind kapsamı yok). Yani fark LTCG'ye
   ayrıştırılamaz. Kare GPU'ya bağlı (advance ≈ GPU 24 ms), CPU kaydı karenin ~%13'ü → LTCG kaybı FPS'yi değiştirmez.
   Temiz A/B yalnız aynı kaynaktan iki derlemeyle olur; gerekirse yap.
   ★ YAN BULGU (LTCG değil, GPU): `shadow_atlas` 1,6 → 4,5 ms; **güneş gölgesi KAPALIYKEN de 3,9 ms** (sabah 0).
   Güneş üçgeni 4,7 M → 0,9 M düştüğü halde atlas üç katına çıktı → maliyet yerel ışık gölgelerinde
   **TEŞHİS (aynı akşam, IPC `viewport.frame_timings.shadow_lights`):** ışık etki alanı DEĞİL. 5 spot (6,7,8,11,13)
   her kare `dirty_faces=1`; `invalidated_by` = animasyonlu karakterler (`swat_guard_outdoor`, `10_Soldier_head`,
   `5_Object_*`). Sabah kurallar reddedildiği için NPC'ler donuktu → yüzler önbellekteydi. Kirli yüz statik/dinamik
   böler (statik derinlik geri yüklenir), AMA `MaterialPreviewShadow.cpp` `caster.dynamic = hasSkinning ||
   isScatterGroup || isScatterProxy || ...` → **bitki örtüsü HER ZAMAN dinamik** sayılır ve her kirli yüzde yeniden
   çizilir: kare başına 24 143 scatter örneği, 13,6 M üçgen; atlas GPU 4,56 ms + CPU 2,38 ms (CPU kaydı artışının
   asıl kaynağı da bu, LTCG değil). Önerilen düzeltme: yerel (perspective) yüzde, alt kümesi değişmemiş scatter
   (`subset->hash`, Rigid politika salınımı zaten yok sayıyor) statik tarafa → `staticKey`'e girer, yalnız iskeletli
   karakter üstüne çizilir. Dosya panoda `sun_cascade_cost` kilidinde — dokunmadan önce kullanıcıya sor.
   Eski metin: **★ Sinsi olan — CPU hızı sessizce düşebilir (LTCG kalktı).** Derleme temiz, uygulama "normal" görünür.
   RoadValley ya da çalışma sahnesinde `rt.perf` / `viewport.frame_telemetry` CPU kare süresini eski exe ile
   karşılaştır. Beklenen fark birkaç yüzde. %10'u geçerse sıcak yol modüller arası satır içi açmaya
   dayanıyor demek → ajana söyle; LTCG'yi geri açmak yerine o fonksiyon başlığa taşınır.
6. ✔ (Player) `agent.discover`, `player.display`, `viewport.frame_timings`, `player.operator atmosphere.*` çalışıyor; render.status/upscale_stats/rig.list_characters Player politikasında YOK (beklenen). Studio smoke ayrıca koşulmadı. **IPC smoke:** `agent.discover`, `rig.list_characters`, `viewport.upscale_stats`, `render.status` eskisiyle aynı
   cevabı vermeli (bölme davranış değiştirmemeli; değiştiriyorsa bir overload artık görünmüyor).

## ★ TAA rüzgâr izi — "geçmişteki yüzey hâlâ burada mı?" testi (2026-12-14, Claude) — DERLEME YOK, Player'ı yeniden aç

> Yalnız `raster_taa.comp` değişti (`.spv` üç yerde: source, `x64/Release/shaders`, `shaders_vk11`). TAA pipeline'ı
> açılışta bir kez kurulur → çalışan Player/Studio eski shader'ı tutar.
> Kök: commit'lenmemiş TAA yeniden yazımındaki "durgun siluet" tutma kuralları (`mixedSky` %94 KIRPILMAMIŞ geçmiş,
> blend 1/32; `clipHistory` karanlık luminans iadesi) "durgun"u kamera + 1 px komşu hızıyla ölçüyordu. Dalın 1 px'ten
> fazla ayrıldığı piksel statik gök/sırt gösterir → "durgun" sayılır → dal ~32 kare yerinde kalır.
> Düzeltme: 3x3 derinlik aralığında geçmişin yüzeyi (ön plan ya da gök) yoksa `still = 0` → olağan kutu kırpması.

1. **Görsel (asıl test):** fırtına rüzgârlı ağaçlar gökyüzü/sırt önünde, kamera sabit. Siluetin dışında noktalı ikinci
   ağaç kopyası OLMAMALI; `viewport.set_taa false` ile alınan kareye kenar kalınlığı yakın olmalı.
   Hâlâ varsa: iz 1 px'ten genişse test devreye girmiyor (`zNear`/`priorDepth` kodlaması); yalnız sırt önündeyse 0,75 log2
   eşiği o mesafe oranı için gevşek.
2. **Durgun sahnede kenar kalitesi:** rüzgâr kapalı/hafif, kamera sabit → ince iğneler ve gök boşlukları titremeden
   yakınsamalı. ★ Sinsi olan: gök boşluklarında tek tük piksel yanıp sönmesi — bu, testin alt-piksel iğneyi "gitti"
   sanmasıdır (3x3'te hiç iğne örneği yok). Görülürse testi 5x5 halkaya genişlet, eşiği değil.
3. **Kamera dönüşü/yürüme:** zemin ve duvarlarda yeni bulanıklık/titreme olmamalı (aynı yüzey 3x3'te hep var → test
   tetiklenmez). Bozuksa log-derinlik karşılaştırması half hassasiyetinde yanlış pozitif veriyor.

## ★ Scatter LOD zinciri P0+P1 (2026-12-14, Claude) — TAM derleme (struct düzeni + raster_cull ABI)

> Not: [SCATTER_LOD_SHADOW_POLICY.md](SCATTER_LOD_SHADOW_POLICY.md) §0. Yalnız flat SoA kaynak LOD alır. Shader derlendi
> (`raster_cull.spv` iki yerde + `shaders_vk11`). Kalibrasyon sahnesi RoadValley (Player), aynı spawn/kamera.

1. **Açılış logu** `[ScatterLod]`: her flat kaynak için tek satır — üçgen/bileşen sayısı, LOD1/LOD2 üçgeni ya da ret
   gerekçesi (`too_few_triangles`, `too_few_components`, `mostly_one_piece`, `no_saving`). Çim/çalı kaynaklarının
   çoğu LOD üretmeli. Hepsi `mostly_one_piece` ise weld eşiği/çapa oranı yanlış; hiç satır yoksa flat ön geçiş çağrısı
   tetiklenmiyor (kaynak facade'den geliyor olabilir — o yol ölü, LOD almaz).
2. **Yüzey:** `scatter.get_lod {group}` → `mode auto`, `effective_enabled true`, eşikler 160/64/16 (rüzgârsız grupta
   proxy 0). `scatter.set_lod {group:"*", mode:"off"}` → `changed_groups` = grup sayısı. Hata dönüyorsa dispatch/Player
   politikası eksik.
3. **A/B (aynı kamera, 3 s ortalama):** `mode off` ↔ `auto`; `viewport.frame_telemetry`: `auto`'da `lod_instances` > 0,
   `lod_triangles` > 0 ve `visible_triangles` belirgin düşük (hedef ≤ ~4 M @720p, bugün 13,7 M). `off`'ta lod_* = 0.
   Değişmiyorsa: imza kontrolü bağlamaları tazelemiyor (P0-1 hâlâ açık) ya da `lodPixelScale` 0 geliyor.
4. **Preset (P0-1):** `viewport.set_quality` Full ↔ Balanced/Performance → `visible_triangles` ve `proxy_instances`
   hemen değişmeli (eskiden yalnız sahne yeniden açılınca değişiyordu).
5. **Gölge (P0-2):** `viewport.frame_timings` shadow_atlas, Balanced/Performance'ta ≈ Full'daki (~1,6 ms), eskisi gibi
   ~4,7 ms DEĞİL. Görüntüde bitki gölgeleri LOD'a göre seyrelmiyor (kaskadlar sahibi tam ayrıntıyla çizer).
6. **Panel:** Terrain → Scatter grup → "LOD Chain": mod Custom → eşik sürükleme anında etki eder; "LOD1 Keep" Enter
   ile → kısa geometri yeniden kurulumu + yeni `[ScatterLod]` satırları. `scatter.get_lod` panel değerini okur.
7. **Görsel geçiş:** 10 / 25 / 50 / 100 m yürü. Seviye değişimi tek tek bitkilerde titreşim/patlama değil yumuşak
   dağılmış (bant titremesi) olmalı; rüzgâr LOD seviyelerinde de sallanıyor olmalı.
8. **★ En sinsi:** uzak çayır **seyrek ama makul** görünüyor. Kimse bug demez. `off` ↔ `auto` aynı kareden iki ekran
   görüntüsü (scratchpad) al, 25–60 m bandında yeşil kapsamayı karşılaştır; zemin belirgin açılıyorsa `lod2_keep`
   ya da genişletme çarpanı yetersiz → eşikleri büyütmek değil keep'i artırmak doğru düğme.
9. **Kaydet/aç:** RTP grup altında `lod` anahtarı; Custom değerler yeniden açılışta korunuyor.

## OBB parçacık collider'ının SINIRLARI da katı yeniden kullanımdan geliyor (2026-12-13, Claude) — `scene_data.h` (düzen DEĞİŞMEDİ, ama geniş başlık)

> Ölçüm (sis+fırtına, dışarıda): `sim.collider.obb_rigid_reuse` 20/tik çalışıyor, ama `pose_or_handle_miss` + `surface_cache_rebuild`
> hâlâ ~2/tik (~2 ms). Şüpheli tüketici: parçacık collider SINIR çözücüsü ObjectOBB modunda yüzey önbelleğinden kesin mesh sınırı
> istiyordu → hareketli mesh her tik yeniden kuruluyor ve OBB memo'su siliniyordu. Artık ObjectOBB sınırı = OBB'nin dünya AABB'si.

1. `perf.list` 3 s farkı: `sim.collider.surface_cache_rebuild` ≈ 0/tik, `sim.collider.pose_or_handle_miss` ≈ 0/tik. Hâlâ ~2/tik ise
   tüketici başka (sınır yerine mesh volume / yüzey örnekleme / SDF) — `RT_PERF_COLLIDER_NODE=<ad>` ile açıp `.selected` sayaçlarına bak.
2. Kıvılcım/duman hareketli kutulara (sandık, kovan) hâlâ çarpıyor, havada görünmez duvar yok.

## ★ Yerel ışık yüzlerinde scatter ÖRNEK BAŞINA eleniyor + rigid çapa düzeltmesi (2026-12-13, Claude) — `MaterialPreviewShadow.cpp` (+ dar başlık `ShadowDirtyReasons.h`, `RtIpc/RtPython`)

> Ölçüm (çapa düzeltmesinden önce): GPU 60,8 ms, shadow_atlas 49,4 ms; istasyonun 3 nokta ışığı her kare 6 yüz / ~1,1 M üçgen;
> 3 s'de 945 yüz içerik (rüzgârlı bitki), 525 yüz kamera yüzünden kirli. Çapa düzeltmesiyle derlenen sürümde: DURUNCA düşüyor,
> HAREKETTE geri geliyor (kamera bağımlılığı) — bu parti onu kapatıyor.
> Kök 1: "rigid" çapası `ri.transform` çevirmesiydi = T + R·S·t_kaynak → pivot ofseti rüzgârla dönüyordu (rigid = auto gibi).
> Kök 2: scatter yerel yüzde tek birleşik kutu (bütün çayır) + kameraya göre ayıklanmış listeden çizim.
> Düzeltme: instance başına sallanma zarfı; yüz başına (etki kutusu ∩ yüz frustum'u) alt küme önbelleği, global tampondan bitişik
> koşular; boş alt küme = o yüzün caster'ı değil; yerel yüzler kamera listesini kullanmıyor. Güneş kaskadları değişmedi.

1. Güneş kaskadları: directional ışığın triangles/draw_calls ve görüntüsü eskisiyle aynı. Değiştiyse örnek başına kapı kaskada sızmış.
2. İstasyonun 3 nokta ışığında `shadow_lights[].scatter_instances` küçük (yalnız oda kutusundaki bitkiler, muhtemelen 0),
   `triangles` ~1,1 M'den çok düşük, draw_calls ~460'tan düşük. ~1,1 M sürüyorsa scatter zarf alamamış → eski yol.
3. Oyuncu YÜRÜRKEN ve kamera dönerken o ışıklarda `dirty_faces`≈0; `shadow_dirty_reasons.all.camera_dependent` yerel yüzlerde artmıyor.
4. Rüzgâr eserken `dirty_faces`≈0, `invalidated_by` boş (rigid varsayılan).
5. `shadow_atlas` GPU 49 ms'nin çok altında, kare 61 ms'den belirgin düşük — durarak VE yürüyerek ölç.
6. ★ SİNSİ: aydınlık odanın İÇİNDEKİ bitki hâlâ gölge düşürüyor mu? Kaybolursa zarf/etki kutusu testi fazla agresif — sahne "temiz"
   göründüğü için kimse raporlamaz. Bir bitkiyi taşıyınca gölge takip etmeli; bayat kalırsa `generation`/devralma testi hatalı.
7. `RT_SHADOW_ATLAS_CACHE=0` ile A/B: görüntü aynı.

## ★ Proje açılışında abort: malzeme `texture` alanı nesne olunca (2026-12-13, Claude) — `MaterialManager.cpp`

> Player 20:21 SIGABRT, yığın `MaterialManager::deserialize → collectTextureRequest` (PDB ile çözüldü). Son_Sinyal_Highlands_RoadValley
> `.rtp.shared`'de 3 malzemenin 9 doku alanı yol metni yerine doku MANİFESTİ nesnesiyle yazılmıştı (dış araçla sahne düzenlemesi);
> `get<std::string>()` JSON istisnaları kapalıyken süreci öldürüyor. Sahne onarıldı (yedek `.rtp.shared.texturefix.bak`), motor
> artık metin olmayan `texture`'ı atlıyor. /Zs PASS.

1. Aynı sahne açılıyor; Basalt / Alpine Snow / Alpine Range Snow malzemeleri dokulu (onarılmış dosya ile).
2. Yedek dosyayla (bozuk) açılış artık ÇÖKMEZ; o 9 doku boş gelir. ★ Sinsi: çökme yerine dokusuz zemin — kimse raporlamaz.

## ★ Yerel ışık gölgesi + rüzgâr LOD'u (2026-12-13, Claude alt ajanları) — TAM DERLEME (struct düzeni değişti)

> ⚠ Yaygın struct düzeni değişti: `InstanceGroup` (`WindSettings`: +1 bayt politika, +3 float LOD), `RasterInstance` (+1 bayt),
> `rtapi::ScatterWindInfo/Patch`, `ShadowDirtyReasons` (+`invalidatedBy`), `FoliageWindUpdateStats`. Artımlı derleme eski .obj
> bırakırsa erişim ihlali kod hatası sanılır → tam rebuild. Yeni başlık `include/Viewport/LocalShadowInvalidation.h` (yalnız başlık).
>
> Ölçüm (öncesi, Player, yoğun bitki + fırtına, oda içinde nokta ışıklar): GPU 57 ms, `shadow_atlas` 33 ms; 3 nokta ışık her kare
> 6 yüz, ~1–1,15 M üçgen; kirleten = rüzgârlı scatter (`ss_hl_wildgrass_*` …); `runtime.step.foliage_wind` 1,8–2,2 ms/tik.
> KÖK: `MaterialPreviewShadow.cpp` scatter grubu/proxy'yi `cullable=false` sayıyordu → yüz frustum'u ve ışık etki kutusu
> hiç elemiyordu, dışarıdaki çim odadaki her ışığın her yüzüne giriyordu; rüzgâr her kare dönüşümü yazdığı için içerik hash'i değişiyordu.
> Düzeltme: (a) scatter için örnek worldBBox birleşimi (+salınım payı), yalnız yerel yüzlerde eleme; imza ve çizim aynı eleme lambdası;
> (b) `local_shadow_invalidation` auto|rigid|static (rüzgârlı grup varsayılanı rigid); (c) rüzgâr LOD'u mesafe+ekran boyutu
> (35 m + 10 m bant, ekranın %1'i), frustum YOK; duran uzak bitki yeniden yazılmaz.

Aynı sahne, aynı nokta (odada, bitkiye yakın), oyuncu duruyor, rüzgâr esiyor:

1. `scatter.get_wind {group}` rüzgârlı grupta `local_shadow_invalidation:"rigid"`, `_source:"default"`, ayrıca `lod_distance 35`,
   `lod_fade 10`, `lod_min_screen_size 0.01`. Rüzgârsız grup "auto". Rüzgârlı grup "auto" diyorsa çözümleme/senkron bağlantısı kopuk.
2. `perf.list` 3 s farkı: `foliage_wind.plants_skipped` büyük, `plants_animated` küçük (sayılar ms alanında, sayı olarak oku);
   `runtime.step.foliage_wind` 1,8 ms'nin belirgin altında. `plants_animated` = toplam bitki → kapı çalışmıyor (kamera yok / lod 0).
3. `viewport.frame_timings` (reset + 3 s): o 3 nokta ışıkta `triangles`/`draw_calls` ~1 M / 400'ün çok altında; `dirty_faces`≈0,
   `cached_faces`≈6; `shadow_atlas` 33 ms'nin çok altında. Hâlâ kirliyse `shadow_lights[].invalidated_by` hangi mesh anahtarını söylüyor.
   Hâlâ ~1 M üçgen → scatter sınırına güvenilmedi (geçersiz worldBBox ya da sim havuzu slotu) ya da bitki gerçekten etki kutusunda.
4. A/B: `scatter.set_wind {group, local_shadow_invalidation:"auto", lod_distance:0, lod_min_screen_size:0}` → eski maliyet geri
   gelmeli, `invalidated_by` o grubun anahtarlarıyla dolmalı. Sonra `local_shadow_invalidation` alanını sil→varsayılan için
   paneldeki combo'yu "Default"a çek. Negatif `lod_distance` hata dönmeli.
5. Görsel: yakın (35 m içi) bitkiler sallanıyor; uzaktakiler 35–45 m bandında yumuşakça duruluyor, sıçrama yok. Yerinde
   kamerayı döndür → hiçbir şey değişmemeli, sayaçlar sabit (değişirse görüşe bağlı bir terim kalmış).
6. Güneş: 3 kaskadın üçgen sayıları ve görünüşü eskisiyle aynı (bu partide dokunulmadı).
7. Lamba altında, etki kutusunun hemen içindeki bitki hâlâ gölge atıyor; kutu kenarında gölge kaybolursa salınım payı/worldBBox dar.
8. Panel: "Wind LOD (CPU)" üç alanı ve "Local Shadow Invalidation" combo'su `scatter.get_wind` ile iki yönlü eşleşiyor; değişiklik
   1–2 karede etkili. Kaydet/yeniden aç: "static" ve LOD değerleri kalıcı, source "authored". `inherit_atmosphere` açık kaydedilen
   proje AÇIK yükleniyor (simdjson okuyucusu bu alanı hiç okumuyordu — düzeltildi).
9. ★ SİNSİ: salınım ortasında kapının dışında kalan bitki eğik donup kalmamalı — banttan çıkınca `plants_written` 0'a iner ve uzak
   bitkiler DİK durur. Eğik donmuş çim kimsenin bug diye raporlamayacağı bir sonuçtur.

Bilinen kalanlar: etki hacmi İÇİNDEKİ scatter yerel yüzlerde hâlâ kamera-ayıklamalı sıkıştırmayla çizilir (kamera hareketinde o yüz
yeniden çizilir); güneşin 2,5 M üçgeni ayrı iş; `local_shadow_invalidation` yalnız scatter gruplarında (sahne nesnelerinde gölge
bayrağı yapısı yok).

## ★ Hareket eden NPC collider yüzey önbelleği her tik yeniden kuruluyordu (2026-12-13, Claude) — `scene_data.h` (TAM derleme: SceneData üyesi eklendi)

> Ölçüm (Player 15:46, Son Sinyal, iki robot devriyede): `sim.collider.surface_cache_rebuild` 2–5/tik (1–1,9 ms/tik),
> `sim.collider.obb_resolve` 21–50/tik (0,8–1,8 ms/tik); sim tik 3,3–5,4 ms. Kullanıcı: iki robot vurulup durunca sim 4 ms düştü.
> Sebep: parçacık collider OBB çözücüsü her çağrıda yüzey önbelleğini ister, robot pozu her tik değiştiği için 35k üçgenlik
> önbellek baştan kurulur. Düzeltme: REST pozundan kurulmuş (P_orig × final) düz mesh'lerde poz değişimi KATI ise (dönme+öteleme)
> OBB önbelleği matris farkıyla taşınır; yüzey yeniden kurulmaz. Ölçek değişimi / epoch değişimi / keyframe yeniden pozu eski yoldan.
> Yeni sayaç `sim.collider.obb_rigid_reuse`. /Zs PASS (GameNpc, RtApiFluid üzerinden, iki yapılandırma).

1. Player Son Sinyal, robotlar devriyedeyken 3 s `perf.list` farkı: `sim.collider.surface_cache_rebuild` ≈ 0/tik (eski 2–5),
   `sim.collider.obb_rigid_reuse` tikte onlarca, sim tik ~2 ms düşük. Rebuild hâlâ 2/tik ise yeniden kurulumu OBB DIŞINDA bir tüketici
   (sınırlar / mesh collider üçgenleri / yüzey örnekleme) tetikliyor — `RT_PERF_COLLIDER_NODE=ss_sentry` ile sebep sayaçlarına bak.
2. Robota ateş: kıvılcım/duman robot gövdesinden sekiyor, robotun ESKİ konumunda havada çarpışma YOK.
3. ★ SİNSİ: döndürülmüş ve aynı anda ölçeklenen bir nesnede OBB eski yoldan gelir (doğru); yalnız katı hareket kısa yoldan.
   Collider kutusu dönen robotla birlikte dönmüyorsa matris farkı ters sırada demektir.

## Güneş kaskatları ve bulut süresi • Canlı test tamamlandı • 2026-12-13

**Sonuç:** Statik derinlik önbelleği çizim çağrılarını %64 azalttı ancak bu sahnede
atlas GPU süresini yaklaşık %15 artırdı. Testten sonra kod ve varsayılanlar değişmedi.
Önbellek açık, seyrek güncelleme kapalı. Yeni derleme beklenmiyor.

Son Sinyal Exterior, x64 Release Player, 1280×720 Full, aynı sabit kamera ve 4,2 m/s
rüzgâr. Her koşul 8 saniye. Atlas ve bulut sütunları hareketli GPU ortalamalarının
medyanı, toplam GPU son 256 karenin ortalaması. Süreler ms cinsinden.

| Koşul | Kare | Atlas | Bulut | Toplam GPU | Gölge çizimi/kare | Üçgen sayacı/kare | Kopya/kare |
|---|---:|---:|---:|---:|---:|---:|---:|
| Referans | 458 | 0,534 | 1,224 | 5,936 | 249 | 1.860.664 | 0 |
| Önbellek | 457 | 0,617 | 1,199 | 6,022 | 89 | 164.348 | 12 MiB |
| Önbellek + seyrek güncelleme | 455 | 0,620 | 1,221 | 6,091 | 89 | 164.348 | 12 MiB |

Yakın/orta/uzak statik çizim sayıları 3/5/152, dinamik sayılar 21/21/47.
Rüzgâr açıkken her kaskatta kare başına 6 scatter mesh değişti, hiç erteleme olmadı.
0 m/s testinde scatter değişimi sıfırlandı. Orta kaskat 174 karenin 87'sinde ertelendi.
Uzak kaskatta erteleme yine sıfırdı. Bunun nedeni henüz doğrulanmadı.
Kamera dönüşünde 88 kare tam çizim, durunca 115 kare geri yükleme görüldü.
Full → Performance → Full geçişi ve sayaç tutarlılığı geçti. Sabit görüntülerde
belirgin bozulma görülmedi. Hareketli görüntüde titreşim kontrolü açık.

### Sonraki çalışma için öncelikler

1. Yalnız uzak kaskatta önbelleği deneyin. 152 statik çizimi önleyip kopyayı
   12 MiB'den 4 MiB'ye indirme adayı. Kopya ve senkronizasyon maliyetini ölçün.
2. Rüzgâr açıkken ertelemeyi bozan scatter girdisini ve sabit merkez hesabını inceleyin.
3. Rüzgâr kapalıyken uzak kaskatta değişen imza bileşenini ayrı sayaçlarla bulun.
4. Yaklaşık 1,2 ms süren bulut aşamasında tarama, çözümleme ve gölge maliyetini ayırın.

Ortak başlıklarla son derleme **34 dakika** sürdü. Mümkünse değişiklikleri
odaklı .cpp dosyalarında ve dar kapsamlı özel başlıklarda toplayın.

### Önceki teşhis ve derleme kapsamı

Önceki teşhis tamamlandı. **Son_Sinyal_Exterior.rtp**, 720p Full, sabit kamerada
466 ve 553 kare boyunca 3/3 kaskatta yalnız `caster_content` değişti. İç mekân
`Son_Sinyal.rtp` aynı testi üretmiyor. İlk 16 anahtar bütün değişen nesneleri göstermez.

**Tek x64 Release derlemesi.** Player ve Studio aynı zamanlama düzenini kullanır.
RasterGpuTimers.h ve RasterStageTimings.h içindeki aşama sayısı 18 oldu.
VulkanBackend.h içindeki CPU RasterInstance rüzgâr işareti aldı. Bağımlı dosyaları
birlikte derleyin. Yeni `src/Viewport/ShadowCascadePolicy.h` kaynak ağacında olmalı.
Shader, RTP ve GPU bağlama düzeni değişmedi.

### Aynı exe ile karşılaştırma

Her koşulda yalnız bir Player açık olsun. Aynı kamera ve hava durumuyla ısınma sonrası
ölçün. PowerShell'de proje kökünden aşağıdaki satırları kullanın.

```powershell
$scene = (Resolve-Path 'RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Exterior.rtp').Path
$exe = (Resolve-Path 'x64/Release/RayTrophiPlayer.exe').Path
$env:RT_SHADOW_CASCADE_DEPTH = '1'
$env:RT_SHADOW_CASCADE_CADENCE = '0'
Start-Process -FilePath $exe -WorkingDirectory (Split-Path $exe) -ArgumentList '--project', $scene
# Sahne tamamen yüklendikten sonra
python -B scripts/test/probe_shadow_cascades.py --player --seconds 8
```

Ortam değişkenleri süreç başında okunur. Player'ı kapatıp sıradaki koşulla yeniden
açın. Diğer önbellek anahtarlarını varsayılanda bırakın. Sonunda test kabuğunu kapatın.

| Koşul | DEPTH | CADENCE | Beklenen |
|---|---|---|---|
| Referans | 0 | 0 | Kaskatlarda stores ve restores sıfır |
| Varsayılan | 1 | 0 | Sabit kamera ve karışık içerikte restores artar, static_draws azalır |
| Deneysel | 1 | 1 | Yalnız poz veya sabit merkezli rüzgâr değişiminde orta ve uzak deferred artabilir |

Kaskatlarda aynı statik anahtar ikinci kez kirli çizime gelince opak derinlik
saklanır. Kamera sürekli hareket ederse yeni kopyalar üretilmez. D32 tampon atlasın tamamı kadardır (2026-12-14: eskiden sabit 32 MiB → 1024² karoda yalnız 8 slot). 2048 atlas, desteklenmeyen aktarım, yetersiz kapasite veya
global instance yolunun kapalı olması tam çizime döner. 1024² başına 4 MiB
kopya maliyetini de hesaba katın. Eski gölgelerin kalmaması için dinamik katman
her çizimde temiz statik derinlik üstüne yazılır.

Deneysel sıklıkta ilk aktif kaskat tam hızda kalır. Orta en geç iki, uzak dört
karede güncellenir. Matris, malzeme, geometri, caster kümesi, görünürlük,
scatter culling, küre veya normal nesne dönüşümü değişikliği beklemeyi keser.
Rüzgâr işaretli bitkinin sabit konumdaki ölçek/dönüş düzenlemesi de gecikebilir.
Simülasyon havuzları bu istisnaya girmez. Kamera hareketi, ışık dönüşü, karakterin
bir duvar önünden ayrılması, rüzgâr durması ve Full → Performance → Full geçişinde
iz, gölge kayması, kaskat sınırında sıçrama ve Vulkan doğrulama hatası arayın.

### Sayaçları yorumlama

IPC `viewport.frame_timings` ve Python `frame_timings` aynı
`shadow_dirty_reasons.cascades` dizisini döndürür. Yakın, orta, uzak sırasındaki
üç satır tüm yönlü ışıklar için birikimlidir. İki okumanın farkını kullanın.
Her satırda `views = cached + deferred + full + stores + restores`.
`cached` tam eşleşme, `deferred` bilinçli erteleme, `full` tek geçiştir.
`static_draws` ve `dynamic_draws` gönderilen çizim sayılarıdır. `copy_bytes`
saklama ve geri yüklemeyi toplar. `changed_skin/scatter/other` her görünümdeki
değişen mesh sayılarıdır. Scatter sayısı rüzgâra özgü değildir.

Probda `active_directional_views=true`, `camera_endpoints_match=true` ve
`counter_mismatches=[]` arayın. GPU zaman damgası yoksa prob unsupported döner.
`rolling_mean` hareketli ortalamaların dağılımı, `latest_gpu_p95_ms` motorun son
penceresidir. `shadow_atlas` hazırlığı ve derin hacim gölgesini içerir.
`cloud_raster` bulut taraması, çözümleme ve gerektiğinde bulut gölgesini içerir.
Eski birleşik süreyle doğrudan kıyaslamayın. Fırtınasız hafif sürüklenmede artık
yalnız saat ilerledi diye harita yenilenmez. Hızlı sürüklenme, evrim, aktif fırtına,
güneş ve harita merkezi değişikliklerinde güncellemeyi kontrol edin.
Kazancı aynı derlemede atlas ve toplam GPU süreleriyle değerlendirin.
Dinamik katman çizilirken 3/3 kirli görünüm normaldir.

## ★★ Güneş kaskadı yeniden çizim teşhisi (2026-12-13, Claude) — .cpp + yeni header

Değişen: `MaterialPreviewShadow.cpp` (karo imzası bileşenleri ayrı tutuluyor), yeni `include/Viewport/ShadowDirtyReasons.h`,
`RtIpc.cpp`/`RtPython.cpp` (`frame_timings.shadow_dirty_reasons`). Davranış DEĞİŞMEDİ, yalnız sayaç.

1. Player'ı Son Sinyal ile aç (kamera sabit), `python scripts/test/probe_shadow_dirty_reasons.py --player`.
   Beklenen çıktı: `directional dirty views/frame 3.00` ve altında hangi nedenin /frame 3,00 olduğu. Bozuksa:
   `exe without shadow_dirty_reasons` → exe eski.
2. Sonucu bana ver; neden satırına göre düzeltme:
   - `caster_content` + `changed_casters` listesi → o mesh'ler her kare değişiyor (aday: rüzgârın kare başına 2176
     instance yüklemesi; rüzgâr 0'da bile 26 yükleme kalıyor). Çözüm: kaskadlarda o caster'ları dinamik katmana
     ayırmak (statik/dinamik bölmeyi kaskadlara açmak) ya da uzak kaskadda atlamak.
   - `base` + `materials_hash_changes` → bir malzeme her kare değişiyor (ıslak yüzey); gölge yalnız opaklık
     alanlarını hash'lemeli.
   - `camera_dependent` / `scatter_cull` → kamera-cull'lu scatter; kaskada kamera bağımlılığını kaldırmak.
   - `view_matrix` → kaskad merkezi kayıyor (kamera sabit olsa da).
   ★ SİNSİ: `none` yüksekse imza değişmeden çiziliyor → önbellek kapalı (`shadowCacheEnabled`).

Canlı A/B ile ELENENLER (2026-12-13, Player 720p, kamera sabit): hava (yağmur/şimşek/bulut kapsamı) → hâlâ 3/3
kirli; tüm karakter animasyonları duraklatıldı → 3/3; kalite ön ayarı (full/quality/auto, uyarlamalı bütçe) → 3/3;
rüzgâr 0 m/s → 3/3 (yükleme 2176 → 26). Bulut kapsamı 0 atlas aşamasını 1,43 → 0,53 ms indiriyor ama kirliliği değil.

## ★★ Işık adı kaydı (2026-12-13, Claude) — tek .cpp

`ProjectManager::serializeLights` artık `name` yazıyor.
1. Bir sahneyi kaydet → aç: ışık adları korunuyor mu (`lights.list` → `name`). Bozuksa `Light_<i>` görürsün.
   ★ SİNSİ: adla ışık arayan oyun kuralı/bölge betiği hatasız sessizce hiçbir şey yapmaz.
2. Açık kalan: kayıt dahili `__RayTrophi_Internal_SkyCloudVolume`'u `vdb_volumes`'a yazıyor (düzeltilmedi).

## ✔ CANLI PASS 2026-12-13 — Kümelenmiş ışık maskesi + jittersız frustum (öğleden sonra, Claude)

Değişen: `BodyCapsuleShadows.{h,cpp}` (CPU kümeleme, binding 6 +18,5 KB), `MaterialPreviewShadow.cpp` (bit 1024),
`VulkanViewportBackend.cpp` (çağrı + frustum jittersız), `RtIpc.cpp`/`RtPython.cpp` (`viewport.light_relevance.clusters`).
Shader: material_preview_frag/_sphere_frag/_covered derlendi, iki yere kondu (eski exe'de bit 1024 yok → etkisiz).
Taban (aynı gün, Studio 1680×945 material, kutular kayıtlı): main_pass 8,3–9,1, yerel ışıklar gizli 5,1–5,4.
Player 720p taban: GPU 7,2–7,8 ms, main 4,32.

1. **Görüntü aynı**: Son Sinyal material modunda dışarıdan ve odanın içinden (0,5; 1,6; 3,6 → 0; 1,2; -1) bak; ışıklar
   önceki gibi. ★ SİNSİ: bir ışık ekranın bir KARO bölgesinde (dikdörtgen, ~105×105 px) ya da belli bir mesafe
   bandında kesiliyorsa kümeleme yanlış (Y ekseni / dilim formülü / satır-sütun sırası). Kamerayı ışığa yaklaştır-
   uzaklaştır, döndür: kesik dikdörtgen kenar görülmemeli.
2. **IPC**: `viewport.light_relevance` → `clusters.uploaded=true`, `bounded_lights` ~36, `occupied_clusters` 4608'den
   ÇOK az (dışarıdan bakınca yüzler), `global_mask` yalnız güneş biti (+ menzilsiz ışık). `uploads` kamera dururken
   ARTMAMALI (hash atlaması).
3. **Test**: `python scripts/test/test_light_influence.py --live` → 7/7 (yeni c2).
4. **Maliyet**: aynı A/B (yerel ışıklar gizli / açık, 120 kare, dönüşümlü 2 tur). Beklenti: açık ≈ gizli + ≤1 ms
   (bina cephesi kümeleri hâlâ iç ışıkları görür). Değişmediyse: bit 1024 set mi, `clusters.uploaded` mı.
5. **Gölge önbelleği (jittersız frustum)**: TAA AÇIK, kamera DURURKEN `frame_timings.shadow_lights` güneş kaskadları
   ve scatter'lı yüzler `cached` olmalı (önce her kare dirty idi). Player 720p shadow_atlas 1,6 ms → düşmeli.
   ★ SİNSİ: ekran kenarında 1 px'lik nesne kırpılması (jitter payı) — görülürse frustum slack'i yetmiyor.
6. **Player**: `rt_player_atmosphere_perf.py` — 720p GPU 7,2 ms'den düşük olmalı.

## ★★ Çim ucu titremesi: kapsama koruyan alfa testi + LOD ölü bant (2026-12-13, yalnız shader — exe gerekmez)

Değişen: `material_preview_opacity.glsl` (cutout malzemede alfa × (1 + 0,25·mip)), `material_texture_arrays.glsl`
(`materialTextureSizePx`), `raster_cull.comp` (LOD eşiği bütçenin ±%10'u içinde sabit). Derlenip iki yere kondu:
material_preview_frag / _sphere_frag / _covered / _shadow_frag, raster_cull.

1. **Uzak çim**: Son Sinyal'de 20–60 m çim alanına TAA KAPALI bak, kamerayı yavaş kaydır. Uçlar artık kaybolup gelmemeli,
   uzak çim öncekinden biraz DOLGUN görünmeli (bu beklenen). Bozuksa: uzakta çim KALIN/blok gibi → ölçek 0,25 fazla
   (`PREVIEW_CUTOUT_MIP_COVERAGE_SCALE`, 0,15 dene); değişiklik yok → cutout bayrağı ya da sayfa boyutu okunmuyor.
2. **Yakın çim aynı** (mip 0'da ölçek 1). Yakında kalınlaşma varsa mip formülü hatalı.
3. **Gölge/ön geçiş uyumu**: çim kenarlarında arka plan rengi sızan delik/halka OLMAMALI (prepass ile ana geçiş aynı
   fonksiyonu kullanıyor). ★ SİNSİ: gölgeler uzakta biraz koyulaşır — bu doğru (kapsama korunuyor), hata değil.
4. **LOD**: kamera dururken `viewport` scatter proxy sayısı kare kare oynamamalı; hızlı uçuşta LOD bütçesi yine
   yakınsamalı (bant ±%10, saniyeler içinde oturmalı). Tri bütçesi aşılıyor ve hiç düzelmiyorsa ölü bant fazla geniş.

## ★★★ Işık etki alanı: menzil + hapsetme kutusu + görünür ilgi maskesi (2026-12-13, Claude + 3 alt ajan) — TAM DERLEME

`Light.h` değişti, TAM derleme. Shader'lar derlendi (frag ×3 varyant, sdf_surface, volume, rayfusion_rt_shadow). ★ Yeni
`rayfusion_rt_shadow.spv` eski exe ile RT gölgeyi bozar (ışık tablosu 32→80 B): derlemeden ÖNCE RT shadow açma.
Not: [LIGHT_INFLUENCE.md](LIGHT_INFLUENCE.md). Taban sayılar: Studio material 17,2 ms GPU / atlas 3,27 / main 11,16;
Player 720p 13,7 ms / atlas 7,95.

1. **Açılış + panel** (hızlı, bağımsız): Son_Sinyal_Exterior aç, bir nokta ışığı seç → "Influence" grubu var, "auto: 30.8 m"
   gibi bir değer yazıyor (ss_station_entry_key I=9,5 → 30,8 m). Grup yoksa exe eski. Directional'da grup GÖRÜNMEMELİ.
2. **Görüntü kırılmadı**: material modunda sahne 1. madde öncesiyle aynı görünmeli. Yalnızca ışıkların uzak kuyruğu
   hafifçe kararır (pencere). ★ SİNSİ: bir yüzey TAMAMEN karardıysa ya da ışık keskin bir daire kenarıyla kesiliyorsa
   pencere/kutu yanlış uygulanıyor demektir (menzil birimi, `sceneFlags` 512 biti, blok ofseti 2208 B).
3. **IPC**: `lights.get` → `influence_range_effective` var. `viewport.light_relevance` birkaç kamera itmesinden sonra
   `known=true`, `readbacks>0`. Hiç `known` olmuyorsa maske okunmuyor (slot kopyası / TRANSFER_SRC / bayrak).
4. **Kutular**: `python scripts/tools/fit_light_influence_boxes.py` (dry-run) → iç ışıklar `enclosed=yes`, dış ışıklar
   `no` olmalı. Mantıklıysa `--apply`. Kutular ~oda boyutunda (2–15 m) olmalı. 60 m'lik bir kutu, ışının kapıdan
   kaçtığını gösterir.
5. **Canlı test**: `python scripts/test/test_light_influence.py --live` → SUMMARY PASS. Dışarıdan bakarken gölgeli iç
   ışıklar `relevant=false`, `skipped_irrelevant=true`, `dirty_faces` 0.
6. **Maliyet (asıl hedef)**: Studio'da `C:/…/scratchpad` dışı bir şey gerekmiyor: `Probe-FrameStages.ps1` veya
   `frame_timings` material modunda. Beklenti: `main_pass` 11 → ~5–6 ms (iç ışıklar kutuyla piksel başına hemen
   reddedilir), `shadow_atlas` 3,3 → ≤2 ms (yalnız güneş kaskadları). Player 720p: GPU 13,7 → ≤8 ms civarı.
   İyileşme yoksa: `shadow_lights[].far_z` hâlâ ~928 mi (menzil uygulanmıyor), `draws`/`tris` hâlâ milyonlar mı (kutu
   eleme çalışmıyor).
7. **Geçiş**: kamerayı dışarıdan kapıdan içeri sür. Odaya girince gölgeler doğru olmalı, ilk 2–3 karede gölge
   eksikliği ya da başka ışığın gölgesi (çöp desen) GÖRÜLMEMELİ. Görülürse `tileViewKeys` kapısı çalışmıyor.
8. **Sızıntı**: kutulu iç ışıklar dış zemini/cepheyi artık aydınlatmamalı. Bu kasıtlı ve DOĞRU. Pencere/kapı önündeki dış zemin
   kararıyorsa ve sanat açısından ışık isteniyorsa o ışığın kutusu kapıdan dışarı genişletilir.
9. **Kaydet/aç**: kutulu sahneyi farklı adla kaydet, aç → kutular duruyor. Eski bir RTP sorunsuz açılmalı (alanlar yok
   → varsayılan).
10. ★ SİNSİ: performans iyileşti ama bir odanın içine girince bir ışığın gölgesi **hiç** yok. Sebep, ilgisiz sayılıp
    bütçe dışında kalması (gecikme). 12 okumadan sonra düzelmezse `previewLightRelevant` mantığı yanlış.
11. Bundan sonra `station_grass.py` içindeki `ss_verge_outside` bölge kuralını sökmeyi değerlendir (ayrı iş).

## ★ NavGrid: NPC'nin kendi gövdesi grid'de delik açıyordu + otomatik bake erken (2026-12-12 14:59 Player sonrası, Claude) — `GameNavigation.cpp`, `GameNpc.cpp`

**15.18 Player • PASS 1–2** Otomatik grid 1515 açık hücre (+110). İki robotun altı ve üç hedef açık, kasa engelli.
**3–4 doğu PASS, batı FAIL** Batı iki açılışta L rotasının farklı kollarını atladı. [Ölçümler](SON_SINYAL_PLAYER_20261212.md)

> 14:59 Player ölçümü: **PASS** yakın ateş (doğu robotu 3,2–4,2 m'de art arda vurdu, oyuncu 3 kez öldü/doğdu); robot kapsülle kapıdan
> çıkıp koridorda kovaladı; NavGrid `cell_size` 0,25, 125×82, elle bake 0,08 s; kasa (0,9;−7,55) engelli. `physics.get_body` Player
> politikasında yok (`unsupported_in_player`) → collider oturtma Studio'da ölçülecek. **FAIL 1:** grid'deki ~2×2 m'lik engel bloğu
> ROBOTLA birlikte yer değiştiriyordu: sütun taraması yok sayılan NPC gövdesinin İÇİNE adım atıyor, "içeride başladım" diye
> aşağı sıçrıyor, robot kutusu zemine 2 cm gömülü olduğundan sıçrama zemini de atlıyor → hücre yüzeysiz → engelli. Sonuç: iki robot
> da kendi doğduğu yerin çevresine giremiyor, devriye noktalarını atlıyor (1. robot x −1,0…0,24 arası gidip geliyor). Düzeltme:
> yok sayılan gövde `raycastIgnoring` ile ışına SAYDAM. **FAIL 2:** açılıştaki otomatik bake 1. robot odasını kapalı verdi, aynı
> ayarla elle bake açık verdi → bake gövdeler kurulmadan koşuyor (olası; FAIL 1 ile karışık olabilir). Düzeltme: otomatik bake
> bütün rigid gövdeler `created` olana dek (en çok ~120 tik) bekler. `/Zs` PASS ikisi de.

1. Player açılışı: `game.navigation status` → `walkable_cells` 1405'ten belirgin FAZLA; `sample` (1,8;0;−9,0) ve (−1,0;0;−6,7) yürünebilir
   AÇILIŞTA (elle bake yapmadan).
2. Robotun bulunduğu nokta grid'de yürünebilir (robot konumunda `sample`). Engelliyse FAIL 1 sürüyor.
3. 30 s: 1. robot x −1,6 ile 1,8 arasında L-döngüyü bitiriyor; doğu robotu x 12,8–15,5 dikdörtgenini tam dolaşıyor, `waypoint_index` sırayla.
4. ★ SİNSİ: robot hâlâ dolaşıyor ama dikdörtgenin yalnız YARISINI — makul görünür, devriye noktası atlanıyordur.

## ★★ Motor partisi: collider oturtma + NPC hareket kapsülü + NavGrid (2026-12-12, Claude + 2 alt ajan) — TAM DERLEME

**12 Aralık doğrulaması** [Player ve Studio raporu](SON_SINYAL_PLAYER_20261212.md)

- **PASS 1, 2, 9, 10** Eski RTP kutusu y −0,019…1,475 m. Elle ayar, üç hatalı girdi ve dört düşürme deneyi geçti.
- **3 PASS** Grid ve örnekler doğru. Bake süresi ölçülmedi. **4–5 FAIL** Odalar arası yol ve batı devriyesi başarısız. Doğu geçti.
- **6 PASS** Doğu robotu duvar arkasındaki hedefe giderken durdu. **7 KISMİ** Dar panelde iki alan etiketi görünmüyor.
- **8 PASS** Elle ayarlar ve revizyon 2 korundu. **Hareket tipi FAIL** Kırılabilir Kinematic gövdeler açılışta Static oluyor ve böyle kaydediliyor. Asıl sahnenin üzerine kaydetmeyin.

> ⚠ **YAPI DÜZENİ DEĞİŞTİ:** `RigidBodyObject` (+`collider_fit_manual`, `collider_center`, `collider_half_extents`),
> `NpcAgentComponent` (+`agent_radius`, `agent_height`), `RtApi.h`, `JoltWorld.h` (+`capsuleCastAll`). Artımlı derleme eski
> .obj bırakırsa erişim ihlali kod hatası gibi görünür → **tam rebuild**. Bir önceki bölümdeki (nöbetçi kilitlenme / yakın ateş)
> düzeltmeler de bu derlemeye dahil.
>
> Ne değişti: (1) Box/Sphere/Capsule otomatik boyutu artık ilk üçgenin normalinden kurulan keyfi eğik çerçeve değil, mesh rest
> sınırı + nesne eksenleri (R-07 kutusu zemin altına 0,23 m iniyordu); elle ayar `collider_fit/center/half_extents` (RTP, IPC
> `physics.add_body` / yeni `physics.set_collider_fit`, Python, Body sekmesi). Eski RTP'lerin rest verisi `collider_fit_rev<2`
> ise yok sayılır. (2) NPC: küre yığını söküldü, dikey kapsül Jolt'ta süpürülür, kendi gövdesi yok sayılır (Studio Playtest'te
> de duvar tutar). (3) NavGrid: hücre 0,25 m, sütun aşağı taranıp en alçak tavanı yeterli yüzey, engel = gerçek collider prob,
> tampon = ceil(yarıçap/hücre).

1. **R-07 collider** (Son Sinyal, sim koşmadan): `physics.get_body ss_sentry` → `resolved_aabb_min.y`≈−0,02, `max.y`≈1,48,
   x −0,51…0,52, z −0,49…0,88. Hâlâ −0,25…1,5 → eski OBB yolu (facade mesh ya da bayat rest verisi).
2. **Elle ayar + hatalı girdi:** `physics.set_collider_fit object=ss_sentry collider_fit=manual collider_center=[0,0.7,0]
   collider_half_extents=[0.4,0.7,0.4]` → aabb y 0…1,4. Sonra yarı boyut 0, vec3 içinde string, `collider_fit="bogus"` →
   net hata, uygulama AYAKTA. Çökme = atlanmış tip denetimi.
3. **NavGrid** (`game.navigation status`): `cell_size` 0,25, `walkable_cells` binlerle (eski 58/672), `bake_ms` < ~300.
   `sample` (1,8;0;−9,0), (−1,0;0;−6,7), (14,0;0;3,8) yürünebilir ve y≈0 (3,2–3,4 = tavanı seçiyor); (0,9;0;−7,55) kasa ENGELLİ.
4. **find_path** robot→oyuncu ve iki oda arası başarılı, kapıdan geçiyor. `start/goal_not_walkable` → kapı 2 hücre tamponla
   kapandı (0,9 m kapıdan 0,49 m yarıçaplı robot zaten sığmaz — kapı genişliğine bak).
5. **Player 30 s:** 1. robot L-döngüyü bitiriyor, kasaya takılmıyor; doğu robotu dikdörtgende; ikisi de duvara/çatıya girmiyor;
   yaklaşınca 2 m'de de ateş.
6. **Studio Playtest:** robotlar artık duvardan GEÇMİYOR (kinematik gövde yokken de kapsül tutuyor).
7. **Panel:** Body sekmesinde Shape + Collider Fit; manual'de Center/Half Extents. Entity Inspector NPC'de Body Radius/Height (0=oto).
8. **Kaydet/aç:** manual gövdeli proje → alanlar + `collider_fit_rev:2` dosyada, yeniden açınca aynı `get_body`.
9. **Regresyon:** düz küp/döndürülmüş kalas üstüne dinamik Box/Sphere düşür → önceki gibi. ★ SİNSİ: köşeleri nesne uzayında
   ZATEN döndürülmüş (dönüşümü kimlik) bir mesh'in kutusu artık eksen hizalı ve daha BÜYÜK — çarpışma "biraz erken" olur, hata
   gibi görünmez. Görürsen manual fit ya da Mesh şekli.
10. **Eski RTP:** değişiklikten önce kaydedilmiş proje → `get_body` rest sınırını veriyor; eski eğik kutu SESSİZCE sürüyorsa
    `collider_fit_rev` kapısı işlemedi.

## ★ Nöbetçi: dekora sürtünce kilitlenme + yakın mesafede ateş kesme (2026-12-12 14:13 Player sonrası, Claude) — `GameNpc.cpp`, `GameCombat.cpp`

> 14:13 Player ölçümü (IPC girdisi artık konsol kapalı açılışta çalışıyor): **PASS** konsol kapalı, `suspended:false`;
> doğu robotu dikdörtgeni dolaşıyor (x 12,95–15,41, z 2,83–4,72), spawn'da görmüyor; oyuncu 7,3 m'de Alert →
> yaklaşma → 6,2–5 m'de 5 atış 5 isabet (can 100→60), Fire klibi. **FAIL 1:** 1. robot (1,64; −7,0)'da kilitli:
> köşede batıya dönerken gövde merkezi 0,3 m kayıp kasaya (x 0,74–1,14, z −7,7…−7,4) değdi; yerinde dönüş
> sondajlanmıyor, sonra HER yön engelli. Düzeltme `moveAgent`: başlangıçta zaten değilen gövde "sıyrılabilir" —
> başlangıç boşluğu (r/16 adımla) ölçülür, adım ondan (en fazla r/2'den) yakına giremez; uzaklaşmak serbest.
> Öngörü bu konumda: boşluk 0,386 m, dört yön de serbest. **FAIL 2:** oyuncu 3,1 m ve 1,8 m'deyken robot görüyor ama
> ATEŞ ETMİYOR — hizalama namludan ölçülüyordu (namlu 0,42 m yanda → 1,8 m'de 13° > 8° koni). Düzeltme
> `GameCombat.cpp`: hizalama gövdeden (ayak), atış ışını namludan. `/Zs` PASS ikisi de.

1. 1. robot 20 s: L-döngüde dolaşıyor, (1,6; −7,0) civarında KİLİTLENMİYOR, sola x≈−1,6'ya gidiyor.
2. Doğu odası: oyuncu robota 2 m'ye kadar yaklaşsa da ateş sürüyor (`shots` artıyor).
3. ★ SİNSİ: robot dekora sürtünürken gövdesi/kolu biraz içine girebilir (en çok yarıçapın yarısı, ~0,26 m) — görsel
   kırpma, hata değil. İçinden GEÇİYORSA sınır tutmuyor.
4. Uzak mesafe hâlâ aynı: 5–6,5 m'de ateş, 7,3 m'de algılama.

## ★ Player konsolu oyunu kilitlemiyor + Alt ile serbest fare (2026-12-12, Claude) — Player (+Studio: 1 başlık)

> Kullanıcı: Player açılınca kontrol paneli hep açık; kapatınca fare oyuna kilitleniyor, geri almak için Esc ile
> duraklatmak gerekiyor. Ölçüm: `--project` ile açılışta bile `player.operator console.status` = `{open:true,
> page:games}` ve kontrolcü `suspended:true, ticks:0` → IPC `game.input_inject` oyuncuyu yürütemiyordu.
> Kök: `PlayerOperatorWidgets.h Console::open = true` (masaüstü varsayılanı) + konsol açıkken kontrolcü askıya.
> Değişen: konsol varsayılan KAPALI, proje verilmeden açılınca kütüphane sayfasında açılır (`PlayerMain.cpp`);
> kütüphaneden seçilen oyun yüklenince konsol kapanır (`PlayerOperator.cpp library.open`); konsol açıkken
> kontrolcü askıya ALINMAZ (yerel girdi zaten konsolda kalıyor, IPC girdisi işler); **Alt basılı = fare serbest**,
> bırakınca geri yakalanır, odak kaybında (Alt+Tab) sıfırlanır. `/Zs` PASS (PlayerMain Player; PlayerOperator +
> PlayerOperatorUI Studio+Player). `PlayerOperatorWidgets.h` 9 Player UI dosyasını yeniden derletir.

1. `RayTrophiPlayer.exe --project ...Son_Sinyal.rtp` → konsol KAPALI, oyun hemen oynanır. Açıksa eski exe.
2. Argümansız açılış → kütüphane (games) sayfası açık; bir oyun seç → yüklenince konsol KAPANIR.
3. Oyunda Alt'ı basılı tut → imleç görünür, bakış durur, oyun DURAKLAMAZ (`game.state current=playing`);
   bırak → fare yeniden kilitlenir. Esc hâlâ duraklatma menüsünü açar.
4. F2 ile konsolu aç → oyun arkada akar, WASD/fare oyuncuyu OYNATMAZ; IPC `game.input_inject move=[0,1]` oyuncuyu
   YÜRÜTÜR (`ticks` artıyor, `suspended:false`).
5. ★ SİNSİ: konsol açıkken robotlar oyuncuyu vurmaya devam eder (oyun artık konsolla donmuyor). Konsolun oyunu
   dondurması isteniyorsa bu ayrı bir "duraklat" kararı — Esc menüsü bunu yapıyor.
6. Sonra R-07 listesi: doğu odasına gir → Alert → yaklaşma → Aim/Fire.

## ★ NavGrid robotları YANLIŞ ODAYA çekiyordu (2026-12-12 13:57 Player sonrası, Claude) — yalnız `GameNpc.cpp`

> 13:57 Player: **PASS** iki robot da yürüyor (ayak izi düzeltmesi tuttu). **FAIL** 1. robot sağ koridorda z −8,9↔−6,6
> gidip geliyor, sol ayağı ve arka ucu atlıyor; doğu robotu x 16,87'de doğu duvarına dayanmış, oradan oyuncuyu
> doğduğu yerde 7,6 m'den görüp kovalıyor ama kıpırdayamıyor. Kök `GameNavigation.cpp bake`: 1 m hücre, yukarıdan TEK
> ışın (kapalı mekânda TAVANA çarpar), engel = her mesh'in bütün dünya AABB'si, +1 hücre tampon → iki oda da
> neredeyse tamamen yürünemez (672'de 58). `findPath` başlangıç/hedefi en yakın açık hücreye yapıştırıp robotu
> tünel ağzına / doğu koridoruna çekiyordu. Düzeltme (`GameNpc.cpp`): ızgara hem ajanın yerini hem hedefi
> yürünebilir görmüyorsa yol KULLANILMAZ, doğrudan yönelme + ayak izi sondajı. `/Zs` PASS.
> NavGrid'in kendisi (tavan, AABB, kaba hücre) AYRI İŞ — dokunulmadı.

1. Player 15 s: 1. robot L-döngüyü tamamlıyor — x −1,6'ya kadar sola gidiyor, z −9,8'e kadar geri iniyor;
   `waypoint_index` 0→1→2→3→0 sırayla. Doğu robotu x 12,8–15,55 / z 2,72–4,85 dikdörtgeninde, x 16'yı GEÇMİYOR.
2. Doğuda spawn'da robot oyuncuyu GÖRMÜYOR (`has_target_sight=false`; köşe 15,55 → spawn ≥ 8,8 m > 7,5).
3. Oyna: doğu odasına girince robot Alert → yaklaşıyor → ~4–6,5 m'de Aim + Fire (namlu sağ önde), isabet canı düşürür.
   ★ IPC ile oyuncu yürütülemiyor: Player penceresi odakta değilse kontrolcü `suspended:true, ticks:0`.
4. ★ SİNSİ: chase'te robot oyuncuya doğrudan yöneldiği için aradaki duvara dayanıp beklerse bu NavGrid eksikliği,
   bu partinin hatası değil.

## ★ Ayak izi 2. tur: sondaj AYAĞA bağlandı (2026-12-12 13:48 Player sonrası, Claude) — yalnız `GameNpc.cpp`

> 13:48 Player ölçümü: **PASS** Fire→Alert dönüşü (0,3 s sonra `anim.status` 8_Alert), ölüm Shutdown 1,2 s'de
> SABİT, namlu gövdenin sağ önünde y 0,66. **FAIL** robotlar hâlâ yerinde: Jolt Box çarpıştırıcısı y −0,25…1,5
> (mesh tabanı −0,02) → kutunun tabanına +0,10 m hâlâ zemin içinde (`ss_floor` + adsız gövde). Düzeltme: sondaj
> sütunu `max(lo.y, pos.y)` (ayak) + 0,10 m. Aynı Player'da öngörü: ayağa bağlı küreler iki robotta da 0 temas,
> kutuya bağlı olan `ss_floor`'a değiyor. `/Zs` PASS. Not: NavGrid 1 m hücreli, iki odada da neredeyse tümü
> yürünemez (672'de 58) → NPC'ler doğrudan yönlendirmeyle gidiyor (path=0); ayrı konu, dokunulmadı.

1. Player 10 s: iki robotun konumu değişiyor, `waypoint_index` her saniye ATLAMIYOR. Atlıyorsa kalan engel
   `physics.overlap_sphere` ile gövde merkezinde, y 0,6–0,97, r 0,514'te ölç.
2. Sonra aşağıdaki "Nöbetçiler Player'da YERİNDE SAYIYORDU" listesinin 2–6. maddeleri.

## ★ Nöbetçiler Player'da YERİNDE SAYIYORDU — ayak izi zemine değiyordu (2026-12-12 akşam, Claude) — aynı derlemede

> Kullanıcı: 1. robot dar alanda, geç fark ediyor; 2. robot hiç yürümedi, yakınında algıladı ama ateş etmedi.
> Player'da ölçüldü: iki robot da 10 s boyunca SABİT, `waypoint_index` her saniye atlıyor. Kök `GameNpc.cpp
> moveAgent`: en alt sondaj küresi gövde tabanının 1,5 cm üstündeydi; R-07 paletleri zemine 1,9 cm gömülü →
> her adım `ss_floor`/adsız gövdeye değdi, hareket reddedildi, devriye noktası atlandı (ateş etmemesi de bundan:
> dönemeyen robot nişana hizalanmıyor). Studio Playtest'te kinematik gövde yok → orada yürüyor (ve duvardan
> geçiyor). Düzeltme: alt küre `kFootprintStepClearance = 0,10 m` yukarıda; yarıçap dünya AABB'sinden değil
> mesh'in kendi yatay yarı-genişliğinden (dönünce 0,51 → 0,84 m şişmiyor). `/Zs` PASS.
> Sahne (`author_r07_tuning.py`, yedek `Son_Sinyal.rtp.pre_tuning_20261212_134150.bak`): 1. robot devriyesi
> L-döngü (1,8;−9,8)→(1,8;−6,7)→(−1,6;−6,7)→geri — eski çizgi duvar/dekora 0,5 m'den yakındı, R-07 sığmıyordu;
> görüş 3,65→7 m, menzil 3,34→6, durma 4,35→3,5. Doğu: görüş 5,4→7,5, menzil 5,3→6,5, durma 5,98→4
> (★ durma > menzil idi: kovalayan robot menzil dışında durup hiç ateş etmezdi). Yollar Player'ın gerçek
> çarpıştırıcılarına karşı yeni sondajla tarandı: ikisinde de engel 0.

1. **Player'da yürüyorlar:** Son Sinyal aç, 10 s → iki robotun konumu değişiyor, `game.npc status` `path_length`>0,
   `waypoint_index` sırayla ilerliyor (her saniye atlamıyor). Hâlâ sabitse derleme `GameNpc.cpp`'yi almadı.
2. **1. robot döngüsü:** sağ koridor boyunca tünel çıkışına kadar gelip sola dönüyor; duvara girmiyor.
3. **Algılama + ateş:** tünelden çık → robot ~7 m'de Alert, yaklaşır, ~3,5–6 m'de Aim + Fire. Ateş etmiyorsa
   `game.combat status` `occluded_by`'a bak: namlu 0,68 m'de, alçak dekor görüşü kesebilir.
4. **★ SİNSİ:** robot yürüyor ama köşelerde kısa süre takılıp sonraki noktaya "zıplıyorsa" sondaj bir dekora
   değiyordur — bu sessizce makul görünür. `waypoint_index` sırası atlıyorsa (0→2) o noktanın etrafını ölç.
5. Codex testleri: `check_facing.py` ss_sentry sınırı yeni döngüye göre güncellendi (z −10,6…−6,0, |x|<2,3).
   `author_patina.py` yeniden çalışırsa eski değerleri yazar → ardından `author_r07_tuning.py`.
6. Bilinen açık: Studio Playtest'te nöbetçi kinematik gövdesi yok → ayak izi denetlenmiyor, robot duvardan geçebilir.


## ★ R-07 canlı test sonucu + iki animasyon düzeltmesi (2026-12-12 öğleden sonra, Claude) — yalnız 2 .cpp

> 13:23 derlemesiyle Studio Playtest'te ölçüldü (viewport.capture açık):
> **PASS** açılışta `problems` yok; iki nöbetçi `character` 8/9, 7 poz, `muzzle_xz` okunuyor · devriyede `8_Patrol`
> oynuyor, robot yürüyor · `set_state chase` → `8_Alert` · `fire_now` → `8_Fire` baştan, namlu gövdenin yanında
> (y 0,66) · ölüm → durum `pose: dead, clip: 8_Shutdown`.
> **FAIL (düzeltildi, derlenmedi):** Fire'dan sonra oynatıcı Fire'da TAKILI kaldı, durum alanı Alert/Shutdown dediği
> hâlde (★ panelin yalan söylemesi sınıfı). İki kök:
> 1. `AnimationController::getCurrentClipName` geçiş sırasında ESKİ klibi döndürür → `tickNpcAnimations` her karede
>    `play` çağırıp blend'i sıfırlıyordu. `GameNpc.cpp`: blend son istenen klibe gidiyorsa "çalıyor" sayılır.
> 2. `AnimationController::setLoop` BOŞ GÖVDELİYDİ → `anim.set_loop`/`setAnimLoop` hiçbir şey yapmıyordu, içe aktarılan
>    her klip döngüdeydi (Shutdown tekrar tekrar oynardı). `AnimationController.cpp`: geçiş hedefinin (yoksa mevcut
>    klibin) bayrağını yazar. `/Zs` PASS Studio+Player.

1. **Fire sonrası dönüş:** Playtest → `game.npc set_state chase` → `game.combat fire_now` → 0,5 s sonra
   `anim.status character=8` `clip=8_Alert`. Hâlâ `8_Fire` ise düzeltme 1 derlenmedi.
2. **Ölüm tek seferlik:** `game.components damage ss_sentry 1000` → 2 s sonra `anim.status` `clip=8_Shutdown`,
   `time` ≈ 1,2 s'de SABİT (artıp başa dönmüyor). Başa dönüyorsa düzeltme 2 derlenmedi.
3. **★ SİNSİ yan etki:** `setLoop` artık GERÇEK. Daha önce `anim.set_loop false` çağıran bir betik/test sessizce
   döngüde kalıyordu; şimdi klip son karede durur. Başka bir karakter beklenmedik şekilde "donarsa" önce o klibe
   `set_loop false` yazan bir şey var mı bak — bu hata değil, eski yalanın sona ermesi.
4. Panel (insan): Entity Inspector → ss_sentry → NPC Agent'ta bir değer değiştir + Apply → `game.components`
   çıktısında `weapon` ve `animations` duruyor. Aşağıdaki listenin 7. maddesi.


## ★ R-07 robot: NPC durum→iskelet klibi + namlu ofseti (2026-12-12, Claude) — ARTIMLI derleme (≈25 .cpp)

> **⚠ Yaygın struct düzeni değişti:** `Game::NpcAgentComponent` (+`character`, +`animations`) — `GameComponents.h`
> üzerinden ~25 dosya. Artımlı derleme eski `.obj` bırakırsa NPC'li sahnede erişim ihlali = eski obj, kod hatası değil.
> Değişen: `Game/GameNpc.{h,cpp}`, `Game/GameCombat.{h,cpp}` (`npcWeaponPhase`, `weapon.muzzle_xz`),
> `UI/EntityInspectorPanel.cpp` (NPC kartı artık `weapon` vb. alanları SİLMİYOR + "Skeletal Animation" bölümü).
> `/Zs` PASS Studio+Player. Sahne UYGULANDI: `Son_Sinyal.rtp` iki nöbetçi = R-07 (`son_sinyal/author_r07_scene.py`,
> yedek `.pre_r07_20261212_124242/`). **Eski exe bu RTP'de `unknown_npc_weapon_field: muzzle_xz` der ve nöbetçiler
> silahsız kalır — derlemeden önce Son Sinyal'i Studio'da açıp KAYDETME.** Player paketine (`dist/...`) henüz kopyalanmadı.

1. **Açılış temiz (bağımsız, hızlı):** Studio'da Son_Sinyal aç → logda `[GameDesign] problems` YOK; `game.npc status`
   (ya da `game.components`) `ss_sentry.npc_agent.character` = `8`, `animations` 7 poz. Bozuksa: parse reddi → hata kodu
   `invalid_npc_animation_*` / `invalid_npc_weapon_muzzle_xz` logda.
2. **Model doğru yerde:** iki robot zeminde, paletler yere basıyor, ön nöbetçi (1,4; 0; -10,2), doğu (12,2; 0; 3,95).
3. **Devriye klibi:** Player'da oyna; nöbetçi yürürken tekerlekler dönüyor, kafa tarıyor; durum `agents.<id>.animation`
   = `{pose: patrol, clip: 8_Patrol, error: ""}`. `error` doluysa: `playAnimClip` reddetti (metin nedeni söyler).
   ★Studio arka plandaysa iskelet animasyonu İLERLEMEZ — IPC testinde `viewport.capture enabled=true`.
4. **Tespit → nişan → ateş:** oyuncu görüş alanına girince Alert (gözler KIRMIZI, pençe kalkar), hizalanınca Aim
   (silah düz), her atışta namlu geri teper (Fire 0,3 s, her yeni atış klibi başa sarar). Gözler kırmızıya dönmüyorsa
   klip değişmiyor → `animation.pose` alanına bak.
5. **Namlu efekti namludan çıkıyor:** alev/kıvılcım robotun SOL kolundaki namlu ucunda (gövde merkezinin 0,42 m yanı,
   0,68 m yükseklik). Gövde ortasında 1,35 m'de çıkıyorsa eski exe (`muzzle_xz` okunmuyor).
6. **Ölüm:** 3 isabet → Shutdown (gözler söner, kafa/kollar düşer, son karede KALIR) + fizik devrilmesi. Klip baştan
   tekrar tekrar oynuyorsa tek-seferlik tutma (`loop:false`) çalışmıyor.
7. **Panel paritesi:** Entity Inspector → ss_sentry → NPC Agent kartında bir değer değiştir + uygula → `weapon` ve
   `animations` KORUNMALI (eski kart ikisini de siliyordu). "Skeletal Animation" bölümünde karakter + 8 poz seçici.
   Bilinen boşluk: `blend_s`/`hold_s`/`loop` yalnız script/RTP'den düzenlenir.
8. **★ SİNSİ:** robot yerinde dönüyor ama hafif kayıyor/yanlış eksende dönüyorsa: dönme ekseni mesh'in ayak
   merkezidir (sınır kutusu ortası, gövdenin ~0,2 m önü) — beklenen, hata değil. Asıl hata işareti: robot yürürken
   tekerlekler dönmüyor ama durum `patrol` — o zaman klip oynuyor ama poz yazılmıyor (Studio arka plan kuralı, #3).

## ★ Raster instance tamponu: uçuştaki kare bitmeden yazılmıyor (2026-12-11, Claude) — yalnız `VulkanBackend_Raster.cpp`

> Arkadaşın AMD iGPU'sunda (~18 fps, GPU darboğazı) ileri/yana yürürken kollar gerilmiş topak üçgenler; 60 fps'te ve
> dururken yok, TAA'dan bağımsız. Aday kök: global instance tamponu TEK kopya, kalıcı eşlenmiş; `beginFrame` yalnız iki
> kare önceki yuvayı bekliyor, hemen önceki kare hâlâ çizerken kameraya bağlı view-model matrisi memcpy ile eziliyordu.
> Düzeltme: `uploadRasterInstanceBuffer` (global yol), `writeRasterInstanceTransformsToGlobal` ve cull sınırı yazımından
> önce `drainInteractiveViewportInFlight()` — yalnız bitmemiş kare varken bekler. Halka (tampon başına kopya) SEÇİLMEDİ:
> tutamak değişince `RasterGpuCull::record` her karede `waitIdle` + descriptor yazımı yapardı. `/Zs` PASS. RTX 3060'ta
> hata ÜRETİLEMEDİ (18 Hz kısıtta bile GPU erken bitiriyor) → asıl doğrulama arkadaşın makinesi.

1. **Masaüstü maliyeti yok:** Player sürekli kipte `player.display` → `frame_cost_ms` önceki ölçümle aynı (~12 ms /
   57 fps), `viewport.frame_timings` `resource_drains` kare sayısıyla birlikte ARTMAMALI. Artıyorsa: GPU her karede
   gerçekten geride → hızlı GPU'da beklenmez, başka bir yolu ölç.
2. **iGPU (arkadaş):** 18 fps sahnede ileri+yana yürü → kollar temiz. Hâlâ topaksa kök bu DEĞİL; sıradaki aday deri
   (skinning) ön bariyerinin `VERTEX_SHADER` aşamasını kapsamaması (`RasterSkinningBatch.h:223`).
3. **★ SİNSİ:** iGPU fps'i birkaç yüzde düşebilir (CPU kaydı artık önceki kareyle örtüşmüyor). Hata gidip fps hafifçe
   düşerse beklenen bedel bu; "yavaşladı" diye geri alma.


## ★ Duraklatma menüsü: tam ekran / çıkış (2026-12-11, Claude) — ARTIMLI derleme (yeni başlık yalnız 2 .cpp'de)

> Çekirdek genel: `hud.button` olay türü, `host.fullscreen` {mode on|off|toggle} ve `host.quit` kural aksiyonları
> (`GameModule.cpp`, yeni `Game/GameHostRequests.h`); Player her tur kuyruğu boşaltır (`PlayerMain.cpp`). Studio
> boşaltmaz (kuyruk 8 ile sınırlı). `/Zs` PASS. Sahne tarafı YAZILDI UYGULANMADI: `son_sinyal/author_pause_menu.py`
> (eski exe `hud.button` kuralını reddeder — derlemeden ÖNCE uygulama).

1. **Derlemeden sonra sahneye uygula:** `python -B author_pause_menu.py Son_Sinyal.rtp`; Player açılışında game_design
   hatası yok (`game.state` configured=true). Bozuksa: buton alanı ya da kural şeması reddedildi → log `[GameModule]`.
2. **Butonlar yalnız duraklatınca görünür:** Esc → "Tam ekran aç / kapat" ve "Oyundan çık"; oynarken görünmez.
3. **Tam ekran butonu:** pencere ↔ tam ekran geçer; `player.display` fullscreen değişir. Bozuksa ve tık hiç olay
   üretmiyorsa: duraklatmada fare yakalı kalıyor (`character_mouse_suppressed`) ya da HUD tıklaması dondurulmuş karede
   işlenmiyor.
4. **Çıkış butonu:** Player kapanır, `StartupCrashStack.txt`'e YENİ kayıt düşmez.
5. **★ SİNSİ:** Studio Playtest'te aynı butonlar HİÇBİR şey yapmaz (bilerek) — "çalışmıyor" diye rapor edilirse bu.

**Canlı (21:20 exe, IPC `game.post_event`):** 1 ✔ (sahneye uygulandı), 3 ✔ (False→True→False), 4 ✔ kapanıyor AMA
çıkışta çöküyordu — ÖNCEDEN de her Player çıkışında (20:01, 20:41 aynı yığın): viewer cihazı yıktıktan sonra
`~SceneData` Vulkan sim backend'ini ölü cihazla yıkıyordu. **Düzeltme YAZILDI derlenmedi:**
`RuntimeSceneViewer::releaseBackend` cihazdan önce `simulation_world.compute().setBackend(nullptr)` (Studio'nun
backend reset kuralı), `/Zs` PASS. Kontrol: Esc → Oyundan çık → `StartupCrashStack.txt`'e yeni kayıt YOK, çıkış kodu 0.
2 (gerçek fare tıklaması) elle bakılacak.
**21:40 derlemesi:** çıkış düzeltmesi CANLI ✔ — iki kapanışta çıkış kodu 0, yeni çökme kaydı yok.

## ⚠ Ayrı açık hata (2026-12-11 ölçüm sırasında): TAA KAPALI + `viewport.capture` → Player çöküyor
`player.operator render.configure {taa:false}` sonrası ve TAA kapalı açılışta ilk `viewport.get_screenshot`'ta iki kez
çöktü (21:14 ve ~21:20; yığın yazılmadı). TAA açıkken aynı çekim sorunsuz. Oyunda capture yoksa etkisi belirsiz;
mobile_low_power katmanı TAA'yı varsayılan KAPATIR → iGPU'da ayrıca bak.


## ★ Son Sinyal maliyet partisi (2026-12-11, Claude) — yalnız .cpp, ARTIMLI derleme yeter

> Ölçüm (Player, Son Sinyal, `continuous=true`, 57 kare/s): GPU 3,0–3,6 ms, CPU kayıt 0,3 ms — bütçenin çok altında.
> Tek belirgin israf: oynarken `player.advance.simulation_tick` 0,94 ms/kare, ~0,7 ms'i hiçbir bölüme düşmüyordu.
> Değişen: `RuntimeFrameStep.cpp`, `RuntimeSimulationClock.cpp` (perf bölümleri), `Renderer.cpp` (rigid düğüm
> animasyonu önbelleği), `VulkanViewportBackend.cpp` + `MaterialPreviewRtShadow.cpp` (GPU aşama etiketi). Hepsi `/Zs` PASS
> (Studio+Player), canlı koşulmadı.

**Canlı sonuç (Player 20:44 derlemesi, 2026-12-11, ajan):** 1 ✔ (`main_pass` 3,03 ms, `screen_gi_trace`/`rt_shadow` ~0 ve
koşmadı); 2 ✔ (tick 0,94→0,53 ms, hepsi bölümlere düşüyor: animasyon 0,22, timeline 0,21); 3 ✔ (`anim.rigid_node_walk`
0,008 ms); 4 ⏳ (bu sahnede rigid animasyonlu prop yok, ayrı sahnede gözle); 5 ✔ kısmen (`check_live --player --loop`
PASS; tam koşu "impact chips activated" zaman aşımı — eski sahnede de aynı, test yoklama yarışı).
★ Not: `--project` ile açılan Player operatör konsolunu AÇIK başlatıyor → kontrolcü `suspended`, testler "Player is
paused" der; `player.operator console.close`.

1. **GPU aşama dökümü doğru (bağımsız, hızlı):** Player'da `viewport.frame_timings` — RT gölge kapalıyken `main_pass`
   artık ~2 ms (önce 0,000), `screen_gi_trace` ~0 ve `frames_ran=0`. Bozuksa: `markRasterStage` sırası başka bir
   dalda geri gidiyor (alet kendini kapatır → BÜTÜN aşamalar kaybolur; `available=false` görürsün).
2. **Yeni perf bölümleri görünüyor:** oynarken `perf.list`'te `runtime.step.character_controller`,
   `runtime.step.animation`, `anim.rigid_node_walk`, `runtime.clock.game_tick`, `runtime.clock.module_live_tick`,
   `runtime.clock.domain_scheduler`, `runtime.step.foliage_wind`. Bunlar ~0,7 ms'lik açığı paylaşmalı.
   Bozuksa: `simulation_tick` − çocuklar hâlâ büyük → ölçülmeyen başka bir yol var.
3. **`anim.rigid_node_walk` ucuz:** Son Sinyal'de rigid animasyonlu grup yok → bölüm ~0,00x ms olmalı (önceden kare
   başına ~4 bin string map eklemesi). Bozuksa (hâlâ >0,1 ms): grup listesi her kare kirli → `animation_groups_dirty`
   birisi tarafından her kare set ediliyor.
4. **★ EN SİNSİ — rigid düğüm animasyonu hâlâ oynuyor:** düğüm-TRS animasyonlu (iskeletsiz) bir prop içeren sahnede
   (ör. glTF'den dönen küp/kapı) prop yine hareket etmeli. Bozuksa sessizdir: prop donuk durur, hata yok. Sebep:
   önbellek imzası (klip işaretçisi + kanal sayıları) kanal ekleme/silmeyi kaçırdı ya da grup listesi ilk karede kirli
   değilken eşleşme yok sayıldı.
5. **Oynanış aynı:** Son Sinyal'de FPS kolu idle/fire/reload animasyonları, nöbetçi robotlar, kapılar eskisi gibi.


## ★ Oyun döngüsü + QA partisi G1–G5 (2026-12-11) — Studio + Player TAM derleme

> Not: `OYUN_DONGUSU_QA_PARTISI.md`. Beş alt ajan yazdı, her .cpp `/Zs` PASS (Studio+Player), `gen_ipc_descriptors`
> + `audit_ipc_capabilities` OK, hiçbiri CANLI koşulmadı.
> **★ TAM derleme şart (artımlı eski .obj bırakır, erişim ihlali kod hatası sanılır):** yaygın başlıklar değişti —
> `PlayerCharacterController.h` (`ViewModelConfig` + `character`, `animations`; sınıfa `ViewModelAnimator` üyesi,
> `setYawPitch`), `GameRulesV2.h` (`RuleV2` + `rejected_count`, `last_rejected_reason`), `GameFlow.h`
> (`TraceFrame::rejected`), `GameHazards.h`. 15 yeni .cpp iki vcxproj + `player_sources.cmake`'te.

Sıra: bağımsız ve hızlı olan önce. Testler **boş sahnede** (kullanıcı sahnesi açıkken koşma).

**Canlı sonuç (Studio 10:50 / Player 10:42, 2026-12-11, ajan):** madde 1 ✔ (dört modül kayıtlı); 3 ✔ (test betiği
düzeltildi: hareket `replace` olmadan kuyrukta bekliyordu); 4 ✔; 5 ✔ (beş red sebebi); 6 ✔ (14 ara nokta, en çok
0,0295 m, 6,76 m yürüyüş); 8 Studio ✔ (`check_live.py` tümü + `--loop`; betikte `alive_count` artık `particle.stats`'tan).
**7 ✔ (ölçümle):** klip zamanı gerçekten ilerliyor (0,48→0,96 s, döngü), draw/fire/reload→idle gerçek kliplerle.
★ Ders: arka plandaki Studio Solid görüntü alanı dalını erteler (`ViewportGpuWorkPolicy.h`) ve iskelet animasyonu O
dalda ilerler → test `viewport.capture` açmadan animatörün zamanlayıcı yedeğiyle "geçiyordu", kol donuktu. Test artık
capture açıyor ve zamanı ölçüyor. Oyunda sorun yok: Player'da animasyon odak kapısız, Studio önde çalışıyor.
Kalan tek FAIL "missing clip reported" → `ViewModelAnimator.cpp` düzeltmesi **ARTIMLI derleme** bekliyor.
**Player ✔:** `game.state restart` sahneyi 1,1 s'de yeniden yükledi; `check_live.py --player` ve `--player --loop` PASS.
Madde 2 ✔ (kullanıcı): eski balon oyunu sorunsuz, Esc o oyuna özel tam ekrandan çıkıyor.


1. **Açılış:** Studio + Player açılıyor, `game.modules` listesinde `game.objectives` ve `game.state` var.
   Bozuksa: kayıt satırı/`registry()` çakışması — log'da `[GameModule]` satırı arayın.
2. **Eski oyunlar değişmedi (en sinsi risk):** Gizli Resimler/balon Player'da Esc eskisi gibi çalışıyor, oyun
   duraklamıyor. `game_state` bölümü olmayan projede modül pasif olmalı. Bozuksa: G2 Esc yönlendirmesi
   (`gameStateRoutePauseKey`) yapılandırma kontrolünü atlıyor.
3. **`python scripts/test/rt_game_objectives_ipc.py`** → PASS (zincir, ilerleme, kontrol noktası, yeniden doğma).
   Bozuksa: yeniden doğma spawn'a gidiyorsa GameCombat kancası; hedef açılmıyorsa `after` çözümü.
4. **`python scripts/test/rt_game_state_ipc.py`** → PASS (duraklatma donduruyor, devam, kazan/kaybet olayları).
   Bozuksa: duraklatmada oyuncu kayıyorsa `gameplayFrozen()` kapısı bir tick yolunu kaçırıyor.
5. **`python scripts/test/rt_game_debug_ipc.py`** → PASS (`cooldown`, `once_used`, `condition_failed:…` izde;
   tehlike düzenleyici geri al/yinele). `action_failed` adımı canlıda hiç denenmedi.
6. **`python scripts/test/rt_game_input_record_ipc.py`** → PASS, `max_position_error_m` < 0,25 m.
   ★ Sessizce makul görünen sonuç: hata 0,00 m ise oynatma hiç girdi basmamış olabilir — raporda `checked > 0`
   ve oyuncunun gerçekten yürüdüğünü (kayıt başı/sonu konum farkı > 1 m) kontrol et.
7. **Animasyonlu view-model:** `python scripts/test/rt_view_model_anim_ipc.py` (varsayılan M4A1 GLB). Durum
   ateş→idle, doldur→idle geçmeli. Sonra GÖZLE: kol+silah görünüyor mu, ölçek/yön (Sketchfab kökü +90° X, cm
   ölçek) — `offset`/`rotation_deg`/`depth_scale` panelden ayarlanacak. Görünmüyorsa: `view_model.object`
   mesh düğüm adlarıyla eşleşmiyor (`object_` öneki).
8. **Son Sinyal (yeniden üretildi):** Studio'da aç → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py`
   (eski aşamalar) → sonra `--loop` (hedef zinciri, kontrol noktasında doğma, duraklat/devam, kazan ekranı).
   Player'da `--player` ve `--player --loop`. Oyna: sol üstte hedef metni, Esc duraklatma ekranı, röleye
   ulaşınca "SİNYAL GERİ GELDİ", R yeniden başlat (yalnız Player).
9. **Studio panelleri gözle:** Game Design → Objectives, Game State, Hazards kartları + View-model animasyon
   satırları; Game Debug penceresi (olay akışı, reddedilen kurallar), görüntü alanı katmanı (tehlike kutusu,
   kapı, NPC konisi). `npcs` ve `nav` katmanı birlikte açıkken koni iki kez çizilir (bilinen).

**Bilinen boşluklar (sonraki parti):** `visible_expr` string karşılaştırmıyor (Son Sinyal sayısal ayna
değişken kullanıyor); toast widget'ı yok; kapı dışında genel etkileşim olayı yok (röle tetik bölgesi);
duraklatmada ses/yaprak rüzgârı sürüyor; Player'da `reset_modules` sağlık/kural durumunu geri yüklemiyor
(`reload_scene` tam yeniden başlatma).


## Jolt 5.7.0 balon kabulü — Windows Player, 2026-12-11

**Windows Player x64 Release 09:36:49 — Oval oyuncaklı Gizli Resimler ve Workshop PASS.**

- `rt_body_proxy_ipc.py --player --run` iki sahnede de 6/6 geçti. Yürüyüşte ovalde 2,48 m, Workshop'ta 2,30 m hareket ve 1/2 fiziksel itme kaydedildi. Hızlı kol iki sahnede de bir fizik patlatması üretti. Yavaş kol 2/3 fizik teması üretti ve balonlar şişik kaldı. Yeniden belirmede yer değiştirme iki sahnede de 0,00 m. Kabul eşikleri değişmedi.
- `rt_balloon_body_ipc.py --run --exercise-disposable` ve `rt_balloon_motion_ipc.py` iki sahnede geçti. İki elle taşıma/bırakma, tek elle dokunma, takip kaybı ve oda sınırları doğrulandı. Önceki oval oynanış koşusunda patlatılan balon 3,47 saniyede geri geldi. Park'ta sekiz Jolt gövdesiyle hareket ve oda teması doğrulandı.
- `rt_balloon_jolt_motion_ipc.py --exercise-disposable` iki sahnede geçti. Ovalde 25 oda teması ve 0,556 ms tepe fizik adımı, Workshop'ta 13 oda teması ve 0,382 ms ölçüldü. Workshop'un yedi boya yüzeyiyle açılan düzeni ön düzlem üretmiyor. `--expect-front-barrier` özgün zemin ve üç duvar boya yüzeyi bırakılarak, sahne kaydedilmeden çalıştırıldı ve geçti. Ardından Workshop diskten geri açıldı.

> **Durum:** DERLEME BEKLİYOR — 2026-12-10: **Görünürlük senkronu (`ri.mask`) + Yumuşak kapı + HUD sağlık gradyanı/kan sıçraması + `camera.lens_weather` + Genel Aim DoF + Medkit** TAM derlemede (`audit_ipc`, `gen_ipc_descriptors --check`, `audit_player_includes` 786/786 PASS).

## ★ Genel motor özellikleri ve Son Sinyal takip düzeltmeleri (2026-12-10)

⚠ **TAM derleme** (Studio + Player x64 Release): `HudCanvas.h` ve `PlayerCharacterController.h` değişti. Shader YOK.
Yeni dosyalar: `Core/AimDof.{h,cpp}` (`RayTrophiStudio` + `RayTrophiPlayer` vcxproj + Android `player_sources.cmake` güncel).

Kontrol sırası:
1. **Derleme hatası yok mu** (Studio + Player x64 Release).
2. **Son Sinyal canlı kabul (Studio + Player):**
   - Studio'da `RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal.rtp` aç (Playtest kapalı) → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py`
   - Playerda `Son_Sinyal.rtp` aç → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py --player`
   - Doğrulananlar:
     - `ss_chip_*` parçaları 3 s sonra, `ss_keycard` ve `ss_medkit` alındığı anda görünürlükten tamamen kalkmalı (`TriangleMesh::visible` -> `RasterInstance::mask`).
     - `ss_medkit` yeşil haçlı sağlık çantası olarak ayrışmalı; alınınca `+35` can verip kaybolmalı.
     - `ss_door` kilit açılınca/tetiklenince `0.45 s` smoothstep ile yumuşak dönerek açılıp kapanmalı (`open_progress`).
     - Can azaldıkça `ss_health_bar` yeşilden sarıya ve kırmızıya dönmeli; her `entity.damaged` olayında tam ekran kırmızı vignette + kan sıçraması (`assets/ui/damage_splatter.png`) kısa flash yapmalı.
     - Sağ tık nişan (ADS) alındığında `character_controller.aim.dof` raycast odakla kamera DoF'unu açmalı, bırakılınca temiz kapanmalı (`aim.dof_active`).
     - `camera.lens_weather` kural aksiyonu (`game.core`) ve Player `camera.*_lens_weather` IPC izinleri çalışmalı.

> **Durum:** DERLEME BEKLİYOR — 2026-12-10: **R ucuz yol + O8 (çatışma, kural/anahtarlı kapı, tehlike bölgesi) + `GamePools` Player düzeltmesi** tek TAM derlemede birleştirildi (`audit_ipc`, `gen_ipc_descriptors --check`, `audit_player_includes` 785/785 PASS).

## ★ R (ucuz yol) + O8 (NPC silahı, ölüm/yeniden doğma, anahtarlı kapı, tehlike bölgesi) + Havuz düzeltmesi (2026-12-10)

⚠ **TAM derleme** (Studio + Player x64 Release): `RigidBodySystem.h`, `RuntimeSceneViewer.h`, `PlayerCharacterController.h`, `RtApi.h`, `scene_data.h` değişti. Shader YOK.
Yeni dosyalar: `Game/GameCombat.cpp`, `Api/RtApiGameCombat.{h,cpp}`, `Game/GameHazards.{h,cpp}`, `Api/RtApiGameHazards.{h,cpp}` (`RayTrophiStudio` + `RayTrophiPlayer` + Android cmake güncel).

Kontrol sırası:
1. **Derleme hatası yok mu** (Studio + Player x64 Release).
2. **Son Sinyal canlı kabul (Studio + Player):**
   - Studio'da `RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal.rtp` aç (Playtest kapalı) → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py`
   - Player'da `Son_Sinyal.rtp` aç → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py --player`
   - Doğrulananlar:
     - Oyuncu dururken `viewport.status.mesh_updates.raster_refit_nodes` artmamalı (`0` delta; uyuyan gövdeler atlanır).
     - `ss_crate` ve `ss_chip_0..5` `render_writeback: "transform"` kullanır (`rigid_writeback_transform_calls > 0`, `rigid_writeback_bake_calls == 0`).
     - `ss_chip_*` parçaları vurulan yüzeyden fırlayıp yerde durmalı, gölgesiyle birlikte 3 s sonra kaybolmalı (`GamePools` `liveSession` + `rebakeWorldMirror`).
     - `ss_sentry` (`game.combat`) nişan alıp ateş etmeli; ölüm (`entity.died`) → `1.5 s` sonra `entity.respawn` oyuncuyu tam canla `(0, 0, 2.4)` başlangıcına döndürmeli.
     - `ss_door` anahtarsız kilitli kalmalı; `ss_keycard` alınınca (`keycard == 1`) kapı açılmalı (`locked: false, open: true`).
     - `ss_hazard_arc` (`arc_leak`) üzerine basınca `game.hazards` periyodik hasar uygulamalı.

> **Durum:** CANLI — 2026-12-10 gece geç: **büyük oyun katmanı partisi YAZILDI, /Zs PASS, derlenmedi — TAM derleme.** O3 kural ile kırma, O4 varlık havuzu, collider `all_static`, HUD ikon/sayaç/animasyon, O7 sim bütçesi uygulama. Önceki parti (culling + backstop) kullanıcı CANLI doğruladı.

## ★ Oyun katmanı partisi: kırma, havuz, collider modu, HUD ikon/animasyon, sim bütçesi (Claude + 4 alt ajan, 2026-12-10)

⚠ **TAM derleme** (yaygın başlıklar): `ParticleSimulation.h` (`SimulationGridDomainDesc` 3 alan),
`Core/PlayerCharacterController.h`, `Game/HudCanvas.h`. Artımlı derlemede eski .obj erişim ihlali verir —
kod hatası sanma, tam derle. Shader YOK. Yeni .cpp: `Game/GamePools.cpp`, `Api/RtApiGamePools.cpp`,
`Game/HudImages.cpp`, `Game/HudAnimation.cpp` (Studio+Player+Android), `UI/HudCanvasEditorIconAnim.cpp`
(yalnız Studio). Descriptor üretildi, audit OK.

**`look_delta` "hatası" çözüldü — Player hatası DEĞİLDİ:** ölçüm betiğim değeri piksel sanıp ±300 yolluyordu;
kuyruk ±4π'ye kırpıyor = tam iki tur → yaw yerinde. Artık |değer| > 4π açık hatayla reddediliyor
("look_delta is in radians"). Teşhis sayaçları status'ta: `ticks`, `virtual_looks_applied`, `virtual_look_total_dx`.

**Canlı sonuç 1 (kullanıcı, Player derlendi 2026-12-10):** mermi ikonları ve azalma ✔, kıvılcım ✔; isabet parçaları YOK. Ölçüldü: `game.pools status` → `initialized:false, session_active:false, activations:0`, collider kapsamı ✔ (`visible_without_collider:1`). Kök: havuz `Game::playtestActive()`a bakıyordu, Player bu bayrağı hiç açmaz (bütçe zamanlayıcısı `#ifdef RT_PLAYER` ile doğru yapıyordu). `GamePools.cpp` `liveSession()` ile düzeltildi, /Zs PASS — **artımlı, tek .cpp**. Kırılan şey görmemen DOĞRU: Son Sinyal'de kırılabilir grup yok (madde 7 boş sahnede).

**Canlı sonuç 2 (kullanıcı + ölçüm, Player):** parçalar çıkıyor ama bazen yerinde kalıyor, bazen zeminde kayboluyor ve gölgesi kalıyor, bazen gölge duvarda kalıp parça hemen kayboluyor. Ölçüldü: etkinleştirilen parça hiçbir şeye çarpmadan düşüyor (3 m'den bırakıldı → 3,75 s'de y=-34,7). Sandık aynı zemine düzgün düşüyor (statik dünya sağlam). Kök: düz mesh'in iki köşe kopyası var — yerel `P_orig` (raster, dönüşümle çizilir) ve dünya aynası `P`. Havuz dönüşümü değiştirip `P`'yi yenilemiyordu → yüzey önbelleği ve Jolt gövdesi ESKİ yerde (park yeri ya da önceki düşüşün sonu) kuruluyor, gölge de oradan. Düzeltme: `setTransform` sonrası kimlik bake ile `P` = T_yeni × yerel dinlenme (`GamePools.cpp` `rebakeWorldMirror`, etkinleştirme + geri yükleme). /Zs PASS — **artımlı, tek .cpp**. Beklenen: parça vurulan yüzeyden fırlar, yere düşüp DURUR, gölgesi kendisiyle birlikte; 3 s sonra parça ve gölge birlikte kaybolur.

Sıra (bağımsız ve hızlı önce):
1. **Derleme hatası yok mu** (Studio + Player). Yeni .cpp'ler projede (Player vcxproj + Android cmake üretildi).
2. **Son Sinyal açılıyor mu (Player):** sahne yeniden üretildi (`all_static` collider, 6 parça `ss_chip_*`
   `pool:chip` etiketli, `assets/ui/round.png`). Oyun başında 6 küçük çelik parça GÖRÜNMEMELİ (havuz gizler).
   ★ Sinsi: parçalar spawn önünde (x≈1,1–1,6, z=-3,2) yerde duruyorsa havuz başlamamıştır.
3. **HUD ikon sayacı:** sağ altta ince çubuk yerine 8 mermi ikonu (mavi), ateşte biri sönük olmalı ve sayaç
   kısa bir nabız atmalı; 3 ve altında kırmızı yanıp sönme; şarjör boşalınca bir flaş (`hud.animate` kuralı).
   İkon yoksa `hud.status.missing_images` dolu olur — yol/paketleme sorunudur. ★ Player Windows Vulkan ImGui
   doku yolu (`PlayerSwapchainPresenter::createUiTexture`) canlı denenmedi: Studio'da görünüp Player'da
   görünmüyorsa oradadır.
4. **İsabet parçaları:** her isabette yüzeyden 2 küçük parça normal yönünde fırlamalı, ~3 s sonra kaybolmalı;
   7. isabetten sonra en eskiler geri dönüştürülür (`game.pools status` → `recycled`). Parça yüzeyin içinde
   doğup fırlarsa/titrerse not et (konum tam yüzeyde; normal ofseti yok).
5. **Collider kapsamı:** `game.input_inject status_only` → `colliders {mode:"all_static", visible_without_collider:1,
   sample:["ss_duct_trim"]}`. Sandık backstop/hedef ayağında durmalı (artık liste değil mod sayesinde).
   Game Design kartında mod seçici + istisna listesi + "N visible meshes without collider" satırı.
6. **`check_live.py`** (Son Sinyal) → PASS (yeni: collider kapsamı, parça havuzu, HUD ikon kontrolü;
   `aim_at` işareti düzeltildi).
7. **O3 kırma (Studio, BOŞ sahne):** küp → fracture → kırılabilir grup; kural `character.hit →
   physics.break {entity:"$target", position:"$position", require_group:false}`; vur → parçalar dağılmalı,
   `fracture.broken` olayı; Playtest Stop → küp bütün. Sonra projeyi kaydet, Player'da aç: ARTIK REDDEDİLMEMELİ;
   `game.pools status` → `fracture_groups` listesi, `physics.break_fracture_group` çalışmalı.
   ★ Sinsi: Player'da parça yoksa (geometri kaydedilmemiş proje) obje bütün kalır, yalnız logda uyarı.
8. **O7 sim bütçesi (BOŞ sahne, Playtest):** 3 gaz domain'i farklı uzaklıkta; `sim.runtime_config
   {sim_budget_ms:0.05}` → `sim.runtime_status.global.enforced:true`, `slept_by_budget`'ta EN UZAK,
   `sleep_reason:"budget"`; asla hepsi uyumaz. `budget_exempt` → uyanır ve bir daha uyumaz. `sim_budget_ms:1000`
   → ~120 adım sonra uyanma. `max_lifetime_s:2` → `expired`, `sim.domain_wake` geri getirir.
   `max_active_gas_domains:1, sim_budget_ms:0` → yalnız en yakın gaz aktif. RTP kaydet/aç → domain alanları kalır.
   ★ Sinsi: `release_on_expire` donmuş gazı görüntüden silebilir (GPU tamponu bırakılır) — gözle bak.
   Sim panelinde "Live Sim Budget (Game)" başlığı.
9. **Kapı kuralı:** `all_static` modunda yazılmış kapı `exclude`'da değilse tasarım kaydı hata verir
   ("door must be in colliders.exclude…") — kasıtlı.

## ✔ Dinamik nesne kayboluyor (culling) + sandık backstop'a giriyor — CANLI (kullanıcı 2026-12-10: "kutu doğru görünüyor duvardan içeri girmiyor")


Artımlı derleme: yalnız `Backend/VulkanViewportBackend.cpp`. Başlık/shader YOK.

**Kaybolma — kök neden:** tek görünürlük testi GPU `raster_cull.comp` (örnek başına dünya küresi). Küre
`ri.worldBBox`'tan, o da yapım anındaki `m_rasterMeshBBoxes`'tan gelir. Katı cisim pozu dönüşüme DEĞİL
köşelere pişirir (`applyRigidBakedTransform`; `RtApi.cpp:946` notu) → refit yolu (`refitRasterMeshSoA` /
`updateRasterMeshFromTriangles`) yalnız köşe yüklüyordu, küre yazılan yerde kalıyordu. Kamera yakın ve yana
bakınca eski küre kesik piramidin dışına düşer → çizim atlanır. Statikler hiç refit olmaz; dönüşümle taşınanlar
`syncRasterInstanceTransformsImpl` ile zaten tazelenir. Düzeltme: refit sonrası yerel AABB yeniden hesaplanır,
yalnız o meshin örneklerinin sınır/matris yuvaları güncellenir (maliyet = taşınan meshin köşe sayısı).
Yan kazanç: RayFusion TLAS dünya ızgarası sınırı da aynı bayat kutuyu okuyordu.

**Backstop'a girme — sahne hatası:** `ss_station_trim` (backstop, hedef ayağı, yan paneller) collider
listesinde yoktu → fizikte yoktu; sandık backstop'un 8 cm içindeydi (ölçüldü). Listeye eklendi, `.rtp`
yeniden üretildi. `ss_duct_trim` bilerek dışarıda (göz hizasındaki amber plaka ilk test atışının yolunda).

Sıra:
1. **Derleme hatası yok mu** (Studio + Player).
2. **★ Kaybolma gözle:** Player'da Son Sinyal'i yeniden aç, sandığı it/devir, kamerayı dibine sok ve yana
   süpür. Her açıda görünmeli. Hâlâ kayboluyorsa: düzeltme bu yoldan geçmiyor (sandık başka yoldan taşınıyor) —
   log'la birlikte söyle. ★ Sinsi: Studio'da sorun hiç görülmeyebilir (farklı senkron yolu); test Player'da.
3. **Backstop:** sandığı arka duvara it → backstop panelinin önünde durmalı, içine girmemeli.
   Hedef ayağına ve yan panellere de çarpmalı. Karakter de artık bunlara çarpar (önceden içinden geçiyordu).
4. **Son Sinyal canlı:** `check_live.py` → PASS (collider listesi değişti; yan panel/ayak test yoluna
   girerse "timed out moving" çıkar — o zaman yol değil liste sorunudur).
5. **Sculpt regresyonu (kısa):** Studio'da bir mesh'e sculpt fırçası → görüntü/performans eskisi gibi
   (ipuçlu refit sınırı yalnız büyütür; tam tarama yok).

## ★ Oyuncunun sandığı itmesi — karakter kütlesi + itme gücü (Claude, 2026-12-10 gece geç)

⚠ **TAM derleme:** `Core/PlayerCharacterController.h` (`ControllerConfig` iki yeni alan). Shader YOK.

Ölçüm (Player, canlı, 2026-12-10): oyuncu 3 s sandığa yürüdü → sandık yalnız **0,14 m** kaydı ve oyuncunun
ayakları **0,33 m'ye çıktı** (sandığa TIRMANDI). Sebep iki: Jolt itme gücü (100 N) ve karakter kütlesi (70 kg)
kodda sabitti; `step_height` varsayılanı 0,4 m = sandığın boyu, yani sandık "basamak" sayılıyordu.
Yeni: `character_controller.mass_kg` (70), `push_strength_n` (100; 0 = itemez). Panel: Game Design →
"Character mass", "Push strength". Son Sinyal: step_height 0,3, push 400 N, mass 80.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player).
2. **★ Son Sinyal canlı:** `check_live.py` → `PASS … crate shot and player push`. Yeni adım: oyuncu sandığa
   yürür (hareket girdisi dünya yönüne çevrilir), sandık ≥0,15 m kaymalı, ayak yüksekliği ≤0,15 m kalmalı.
   Bozuksa: "climbed the crate" = step_height okunmadı (eski .rtp); "moved only" = push_strength_n Jolt'a
   gitmedi (bayat .obj) ya da 400 N az; "never reached" = yön eşlemesi yanlış.
3. ★ **Bilinen risk — testteki `aim_at`:** canlı deneyde Player'da `game.input_inject look_delta` **yaw'ı hiç
   değiştirmedi** (0,1677 → 0,1677). Ölçülen ileri yön (sin yaw, 0, −cos yaw) yani yaw>0 → +x; `aim_at`
   yorumu "yaw>0 → −x" diyor (alt ajan tahmini). Sandık atışı adımı `aim_at` hatasıyla düşerse motor
   değil test; önce `look_delta`'nın Player'da neden yaw değiştirmediğine bak (Studio'da da dene).
   ★ Sinsi: Studio'da çalışıp Player'da çalışmıyorsa sanal bakış girdisi Player girdi yolunda tüketilmiyor.
4. **Gözle:** sandığa yürü → önünde kaymalı, üstüne çıkılmamalı; 0,3 m'lik basamaklar hâlâ çıkılabilmeli.

## ★ O2 — isabet noktasında itme (Claude, 2026-12-10 gece)

Artımlı derleme yeter: tek başlık `Game/GameSimBridge.h` (yalnız fonksiyon imzası, varsayılan argümanlı). Shader YOK.
`physics.impulse` kural aksiyonu: `impulse [x,y,z]` YA DA `magnitude` + `direction` ([x,y,z] | `"$normal"` |
`"-$normal"` = yüzeyin içine), `at: "$position"|[x,y,z]` (o noktada uygular → dönme), `require_body:false`
(gövdesiz hedef sessizce atlanır — tek isabet kuralı duvar + sandık). IPC `physics.apply_impulse` +`at`.
Düğüm editöründe alanları var. Son Sinyal: `ss_crate` (0,4 m, 8 kg, x=-1,5 z=-8,4, şeridin solunda), preset
`surface_impact`'a `physics.impulse {magnitude 6, -$normal, at $position, require_body false}` eklendi.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player).
2. **★ Son Sinyal canlı:** yeniden üretilen `.rtp`'yi aç → `check_live.py` → `PASS … and crate push`.
   Yeni adım sandığa nişan alıp vurur, sandık ≥2 cm kaymalı ya da devrilmeli.
   Bozuksa, test mesajına göre:
   - "not simulated" = katı cisim Playtest'te yüklenmedi (`rigid_bodies` okunmuyor / Playtest başlangıcı
     gövde kurmuyor) — itme kodu değil;
   - `aim_at` hata (yaw/pitch/hedef yazar) = testin nişan işaret varsayımı yanlış (alt ajan tahmini),
     motor değil — gözle sandığa ateş edip bak;
   - vuruldu ama hareket yok + `actions_failed` artmadı = itme atlandı: `$target` sandığın adı değil
     (isabet olayı mesh parça adını veriyor olabilir) → `require_body:false` sessizce yuttu.
     ★ **Sinsi durum bu:** her şey PASS gibi görünür ama hiçbir şey itilmez. `physics.apply_impulse
     {object:"ss_crate", impulse:[0,0,-6]}` elle → sandık hareket ediyorsa sorun ad eşlemesinde.
3. **Duvar isabetleri:** mevcut `check_impact` `actions_failed` değişmedi der → `require_body:false` çalışıyor.
4. **Gözle:** sandığa üstten vur → devrilmeli; yana vur → dönerek kaymalı; karakter sandığın içinden geçmemeli
   (sandık controller collider listesinde DEĞİL, paylaşılan dünyadan engellemesi bekleniyor — okunarak, test edilmedi).
5. **P2 (önceki parti, gözle bekliyor):** duvara yaklaşınca silah geri çekilip namlu kalkıyor mu.

## ★ HUD oyun stili + P2 elde tutulan aletin engele çarpması (Claude, 2026-12-10 akşam)

⚠ **YAYGIN STRUCT DÜZENİ DEĞİŞTİ — TAM/temiz derleme:** `Game/HudCanvas.h` (`HudWidget`: fill, fill_end,
accent_*, text_effect_*), `Core/PlayerCharacterController.h` (`ViewModelConfig::clearance` + çalışma üyeleri).
Artımlı derlemede tuhaf erişim ihlali = bayat .obj. Shader YOK.

Ne değişti:
- **HUD:** siyah zeminin kökü motor değil sahneydi (mesajlara elle %88 koyu `bg_color` verilmişti), ama yazar
  buna mecburdu: kutusuz metni okunur kılacak araç yoktu. Yeni `style.fill` (fade_right/left/up/down, sona doğru
  saydamlaşan zemin), `style.accent` (kenar şeridi), `style.text_effect` (shadow/outline). `text` widget'ı
  varsayılan **gölgeli** saydam. Studio HUD editörü yeni alanları düzenler (ve artık padding değişince diğer
  stil alanlarını silmez — eski editör bütün `style`'ı üzerine yazıyordu).
- **Son Sinyal HUD'u:** mesajlar (`[R] DOLDUR`, `DOLDURULUYOR`, `CEPHANE YOK`) kutusuz + konturlu; İSABET kutusuz +
  alt şerit; CAN/CEPHANE plakaları çerçevesiz, ekran ortasına doğru saydamlaşan koyu ton + renkli kenar şeridi.
- **P2:** `first_person.view_model.clearance {length_m, radius_m, raise_deg, retract_m, response_s, fire_block}`.
  Sabit gözden bakış yönünde küre süpürme → `obstruction` 0..1 → alet tutamak etrafında geri çekilir + namlu kalkar.
  `obstruction ≥ fire_block` → atış reddedilir, `character.fire_blocked {other:"clearance"}`. Durum:
  `view_model.clearance {obstruction, target, hit_distance_m, fire_refused}`. Panel: Game Design → View-model
  altında "Clearance" satırları. Son Sinyal'de açık: 0,7 m, fire_block 0,9.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player).
2. **★ HUD gözle (asıl istek):** Son Sinyal'i aç (yeniden üretildi), Playtest. Mesajlarda siyah kutu OLMAMALI;
   metin aydınlık zeminde de okunmalı (kontur). Plakalar köşede koyu başlayıp ortaya doğru kaybolmalı, kenarda
   renkli şerit. Bozuksa: kutular hâlâ siyah = eski .rtp açık (yeniden aç) ya da bayat HudCanvas.obj;
   metin okunmuyor = text_effect çizilmiyor (`hud.status` widget'ında `style.text_effect` var mı bak).
   ★ Sinsi: degrade köşeleri köşeli (ImGui yuvarlak çok renkli dikdörtgen çizmiyor) — beklenen, bug değil.
3. **HUD editörü:** bir widget'ta padding değiştir → Fill/Accent/Text effect değerleri KALMALI.
4. **★ P2 gözle:** Playtest'te duvara yürü. ~0,7 m kala silah geri çekilip namlu kalkmalı, uzaklaşınca yumuşak
   dönmeli; tam dayanınca ateş etmemeli (flaş yok). `Invoke-RtIpc game.input_inject @{ status_only = $true }`
   → `view_model.clearance.obstruction` duvarda ~1, açıkta 0.
   ★ **Sinsi:** açık alanda da obstruction sürekli ~1 ise süpürme oyuncunun KENDİ kapsülüne ya da silah
   collider'ına çarpıyor (başlangıç içeride → mesafe 0). Belirtisi: hiç ateş edilemez ve test "held tool must
   be clear in the open lane" der. Çözüm süpürmeden kendi gövdesini dışlamak.
   Titreme (köşede ileri-geri) = histerezis 0,02 yetmiyor.
5. **Son Sinyal canlı:** `check_live.py` → PASS (yeni: açık alanda tıkanma ~0, hiçbir test atışı reddedilmedi);
   sonra `--player`.

## ★ O1 — efekt hazır ayarı + ışık darbesi (Claude, 2026-12-10)

Yalnız .cpp + yeni dosyalar; **struct düzeni değişmedi**, artımlı derleme yeter. Shader YOK.
Yeni: `Game/GameEffects.{h,cpp}` (modül `game.effects`, zorunlu/her projede açık), `Api/RtApiGameEffects.{h,cpp}`
(IPC/Python `game.effects`: status / configure / play / stop). Kural aksiyonları `effect.play {preset}` ve
`light.pulse {lights, intensity, duration_s, falloff, …}`. `GameModule.cpp`: modül kaydı + olay listesine
`character.fire_blocked` ve `resource.*` olayları (önceki partide eksikti → bu olaylara bağlanan kurallar
"rules_v2_unknown_event_type" ile reddediliyordu). Studio/Player vcxproj + Android listesi üreticilerle güncellendi.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player). `registerEffectsGameModule` bağlama hatası = `GameEffects.cpp` projede yok.
2. **Modül görünüyor mu:** `Invoke-RtIpc game.modules` → listede `game.effects` (optional=false, enabled).
   Yoksa: `registry()` içindeki kayıt satırı derlenmemiş (bayat GameModule.obj).
3. **★ Son Sinyal canlı:** `son_sinyal/Son_Sinyal.rtp` yeniden üretildi (preset `surface_impact` = kıvılcım + `light.pulse`
   + ses; "ışığı söndür" zamanlayıcı kuralı SİLİNDİ). Studio'da aç, Playtest başlatmadan `check_live.py` → PASS.
   Yeni denetim: her isabette `game.effects status.played` +1, darbe bitince `active_pulses` boş ve ışık 0'a dönmüş.
   Bozuksa: "surface_impact effect preset missing" = tasarım uygulanırken preset reddedildi → Studio log'unda
   `effects: invalid_effect_action…` notu (hangi aksiyonun doğrulayıcısı reddetti yazar);
   "impact effects reset" zaman aşımı + `active_pulses` dolu = `live_tick` çağrılmıyor (Playtest'te modül tick'i).
   ★ **Sinsi durum:** ışık yanıyor ama hiç sönmüyor ve test zaman aşımına düşmüyorsa — darbenin "dinlenme"
   parlaklığı yanlış okunmuş (ör. önceki darbe sürerken yeniden kullanılan ışık). `active_pulses[].rest` 0 olmalı.
4. **Panel:** Game Design → Effects bölümü (alt ajan yazdı): preset listesi, aksiyon JSON düzenleme, Apply hata
   satırı; Logic Node Graph'ta `effect.play` / `light.pulse` editörleri. Apply'da yanlış bir aksiyon = kırmızı değil,
   satır içi hata metni, taslak kaybolmamalı.
5. **Player:** `check_live.py --player` → PASS (Player'da `configure` reddedilir, `play/status/stop` açık).

## ★ FPS genelleştirme — kaynaklar + HUD zemin yapısı (Claude, 2026-12-10)

⚠ **YAYGIN STRUCT DÜZENİ DEĞİŞTİ — TAM/temiz derleme önerilir:** `Game/GameComponents.h` (`EntityRecord::resources`),
`Game/HudCanvas.h` (`HudWidget` yeni alanlar), `Core/PlayerCharacterController.h` (`FireConfig::cost`, `FireMagazine.h`
SİLİNDİ). Artımlı derlemede tuhaf erişim ihlali = bayat .obj, kod hatası değil. Shader YOK.

Ne değişti: motor "cephane" bilmiyor. Ammo/reserve = `components.player.resources`, atış bedeli = `fire.cost`,
doldurma = kural `character.reload → resource.transfer`. HUD'da `player:*` bağları kalktı → `entity:<id>.<kaynak>`.
`text` widget'ı varsayılan SAYDAM; zemin = `panel` widget'ı, etiketler `parent` ile bağlı. Ayrıntı
`FIRST_PERSON_CONTROLLER.md` §11.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player). `FireMagazine` / `ammunition()` diye bir hata = eski referans kaldı.
2. **IPC denetimi:** `python scripts/audit_ipc_capabilities.py` → OK (ajan çalıştırdı: OK, descriptors current).
3. **★ Son Sinyal canlı (asıl test):** Studio'da `son_sinyal/Son_Sinyal.rtp` aç (yeniden üretildi), Playtest BAŞLATMADAN
   `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py` → `PASS Son Sinyal: ...`. Sonra Player'da `--player`.
   Yeni denetimler: ateş bedeli `player/ammo`; kaynak sayıları `game.components status`'tan; boş şarjörde
   `fire.blocked` artmalı; doldurma `ammo.transfer` varken başlar, bitince 8/24; etiketler panelinin içinde kalmalı
   (640×360 ve 1920×1080).
   Bozuksa: "unexpected starting ammunition" = kaynaklar yüklenmedi (components parse) ya da Playtest başlangıcı
   sıfırlamadı; "reload starts" zaman aşımı = `character.reload` kuralı tetiklenmedi (kural `when` olayı) ya da
   `resource.transfer` reddedildi (`resource.transfer_refused` olayına bak); "left its panel" = parent rect çözümü.
4. **★ Gözle — HUD zemini (kullanıcının istediği):** Son Sinyal'de alt köşelerde YALNIZ iki plaka zemini görünmeli;
   CAN / CEPHANE / YEDEK etiketlerinin ve değerlerin arkasında AYRI koyu kutu OLMAMALI. Metinler kutularında dikey
   ortalı. "[R] DOLDUR" / "DOLDURULUYOR" / "CEPHANE YOK" çipleri kendi bg_color'larıyla kutulu (bilerek).
   ★ Sinsi olan: etiket arkasında hâlâ kutu varsa ama plaka da görünüyorsa göze "biraz koyu" gelir ve fark edilmez —
   yakından bak. Kutu var = proje eski `.rtp`'den yüklendi (serileştirilmiş bg_color açıkça yazılı) → sahneyi yeniden üret.
5. **Studio HUD Canvas editörü:** önizleme runtime ile AYNI görünmeli (artık aynı `drawHudWidget`). Yeni alanlar: tip
   `panel`, Parent, Style (padding/radius/border), dikey hizalama. Bir paneli sürükle → çocukları birlikte gitmeli.
   Panel silinirse çocuklar onun üst öğesine bağlanır (kaybolmaz).
6. **Entity Components → Resources** kartı: kaynak ekle/sil, current/max/regen düzenle, Apply → `game.components
   authored.status`'ta görünmeli. Gameplay Rules'ta `resource.add/set/transfer` aksiyonları düzenlenebilmeli.
7. **Eski projeler:** `fire.ammunition` içeren profil artık "fire.ammunition was removed" hatası verir (bilerek, geriye
   uyum yok). Başka projelerde HUD `text` widget'ları kaydedilmiş `bg_color` taşıdığı için kutularını KORUR; yalnız
   bg_color yazmadan elle JSON yazılmış etiketler saydamlaşır.
8. **Bilinen açık (Sonra):** Player'da oturum yeniden başlarken (finale→reset) varlık kaynakları ve can başlangıca
   dönmüyor — Studio Playtest Stop anlık görüntüyle geri yüklüyor, Player'da bu yok. Girdi aksiyonları hâlâ sabit enum
   (adlı aksiyon tablosu sonraki parti); namlu flaşı view-model alanı olarak kaldı.

## ★ Canlı sonuç F6 (Claude, 2026-12-09, boş sahne)

- Regresyon: `rt_character_controller_fp_ipc.py`, `rt_character_camera_feel_ipc.py`, `rt_character_fire_aim_ipc.py`
  **ALL PASS** (view-model kapalıyken yollar değişmedi).
- `rt_character_view_model_ipc.py` **13 PASS / 2 FAIL**. Ölçülen: collider reddi; active/1 parça/kamera-yalnız; near_m
  0.0125; konum göz+0.05×ofset (0.0100, 1.6400, −0.0225) ve 90° bakışta aynı karede (0.0225, 1.6400, 0.0100); FOV oranı
  2.1082; nişan 75→40'ta oran 1.0000; Stop ışın bayraklarını geri yükledi.
  **FAIL = Stop dönüşümü geri yüklemedi** (2. turda ölçek 0.0005 = iki kez küçültme). ★ Kök: Studio Playtest Start
  `prepareStudioPlayer` → kontrolcü `prepare()` → SONRA `playtestSnapshot().capture()`. `prepare()` view-model'i
  hemen yerleştiriyordu → anlık görüntü ELDE pozunu yakaladı; Stop önce `reset()` ile geri koydu, sonra snapshot
  elde pozuna geri yazdı. Sonraki prepare o pozu "yazılmış" sandı. Düzeltme: yerleştirme `prepare()`'den çıkarıldı,
  ilk tick yerleştirir (/Zs PASS). ★ Ders: Playtest snapshot'ı prepare SONRASI alınır — prepare'de sahneye yazılan
  her şey Stop'ta "yazılmış değer" olur.
- **✔ 2026-12-09 öğlen derlemesi:** `rt_character_view_model_ipc.py` **ALL PASS 15/15** — Stop artık yazılmış pozu (5, 0.5, 5) ölçek (0.1, 0.1, 0.4) geri yüklüyor. Kalan: sonra F6 listesinin 3.
  maddesi (gözle). Bozuksa: Stop sonrası `scene.get_world_transform vm_gun` hâlâ göz yakınında → snapshot sırası.

## ★ Birinci şahıs F6 — view-model (Claude, 2026-12-09)

⚠ **Başlık değişikliği:** `Core/PlayerCharacterController.h` (`ViewModelConfig`, `FirstPersonViewConfig::view_model`,
özel üyeler) → onu include eden her TU yeniden derlenir. Tuhaf erişim ihlali = bayat .obj → temiz derleme.
Shader YOK, backend YOK. Ayrıntı ve tasarım gerekçesi `FIRST_PERSON_CONTROLLER.md` §8f.

Sıra (hepsi BOŞ sahnede, uygulama açık):
1. **★ Regresyon önce:** `rt_character_controller_fp_ipc.py`, `rt_character_camera_feel_ipc.py`,
   `rt_character_fire_aim_ipc.py` → ALL PASS. View-model kapalıyken (`object` "") hiçbir yol değişmemeli; bozuksa
   `prepareViewModel` boş nesnede erken dönmüyor ya da `tick` dönüşünde `actor` her kare true.
2. **Yeni** `rt_character_view_model_ipc.py` → ALL PASS: collider olan view-model reddi; durum active/1 parça/
   kamera-yalnız, `near_m` 0.0125; dünya konumu göz + 0.05×ofset, ölçek ×0.05; 90° bakışta AYNI KAREDE takip;
   `fov_deg 40` → oran 2.108, x/y ölçeği oranla, z değil; nişan zoom'unda oran kamera FOV'unu izler (→1.0);
   Stop dönüşümü ve ışın bayraklarını geri yükler.
   ★ **En sinsi:** silah bir kare GERİDE — dönerken "yüzer", hiçbir hata yok. Test 3. madde pozun tik sonrası okunan
   değerini karşılaştırır ama EKRAN gecikmesini göremez (refit kontrolcü tikinden önce servis edilirse) → madde 4.
   ★ İkinci sinsi: Stop sonrası bayrak kalıcı → editörde silah gölge düşürmüyor; kimse fark etmez (6. madde yakalar).
3. **Gözle (Studio Playtest, Solid/Material + RayFusion):** sahneye bir kutu "silah" koy, Game Design → first-person →
   View-model'de seç (ofset 0.2/−0.22/−0.45, depth 0.05). Görmen gereken: sağ altta sabit duran kutu; hızlı fareyle
   dönerken TİTREMEZ/geri kalmaz; duvara burnunu dayayınca duvarın İÇİNE girmez; zeminde gölgesi YOK ama güneş
   gölgesine girince kararır. FOV 40 yapınca daha az perspektif bozulması (daha "teleobjektif") görünür.
   Bozuksa: titreme = refit bir kare geç (Main.cpp `g_gpu_refit_pending` servisinin tik ile sırası); duvara giriyor =
   `depth_scale` 1 kalmış ya da panel yazmıyor; kutu ekranda yok = `near_m` < 0.01 (near düzlemi kırpıyor).
4. **Rendered (Vulkan RT) kısa bakış:** silah görünür ve aynı yerde; maliyet kamera hareketinde tam TLAS güncellemesi
   (bilinçli). OptiX'te gölge düşürür (bayrakları yok sayar — donduruldu, bilinçli).

## ★ Canlı sonuç F5 (Claude, 2026-12-09, boş sahne, RT shader derlemesi sürerken)

- `rt_character_controller_fp_ipc.py` **ALL PASS** — nesne başına çarpıştırıcı bölünmesi regresyon yapmadı.
- `rt_character_camera_feel_ipc.py` **ALL PASS** — "landing fired the rule" (triggered 1→2) dahil; `character.*`
  kayıt düzeltmesi tuttu. Dip −0.242 m.
- `rt_object_ray_visibility_ipc.py` **ALL PASS** (12/12).
- `rt_character_fire_aim_ipc.py` **ALL PASS** (ikinci koşu): isabet ADIYLA, mesafe 5.500 m, köken y 1.650, normal +Z;
  bekleme ikinci atış 0.27 s sonra (cooldown 0.3, IPC yoklama payı); ıska `hit=false object=""`; otomatik 10 atış/1 s
  @0.1; nişan FOV 75→40→75, bakış oranı 0.50; bob+sarsıntıda köken 1.650; kural hasarı 100→75; reload kuralı ateşlendi.
  ★ İlk koşu 14 FAIL — **test hatası, motor değil**: (1) `keep_stepping(4.0)` sanal kuyruğa 4 s komut koyuyor,
  `fire duration_s=0` onun ARKASINA giriyordu (FIFO) → atış ~3.9 s gecikti, test 2 s bekledi; (2) Studio penceresi
  arka plandayken Playtest kontrolcüsü yalnız sanal kuyruk doluyken tikler (`GameRuntime.cpp` `blocked &&
  !hasVirtualInput()` → askıya), kuyruk boşalınca bekleme süresi / bekleyen atış / nişan FOV geçişi DONAR (FOV 53'te
  kaldı). Düzeltme: test eylemleri `replace=True` + ardından nötr tutma (`act()` yardımcısı); nişandaki bakış
  aim-tutan komutun içinde. ★ Gelecek testler için ders: arka planda her eylemin ardından tutma koy.

## ★ Birinci şahıs F5 — ateş / nişan / şarjör olayı (Claude, 2026-12-08 gece)

⚠ **Başlık değişikliği, geniş artımlı derleme:** `PlayerInputBindings.h` (`PlayerInputAction::Count` 8→11),
`VirtualInputQueue.h`, `PlayerCharacterController.h`, `Game/InputMap.h` (`GamepadSnapshot` yeni alanlar). Derleme
sonrası tuhaf erişim ihlali = bayat .obj, kod hatası değil → temiz derleme.

Ne yazıldı: girdi eylemleri `fire/aim/reload` (fare `fire_mouse`/`aim_mouse` varsayılan none, reload R, pad RT/LT/X);
ayar `fire{range (0=kapalı), cooldown_s, automatic}`, `aim{fov_deg (0=yakınlaştırma yok), transition_s, look_scale}`;
atış ışını sabit gözden (bob/sarsıntı nişanı oynatmaz) Jolt çarpıştırıcılarına; olaylar `character.fire` (target=atıcı,
other=isabet), `character.hit` (target=isabet nesnesi, value=mesafe), `character.aim` 1/0, `character.reload`. Hasar
kuralla: `character.hit → entity.damage {entity:"$target"}`. ★ Kontrolcü çarpıştırıcıları nesne başına ayrı gövde.
Durum `game.input_inject` → `fire{enabled,held,pending,cooldown_remaining,shots,last{hit,object,origin,direction,point,
normal,distance}}`, `aim{held,blend,fov_deg,base_fov_deg}`. IPC `game.input_inject` `fire/aim/reload` alanları ve
`action` adları. Panel: Input Bindings'te 3 eylem + 2 fare satırı, first-person altında fire/aim satırları.

Sıra (hepsi BOŞ sahnede, uygulama açık):
1. **★ Regresyon önce:** `rt_character_controller_fp_ipc.py` ALL PASS. Çarpıştırıcılar nesne başına bölündü; düşüş,
   basamak, tünel aynı kalmalı. Bozuksa (ör. tünelde kalkış reddi gelmiyor / zeminden düşüyor): `prepare()`'deki
   `collider_descs` döngüsü — bir nesnenin mesh'i boş gövde vermiş ya da `owned_collider_bodies_` boş kalmış.
2. `rt_character_camera_feel_ipc.py` → **ALL PASS** (geçen tur FAIL olan kural maddesi dahil: "landing fired the rule").
   Bozuksa: olay kaydı geçti ama tetik yok → oturum `start` sonrası `playing`'de değil.
3. `rt_object_ray_visibility_ipc.py` → ALL PASS (F5 dokunmadı; hızlı güven kontrolü, isteğe bağlı).
4. **Yeni** `rt_character_fire_aim_ipc.py` → ALL PASS: tek atış hedefi ADIYLA vurur (~5.5 m), bekleme süresi,
   ıska (`object` ""), otomatik atış sayısı, nişan FOV 75→40→75, nişanda bakış yarı hız, bob+sarsıntı varken
   atış kökeni göz yüksekliğinde, kural ile hasar (sağlık 100→75), reload kabul.
   ★ **En sinsi:** `hit=true` ama `object=""` — ışın çarpıyor ama gövdenin adı yok (birleşik gövde geri gelmiş ya da
   hedef rigid body olup `sourceNameForHandle` boş). Hiçbir kural tetiklenmez, hata da yok.
   ★ İkinci sinsi: atış kökeni sallanıyor (`last.origin.y` 1.65'ten oynuyor) — nişan bob/sarsıntıyla titrer.
5. Elle (isteğe bağlı): Game Design → Input Bindings'te Fire/Aim/Reload satırları görünür; `fire_mouse=left` yapınca
   `interact_mouse=left` ile çakışma hatası verir (interact'ı none yap).

## ★ Canlı sonuç F3 + F4 (Claude, 2026-12-08 gece, boş sahne)

- `rt_object_ray_visibility_ipc.py` **ALL PASS** (material + rendered). Ölçülen merkez bölge (küp ekran ortasında):
  material both 0.850 / hidden 0.927 / shadow-only 0.683 / camera-only 0.908; rendered 0.892 / 0.937 / 0.670 / 0.942.
  Test düzeltmeleri: probe alanı `mean_luminance`; "küp çiziliyor" kontrolü tüm kare yerine **merkez 1/5 bölgede**
  (küp zeminle aynı gri, tüm kare ortalaması 0.0015 kıpırdıyordu); RT pipeline derlenirken kare **siyah** gelir —
  test artık bekler (ilk koşuda ~1 dk), siyahı ölçüm saymaz.
- `rt_character_camera_feel_ipc.py` 13 PASS / 2 FAIL: bob ±0.050 m, sway 0.030, steady eye sapma 0.000, dip −0.242 m
  (beklenen ~−0.25) ve geri döndü, sarsıntı tepe 0.079 m ve söndü. **FAIL = kural maddesi:** `invalid_rule_id_or_event`.
  ★ Kök: kontrolcü `character.jumped/landed/crouched/footstep` YAYIYOR ve belgelenmiş, ama `game.core`
  `registerAll` listesinde yoktu → F2'den beri hiçbir kural bu olaylara bağlanamıyordu, hatasız. Düzeltme
  `src/Game/GameModule.cpp` kayıt listesine 4 ad (/Zs PASS Studio+Player). **Sonraki derlemede:** F4 testi
  ALL PASS olmalı (son madde "landing fired the rule"). Bozuksa: kural reddi geçti ama tetik yok → oturum
  `start` ile `playing`'e geçmiyor ya da olay kuyruğunun tüketicisi playtest'te dönmüyor.
  Test düzeltmesi: `grounded()` yerde doğan karakter için iniş kaydı beklemiyor.
- `rt_character_controller_fp_ipc.py` **ALL PASS** (F4 sonrası regresyon yok).

## ★ Tek derleme sırası: F3 + F4 (Claude, 2026-12-08)

Önce F3 bölümünün 0–1. maddeleri (derleme + "bayraksız sahnede hiçbir şey değişmedi") — onlar bozuksa F4'ü
ölçmek anlamsız. Sonra iki boş sahne testi, sıra önemsiz: `rt_object_ray_visibility_ipc.py` (F3) ve
`rt_character_camera_feel_ipc.py` (F4). En sona F1+F2 regresyonu `rt_character_controller_fp_ipc.py` —
F4 kamera yazma yolunu değiştirdi, efektler kapalıyken bit-aynı olmalı.

## ★ Birinci şahıs F4 — kamera hissi (Claude, 2026-12-08)

`first_person.head_bob {amplitude, sway, cycle_length}` (faz yerde yürünen MESAFEYLE ilerler, hızla ağırlıklanır,
durunca söner), `first_person.land_dip {per_speed, max, recover_s}` (iniş hızıyla orantılı göz çöküşü), çekirdek
kamera sarsıntısı `include/Game/CameraShake.h` (yalnız başlık; en çok 8 sarsıntı toplanır, `(1-t/d)^2` söner).
Sarsıntıyı üretenler: kural aksiyonu `camera.shake` (game.core, `value_scale` olay değeriyle ölçekler) ve IPC
`game.camera_shake {operation status|trigger|clear}` (+ Python `rt.game.camera_shake`, Player izinli). Uygulayan
TEK yer kontrolcünün `writeCameraWithEffects`'i (iki görünüm). Etkileşim ışını efekt varken "sabit" pozdan atılır.
Durum: `game.input_inject` → `camera_effects {active, offset, steady_eye, bob_weight, land_dip_running, shake}`.
Panel: Game Design → First-person camera altında 6 satır. /Zs PASS (Studio+Player): PlayerCharacterController,
GameModule, RtApiGame, RtIpcGame, RtIpc; Studio: RtPythonGame, GameDesignUI. Descriptor 863/831, audit OK.

1. **★ Efektler kapalı = F1 aynısı.** Varsayılanlar 0 (`amplitude`, `sway`, `per_speed`); sarsıntı yokken
   `writeCamera` aynen çağrılır. `rt_character_controller_fp_ipc.py` ALL PASS olmalı. Bozuksa: kamera bir kare
   geride / titriyor → `steady_eye_` yolu efekt kapalıyken de devreye giriyor.
2. **Boş sahne testi** `python scripts/test/rt_character_camera_feel_ipc.py` → `ALL PASS`. Maddeler: kapalıyken
   kamera == steady_eye; bob yukarı+aşağı+yana; steady_eye göz yüksekliğinde kalır; düşüşte dip < −0.1 m ve geri
   döner; sarsıntı tetiklenir ve söner; `character.landed → camera.shake` kuralı inişte ateşlenir.
   ★ Sessiz: bob "çalışıyor" ama `steady_eye` de sallanıyorsa etkileşim hedefi yürürken titrer — testin
   "steady eye stays at eye height" maddesi tam bunu yakalar. Kural maddesi FAIL ve "rule accepted" PASS ise:
   oturum başlamadan kurallar koşmuyordur (test `game.session start` çağırıyor) — önce o.
3. **Gözle (Minik Dünya, Playtest first_person):** panelden Head bob 0.04 / sway 0.02 → yürürken hafif sallanma,
   durunca söner; Landing dip 0.04 → zıplayıp inişte kısa çöküş. Etkileşim hedefi işareti yürürken TİTREMEMELİ.
4. **Sınır:** sarsıntıyı yalnız karakter kontrolcüsü uygular; kontrolcü yokken tetik saklanır ve kontrolcünün ilk
   karesinde başlar (`controller_running` alanı bunu söyler). Serbest editör kamerası sallanmaz — bilinçli.

## ★ Birinci şahıs F3 — nesne başına kamera / gölge görünürlüğü (Claude, 2026-12-08)

Plan: `docs/dev/FIRST_PERSON_CONTROLLER.md` F3. Bayraklar instance MASK baytında (`Backend/ObjectRayVisibility.h`):
ikisi 0xFF, yalnız gölge 0x01, yalnız kamera 0xF0, gizli 0. Vulkan RT: kamera/sekme ışını `RT_MASK_CAMERA=0xFE`, gölge 0x05.
Raster: maske → örnek matrisinin `col1.w` (kameradan gizli) / `col2.w` (gölgesiz); ana geçiş, derinlik ön geçişi
(yeni `material_preview_depth_prepass.spv`), seçim/pick/solid kamera bayrağını, gölge atlası gölge bayrağını okur.
RayFusion kendi TLAS'ını raster maskesinden kurar → gölge ışını 0x05, probe/yansıma/GI 0xFE. OptiX/CPU bayrakları
YOK SAYAR (donduruldu). IPC `scene.set_ray_visibility {name,camera,shadow}` / `scene.get_ray_visibility`, Python
`rt.scene.set_ray_visibility`, outliner sağ tık "Visible to Camera" / "Casts Shadow", proje anahtarı
`object_ray_visibility`. Kontrolcü `first_person.body: hidden|visible|shadow_only` (alan `body_visible` → `body` enum).
Shader'lar ajan tarafından derlendi, iki yere kondu: material_preview(+_skinned_motion), material_preview_shadow,
material_preview_depth_prepass (YENİ), _shadow_opaque, object_pick, selection_mask, solid, rayfusion_rt_shadow,
rayfusion_probe_trace(+_beta), reflection_trace, screen_gi_trace, raygen (+iki hacim aşaması, -SplitVolumeOnly).
/Zs PASS (Studio+Player): VulkanBackend_Raster, VulkanViewportBackend, ProjectManager, RtApiObjectVisibility, RtIpc,
RtIpcSecurity, PlayerCharacterController, SceneObjectRename; Studio: RtPython, scene_ui_hierarchy, GameDesignUI.
`VulkanBackend.cpp` düz betikte HEP FAIL (betik FSR `ffx_api` include yolunu çözemiyor — ortam); FidelityFX include'u
eklenmiş yanıt dosyasıyla elle PASS (bu yolla bir namespace hatası yakalandı ve düzeltildi). `audit_ipc_capabilities` OK,
descriptor 862/830.

0. **★ Derleme (Studio + Player).** Yeni başlıklar `Backend/ObjectRayVisibility.h`, `Api/RtApiRayVisibility.h` (yeni
   .cpp yok); `PlayerCharacterController.h` alanı `body_visible` → `body` (enum) — artımlı derleme yeterli olmalı ama
   eski .obj şüphesinde temiz derle. Player paketine yeni `material_preview_depth_prepass.spv` girmeli
   (`player_shader_manifest.json` güncel); Android vk11 seti APK derlemesinde yeniden üretilir.
1. **★ Hiçbir şey değişmemeli (bayraksız sahne).** Herhangi bir sahne material + rendered + RayFusion gölgesi açık:
   görüntü öncekiyle aynı, gölgeler duruyor, seçim çerçevesi/tıklama çalışıyor. Bozuksa ve nesneler YOK/kayık:
   bir shader col1.w/col2.w'yi sıfırlamadan matris kuruyor (yeni shader listede yok). Derinlik ön geçişi açıkken
   nesneler titriyor/kayboluyorsa: `material_preview_depth_prepass.spv` eksik ya da eski (ön geçiş ile ana geçiş
   `invariant` eşleşmesi bozulmuş). ★ Sessiz: RT'de **hiçbir şey** görünmüyorsa raygen maskesi yanlış derlenmiştir.
2. **Boş sahne kabul testi:** `python scripts/test/rt_object_ray_visibility_ipc.py` → material + rendered için
   both/hidden/shadow/camera parlaklıkları ve `ALL PASS`. Eşikler (0.002) ilk koşuda kalibre edilecek — FAIL'de
   dört sayıya bak: `shadow ≈ both` = arka uç bayrağı yok sayıyor (★ en sinsi: get_ray_visibility "yalnız gölge"
   der, görüntü değişmez); `shadow ≈ hidden` = gölge de gitmiş (maske 0 yazılmış).
3. **Panel:** outliner'da nesneye sağ tık → "Visible to Camera" kapat: nesne kaybolur, gölgesi kalır (material ve
   rendered). "Casts Shadow" kapat: nesne durur, gölge gider. Proje kaydet → aç: bayraklar kalır. Bozuksa ve
   açılışta bayrak kayboluyorsa: yükleme bayrakları ilk yeniden kurmadan SONRA yazıyor (ProjectManager sırası).
4. **Birinci şahıs gövde:** Minik Dünya'da kontrolcü `view first_person`, karakter "3", Body = `shadow_only` →
   Playtest: kamera gövdeyi görmez, zeminde gövde gölgesi var; Stop → gövde normal görünür (bayraklar geri yüklenir,
   `scene.get_ray_visibility` 255). Durumda `body_shadow_only_meshes` > 0.
5. **Bilinen sınırlar:** OptiX/CPU render'da yalnız-gölge nesne GÖRÜNÜR (bayraklar yok sayılır). Yalnız-gölge nesne
   AO/SSS probelarına (maske 0x01) hâlâ görünür — temas gölgesi verir, bilinçli. Kayıt ada bağlı: yeniden adlandırma bayrağı
   taşır (geri al dahil); silme kaydı TUTAR (geri almada bayrak dönsün diye) — aynı adla yeni nesne bayrağı devralır.

## ★ Birinci şahıs F1+F2 — FP görünüm + hareket hissi (Claude, 2026-12-08)

Plan + sapmalar: `docs/dev/FIRST_PERSON_CONTROLLER.md` §9. /Zs PASS (Studio+Player: controller, JoltWorld, InputMap,
RtApiGame, GameRuntime, GameDesign, PlayerGameSettings, PlayerMain; Studio: GameDesignUI, RtPythonGame).
`audit_ipc_capabilities` OK, descriptor 860/828. **Bütün yeni hareket varsayılanları eski davranış** (ivme 0 = anlık,
coyote/tampon 0, `crouch_height` 0 = kapalı) — 3. madde bunun kabulü.

0. **★ TAM derleme + yapı uyarısı.** Yaygın header/struct düzeni değişti: `PlayerInputBindings.h` (enum'a `Jump`, `Crouch`
   — dizi boyu değişti), `VirtualInputQueue.h` (`crouch`), `JoltWorld.h` (`JoltCharacterStep::allow_air_jump`,
   `JoltCharacterState::jumped`, `setCharacterCapsule`), `PlayerCharacterController.h`, `InputMap.h`. Artımlı derleme eski
   .obj bırakırsa **erişim ihlali / bağlama tuşları kayık** görünür — kod hatası sanma, önce temiz derle.
1. **✔ CANLI PASS 11/11 (2026-12-08, boş sahne).** Ölçülen: iniş 6.05 m/s (√2gh = 6.26; %3 düşük, yere yapışma/ayrık adım),
   göz 1.650, fov 75.00, eğim 17.19° (0.3 rad) kamera ile birebir, zıplama tepe +1.23 m (v=5 → 1.27), tünelde a=6.5 m'de kalkış
   reddi, 17.8 m'de kalktı. Aynı derlemede `rt_player_character_movement_ipc.py` FP ayarıyla (karaktersiz) 6/6 PASS.
   Test dersleri: yerdeki karakterin bildirdiği düşey hız −g·dt ≈ −0.16 m/s (sıfır değil); kuyrukta bekleyen uzun komutun
   arkasına eklenen `look_delta` geç uygulanır → `replace=True`. Tekrar koşmak için:
   `python scripts/test/rt_character_controller_fp_ipc.py` → `ALL PASS` (iniş hızı ≈ 6.26 m/s,
   göz = ayak + 1.65, fov 75, kamera eğimi status ile 0.1° içinde, zıplama, tünelde kalkış reddi). Görmen gereken: her satır PASS.
   Bozuksa: `fov` FAIL → `camera.vfov` değil `fov` okunuyor (panel/çekirdek ayrışması); `crouch_blocked` FAIL içeride
   → `SetShape` must-fit sızma payı geniş; iniş hızı ~0 → `character.landed` hızı yere değdikten sonra okunuyor.
2. **Panel:** Game Design → Player Character & Camera → *View* (Third person / First person). FP'de *First-person camera*
   bölümü (eye height, crouch eye, FOV, pitch min/max, body visible), 3. şahıs bölümü gizli; *Movement feel*, *Crouch*,
   *Gamepad* bölümleri. Bağlamalarda **Jump** (Space) ve **Crouch** (C) satırları. Değiştir → Apply → `controller.status` aynı.
3. **✔ CANLI PASS (2026-12-08, `adventure/input_acceptance/Minik_Dunya.rtp`, kaydedilmedi):** `rt_player_character_movement_ipc.py`
   3. şahıs 6/6 (yürü 1.35 m, zıpla +0.99 m, duvar kayması, 0.3 m basamak, kenar düşüşü), `rt_game_virtual_input_ipc.py
   --exercise-disposable` 5/5. `rt_game_input_bindings_ipc.py --exercise-disposable` (elle, gerçek tuş) **ARALIKLI FAIL — AÇIK:**
   4 koşudan 2'si "old W binding moved the character" ile kaldı. Uzanma-animasyonu yarışı tahmini YANLIŞ çıktı (kamera durma
   beklemesi eklendikten sonra da kaldı). Editör WASD uçuşu değil (`studioPlayerOwnsCamera()` Playtest boyunca true). Test
   artık FAIL'de karakter ayağı / kamera göz / hedef hareketini ayrı yazıyor: ayak hareket ettiyse W karakteri sürüyor (bağlama
   hatası), yalnız kamera hareket ettiyse rig/çarpışma. Teşhisli sürümle 3/3 PASS, hata yakalanamadı (toplam 7 koşu, 2 FAIL). ★ Bu partiden önce de aralıklı mıydı bilinmiyor; kalırsa çıktıdaki "W diagnostics" satırlarına bak.
   **★ Davranış aynı (asıl regresyon).** Minik Dünya / atölye 3. şahıs: yürü-koş-zıpla F0'daki gibi; `rt_player_character_movement_ipc.py`,
   `rt_game_input_bindings_ipc.py`, `rt_game_virtual_input_ipc.py` PASS. ★ Sessiz makul sonuç: zıplama artık **Jump eylemi**
   (eskiden kodda sabit Space). Space'i başka eyleme bağlamış eski profilde varsayılan Space düşer → zıplama "çalışmıyor"
   gibi görünür ama hata yok; o profilde Jump'a tuş ata.
4. **FP elle (Studio Playtest + Player):** View=First person, karakter boş bırakılabilir. Fare tuşsuz bakar (göreli fare),
   yukarı/aşağı ±89°. Karakter seçiliyse gövde gizli (★ gölgesi de gider — F3'e kadar bilinen). C ile çömel, alçak tavan
   altında bırakınca kalkmamalı. `ground_accel` 40 / `air_control` .3 / `coyote_time_s` .1 ver: kenardan düşerken kısa
   süre zıplanabilmeli. Gamepad: sol çubuk yürü, sağ çubuk bak, A zıpla, B çömel, L3 koş.
5. **Playtest Stop:** kamera FOV'u Playtest öncesine dönmeli (`StudioPlayerState` vfov/fov). Dönmüyorsa ★ sessiz: sahne 75°'de kalır.
6. **Olaylar:** kural/ses tarafında `character.jumped`, `character.landed` (value = düşüş hızı), `character.crouched`
   (1/0), `character.footstep` (`footstep_stride` > 0 iken). Hiç gelmiyorsa `Game::postEvent` tüketicisi kare döngüsünde değil.

## ★ Birinci şahıs F0 — `PlayerCharacterController` + RTP `character_controller` (Claude, 2026-12-08)

Plan: `docs/dev/FIRST_PERSON_CONTROLLER.md`. **Davranış değişmemeli** — bu parti yalnız ad, şema ve panel.
`PlayerThirdPersonController.*` → `Core/PlayerCharacterController.*` (git mv); kamera durumu `ThirdPersonRigState`'e ayrıldı;
config `third_person{distance,height,shoulder,smoothing}` alt nesnesi; JSON okuyucuları tip denetimli (yanlış tip artık abort değil,
okunur hata). IPC alanları: `controller.status.third_person_controller` → `character_controller`, `game.playtest.third_person_ready`
→ `character_ready`, `game.player_camera.third_person_enabled` → `character_controller_enabled`, Player viewer status
`third_person` → `character_controller`, `observe.checks` `from_source third_person_spawn` → `character_spawn`.
`audit_ipc_capabilities.py` OK, `audit_player_includes.py` 772/772, **/Zs PASS** (Studio+Player, 13 dosya). Yerel Minik Dünya
projeleri (7 RTP + 1 `.controller.json`, `local_assets/minik_dunya/adventure/*`) göçürüldü, yanlarında `.bak`.

0. **★ TAM derleme, Studio + Player.** Dosya adı değişti (vcxproj×2, Player filters, `player_sources.cmake` güncel). Header
   `Core/PlayerCharacterController.h` yeni ad; eski `PlayerThirdPersonController.obj` artığı linkte çift tanım verirse
   `x64/Release/**/PlayerThirdPersonController.obj` silinmeli. Link hatası "unresolved thirdPersonController" = bir TU eski
   header'ı kullanıyor (grep sıfır dönmeli).
1. **Göç önce.** `python scripts/dev/migrate_character_controller.py <proje klasörü>` (kuru koşu) → listeyi gör, sonra `--write`
   (yanına `.bak`). Göçmemiş proje açılınca SceneLog: `game_design.third_person_controller was renamed to character_controller`
   ve karakter **yok** — ★ sessiz makul sonuç: sahne açılır, kamera serbest kalır, hata yalnız logda. Karakter yoksa önce logu oku.
2. **Studio paneli** (Game Design → Player Character & Camera): "Enable player character"; yeni katlanır bölümler
   *Third-person camera* (Distance/Height/Shoulder/Smoothing), *Look* (Invert Y, sensitivity), *Movement & collision*
   (kapsül, zıplama, çekim, eğim, basamak, yere yapışma), *Reach animation* (reach > 0 iken). Değiştir → Apply →
   `controller.status` aynı değeri döner, proje kaydedip açınca kalır. Bozuksa: alan JSON'a yazılmıyor ya da aralık farklı.
3. **Davranış aynı (asıl kabul).** Minik Dünya ve atölye (göçten sonra): Studio Playtest + Player'da yürü/koş/zıpla, kamera
   omuzdan aynı mesafede, duvara yaklaşınca kamera içeri girer. `rt_minik_dunya_player_ipc.py`,
   `rt_player_character_movement_ipc.py`, `rt_game_input_bindings_ipc.py`, `rt_game_virtual_input_ipc.py` PASS.
   Kamera farklıysa: `third_person` alt nesnesi okunmuyor (varsayılan 4 m / 1.6 m'ye düştü) — ★ sessiz, sahne yine "çalışır".
4. **Eski düz alan reddi.** `game.session controller.configure {"camera_distance": 3, ...}` → hata
   `camera_distance moved to third_person...`; `{"enabled": "yes"}` → `enabled must be a boolean` (uygulama ÇÖKMEMELİ).
5. Playtest eject/possess, `game.playtest status.character_ready`, `observe.checks reachable_from_spawn` (`from_source: character_spawn`).

## ★ Motor borç partisi — adım 5: Core'daki balon/gizli-nesne sızıntıları modül kancalarına (Claude, 2026-12-06)

**Sonuç (2026-12-07, kullanıcı TAM derlemesi, Studio 00:10 / Player 00:03 exe):**
- ✔ 1 `game.modules` Studio + Player: `paint` 5 yeni kanca, `operator_prefix hidden`, `goal.reached` kayıtlı, `coverage.threshold` yok.
- ✔ 2 `rt_hidden_game_objects_ipc.py --player` PASS; `status.hidden_objects.count == game.hidden.status.count`; bilinmeyen `game.nope.x` → "Unknown operator operation".
- ✔ 3 `rt_player_operator_ipc.py` PASS. (a) balon fikstürü (autostart true): `game.start/reset` demo yanıtı; (b) balonsuz `E:
t_kssets_test.rtp`:
  `{"mode":"scene_viewer","ok":true}`. Not: Minik Dünya da hazır balon demosu taşıyor → orada da demo sahiplenir (eskisiyle aynı).
  autostart=false yolu (`--check-manual-demo`) koşulmadı: o ayarlı bir sahne yok.
- ✔ 5 `agent.get_state_summary` → `runtime.simulation.module_publishes = 489`, `wet_paint_publishes` yok.
- ✔ 6 `hidden_pictures_oval_toys.rtp` (dist): `13_Park_Playhouse` geçici `blocks_player` yapıldı; modülün doğrudan yolu
  `[2.74,0,-0.35] → z −1.613`; motor kancası üzerinden `input.set_body_poses` ile içerideki beden AYNI değere itildi (tüm iskelet),
  dışarıdaki beden `[-3,0.65,3]` hiç oynamadı. (Sahnenin kendi tasarımında gizli nesne 0 — engel testte eklendi, proje değişimiyle silindi.)
- ✔ 7 `tools/perception_bridge/ipc_contract_probe.py` Player balon fikstürü: **29/29 PASS** (`timer_cycle`, `metric_goal_triggers_early_final` dahil).
  Ön koşul: fikstür oturum taşımıyor → önce `game.session configure {"duration_seconds":180}`. Studio'da: `coverage_goal` →
  `unknown_session_config_field`, kötü/fazla `goal` alanı reddedildi, varsayılan `goal: null`, raporlanmayan metrik oyunu bitirmedi.
  Studio'da oturum saati yalnız canlı/Play'de ilerler (zamanlayıcı orada `playing`'de kalır — beklenen).
- ☐ Elle: 4 (fare ile balon tut/bırak, F8/F9), video/derinlik kartının engelden kaçması (görsel), Studio Game Design
  "End on metric goal" alanları, 9 (modülsüz paket).

Not: `docs/dev/GAME_MODULE_BOUNDARY.md` §"Adım 5". IPC adları ve yanıt alanları aynı; tek ad değişikliği
`wet_paint_publishes` → `module_publishes`. Shader yok. **/Zs PASS** (Studio+Player): GameModule, BodyPoseRuntime,
PlayerOperator, RtApiGame, RuntimeSceneViewer, AppFrame (kartlar), PaintGameModule, PaintPlayerInput, BalloonPlayerInput,
HiddenPlayerCollision. `audit_ipc_capabilities.py` OK. Derlenmedi, canlı koşulmadı.

0. **★ TAM derleme, Studio + Player.** `include/Game/GameSession.h` (üyeler) ve `include/Game/GameModule.h` içindeki `ModuleHooks` struct'ı büyüdü
   (5 kanca + 2 string) ve neredeyse her oyun TU'su onu içeriyor. Artımlı derleme eski `.obj` bırakırsa
   kanca çağrısı yanlış ofsete gider: **erişim ihlali / rastgele çökme kod hatası değil, bayat obj'dir** →
   Temizle + Yeniden derle. Yeni başlık `Game/PlayerPresence.h` (cpp yok). Taşınan dosya:
   `Core/PlayerBalloonInput.*` → `Paint/BalloonPlayerInput.*` (vcxproj/filters/cmake güncel).
   - Bozuksa: `PlayerBalloonInput.cpp bulunamadı` → vcxproj eski; `queuePlayerBalloonInput` tanımsız → namespace (`Paint::`).
1. **`game.modules` (Studio ve Player, balon projesiyle):** `paint` kaydının `phases` listesinde
   `session_command`, `operator_command`, `operator_status`, `constrain_player_anchor`, `reset_player_anchors`;
   `operator_prefix = "hidden"`, `operator_status_key = "hidden_objects"`.
   - Bozuksa: `installOperatorHooks` çağrılmıyor (`PaintGameModule.cpp` kayıt sonu).
2. **`scripts/test/rt_hidden_game_objects_ipc.py`** (yerel betik): `player.operator game.hidden.status` sayısı ve
   operatör `status.hidden_objects.count` eşit.
   - Bozuksa: `game.hidden.*` "Unknown operator operation" → önek yönlendirmesi; `hidden_objects` alanı yok → `operator_status`.
3. **`scripts/test/rt_player_operator_ipc.py`** — iki projede: (a) balon odası: `game.start` demo yanıtı döner,
   autostart kapalı projede rastgele patlatma BAŞLAMAZ; (b) balonsuz proje (Minik Dünya / boş): `game.start`
   `mode: scene_viewer` ya da oturum yanıtı döner, hata DEĞİL.
   - Bozuksa (a): `session_command` `handled` vermiyor; (b) hata dönüyorsa modül hazırlanmamış demoyu sahiplenmiş.
4. **Player'da balon girdisi (elle, 1 dk):** fareyle balon tut/taşı/bırak, F8 boyayı temizler, F9 odayı sıfırlar.
   - Bozuksa: `route_input/flush_input` hâlâ bağlı mı (`PaintPlayerInput.cpp`); taşıma sonrası yalnız namespace değişti.
5. **`scripts/test/rt_player_wet_paint_room_ipc.py`** (iki kopya güncel): rapordaki `runtime_publishes` > 0.
   - Bozuksa `None`: viewer status'ta `module_publishes` yok → eski exe.
6. **★ SİNSİ — beden/kart çapası gizli engellerde.** Gizli-nesne sahnesinde `blocks_player` açık bir nesnenin
   içine düşen bir beden pozu gönder (`body.set` / algı köprüsü) ve `body` status'unda pelvis'in kutunun DIŞINA
   kaydığını gör; video kart / derinlik kartı da engelin içine girmemeli.
   - Bozuksa: hiçbir hata olmaz, çocuk/kart engelin içinden geçer — **makul görünür, kimse bug diye raporlamaz.**
     `Game::constrainPlayerAnchor` hiçbir modülü çağırmıyorsa `paint` modülü bu projede etkin değil
     (`game.modules` → `enabled`) ya da kanca kayıtlı değil. Not: bu kanca, operatör kancalarından farklı olarak
     **yalnız etkin modüllerde** çalışır (gizli nesne tasarımı `paint`'i otomatik etkinleştirir).
7. **Oturum metrik hedefi (adım 6), Studio boş sahne:** `game.session` `configure {"duration_seconds": 30,
   "goal": {"metric": "coverage", "at_least": 0.001}}` → `start` → `paint.wet_dab` → durum `finale`'ye 5 s içinde geçer,
   `events["goal.reached"] == 1`, `metrics.coverage > 0`, `goal_reached: true`. Tek komut:
   `tools/perception_bridge/ipc_contract_probe.py` (güncellendi). `coverage_goal` gönderilirse
   `unknown_session_config_field` hatası BEKLENİR.
   - Bozuksa: `goal.reached` sayılmıyor ama finale geliyor → olay kayıt listesinde değil (`GameModule.cpp` core olayları);
     hiç finale yok → `metrics` boş (paint modülü etkin değil ya da `sample_metrics` 0,5 s'de bir).
8. **★ SİNSİ — hedefsiz oturum artık erken BİTMEZ.** Eskiden her oturum varsayılan `coverage_goal 0,65` taşıyordu:
   `paint` modülü `coverage` raporladığı her projede oyun %65 boyamada süre dolmadan finale'ye geçerdi. Artık `goal`
   verilmezse yalnız süre. (Taranan kayıtlı projelerin hiçbirinde boyama + `game_session` birlikte yoktu; kiosk oturumu
   IPC ile kuruluyorsa `goal`'u oraya ekleyin.)
   Boyama odası kiosk oturumu erken bitişe dayanıyorsa projede `goal` açıkça yazılmalı (Studio Game Design →
   Game session → "End on metric goal").
   - Bozuksa: hata yok, oyun sadece daha uzun sürer — kimse bug diye raporlamaz.
9. **(İsteğe bağlı) modülsüz derleme:** `scripts/package_player.ps1` açık paket ya da
   `RT_HAS_BALLOON_GAME_MODULE=0` ile Player: `PlayerOperator`, `BodyPoseRuntime`, kartlar artık hiç `Paint/`
   balon başlığı içermiyor; derlenmeli ve `game.start` çekirdek oturuma düşmeli.

### Derleme/kabul bekleyen oyun motoru + Player partileri (2026-12-06 dökümü)

Kaynak: `AJAN_KOORDINASYON.md` §3 ve notların durum satırları. "Sonraki not PASS diyor" olanlar kapalı sayıldı.
**Açık (sonraki kayıt yok):**
- 4 sütun canlı oyun paketi (sparse MAC push const, `density_relaxation_s`, `liquid_stride<=4`) — AJAN:916.
- Play SIGABRT düzeltmesi (`BalloonBodyProxy.h`, `state.config` null) — AJAN:964.
- 3B hediye paketi `BalloonGiftBox` + Studio playtest taşıma — AJAN:958; Studio playtest girdi yönlendirmesi — AJAN:960.
- `enabled_modules` addon sistemi + Rules v1/v2 UI temizliği — AJAN:962 (kapsamı belirsiz bir 6/6 PASS var).
- Beden vekili tur 2 + kamera eşleme — bu dosyada aşağıda; `PLAYER_BODY_PROXY.md:3` "C++ derlenmedi".
- Park yaşamı/kuş/kapı, çiçek BLAS refit, ambiyans, kelebek sınırı (2026-12-05/06, Antigravity/Codex) — AJAN:835–887.
- Android yayın/cihaz kabulü, `hud_insets` köprüsü — AJAN:947–956.
- Faz 3 son kaynak partisi (blueprint abort düzeltmesi artımlı Studio bekliyor) — NEXT eski bölüm, ROADMAP:55.
**Durum metni çelişkili (doğrula, sonra notu düzelt):** OYUNDA G0–G2 gövde başlıkları "derlenmedi" (AJAN:919 toplu
PASS, madde kanıtı yok); `GAME_RUNTIME_ROADMAP.md:56` "Faz 4 başladı" ama AJAN:1000 "Faz 4 kapandı";
Tech Plan Faz 1.1 "canlı PASS" ama 2026-11-30 denetimi çürüttü (kapanış partileri sonra PASS).


## ★ Player / playtest sıvı splat görünümü (Claude, 2026-12-02)

**Sonuç:** madde 1–2 ✔ CANLI (kullanıcı: RayFusion + tam RT akış doğrulandı). 3+5 ✔ kullanıcı: balon sahnesi,
parçacıklar iki kez çizilmedi. Bütçe sınırı ✔ canlı (500k → %1 pay → 495k'da durur, 60 s sabit).
Skin regresyonu ✔ canlı (`E:\rt_k\skin_animation.rtp`, 2 mixamo karakter, 68 kemik, Player continuous, 6 sn pencere):
raster 56 Hz / advance 0,76 ms; tam RT 58 Hz / advance 1,24 ms / render 0,07 ms, ~58 RT karesi/sn, animasyon
~58 güncelleme/sn — vsync'e (≈17,2 ms) bağlı, RT'de takılma yok.
**A/B ✔ (pacing_hz=0, continuous, aynı sahne, 2×8 sn RT):** ESKİ `dist` exe RT 85,8/85,9 Hz, advance 11,21/11,18 ms;
YENİ `x64/Release` exe RT 84,4/84,5 Hz, advance 11,08/11,16 ms → advance aynı. Hz farkı (~%1,7) sunum maliyeti:
eski pencere sunmuyordu (present 0,0 ms), yeni öndeydi (present ~0,4 ms). Raster 887 vs 812 Hz, aynı sebep.
Not (önceden var, bu partiyle ilgisiz): skinned sahnede tam RT'de advance ~11 ms/kare — `updateSceneGeometry`
hızlı yolundaki `drainInFlightTraces` + skinning; büyük kısmı GPU izini beklemek olabilir, ölçülmedi.
Açık: 4 (splat sahnesinde maliyet ölçümü).

**Ne değişti:** Player `syncDomainFluidParticleInstances` + `syncFluidFoamRenderInstances`'ı hiç çağırmıyordu
(Studio bunları UI döngüsünde `syncParticleRenderInstances` içinden çalıştırıyor). Splat (Particles) modundaki
sıvı/Matter domain'i tam maliyetle simüle ediliyor ama instance grubu hiç oluşmuyordu → raster'da da RT'de de görüntü
yok; GPU küre vekili de grup kimliğine bağlı olduğu için onu da atlıyordu. Studio playtest'i aynı yere düşüyordu
(`syncParticleRenderInstances(false)` sıvı köprülerine ulaşmadan dönüyor). Dosyalar: `Core/RuntimeSceneViewer.cpp`
(`advance` içinde sim adımından hemen sonra), `UI/scene_ui.cpp` (playtest dalı). Derleme: Studio + Player artımlı, shader yok.

Canlı bulgu (eski Player, `E:\rt_k\cikolata.rtp`): Matter domain 188 000 parçacık, `render_mode=particles`,
`particle_draws=0`, `vdb_volumes=0`, ilerletme ~200 ms/kare (≈5 FPS) — maliyet var, görüntü yok.

1. **Player'da çikolata görünüyor (Material/RayFusion).** `cikolata.rtp`'yi aç: akış küre/splat olarak görünür ve akar.
   *Görünmüyorsa:* Player logunda `Created group '[FluidDomParticles] … D0'` var mı bak. Yoksa köprü erken dönüyor
   (`g_viewport_rebuild_in_progress` takılı olabilir); varsa sorun raster yeniden kurulumunda.
2. **Rendered (RT) katmanında da görünüyor VE AKIYOR.** `viewport.set_presentation_tier` ile RT'ye geç. *Görünmüyorsa:*
   grup `rendered_rt_excluded=true` (görünüm planı splat demiyor) ya da RT geometri yeniden kurulumu tetiklenmedi.
   ★ **Tur 2 (2026-12-02):** ilk düzeltmeden sonra RayFusion akışı çizdi, ama tam RT'de görüntü ilk kurulumda DONDU
   (canlı: saat 594→603 tik ilerliyor, `raster_rebuilds` sabit). Sebep: Player RT hareketinde yalnız
   `updateSceneGeometry` çağırıyordu; onun hızlı yolu TLAS'ı önbellekteki listeden yeniler, prosedürel küre bulutunu ve
   InstanceManager gruplarını okumaz. `updateInstanceTransforms` çağırmak ÇÖZÜM DEĞİL (waitIdle + eşleme yeniden kurulumu;
   skin animasyonlarında bu yüzden kaçınılmıştı). Bunun yerine `VulkanBackend.cpp::updateSceneGeometry` hızlı yoluna,
   iz zaten boşaltıldıktan sonra yalnız `updateProceduralSphereCloud` eklendi (bulut yoksa maliyet sıfır; kapasite
   taşarsa `m_topology_dirty` → bir sonraki çağrıda tam kurulum). Player artık yalnız `updateSceneGeometry` çağırıyor.
   *Hâlâ donuyorsa:* küre bulutu hiç kurulmamış olabilir (`m_foamSphereBlasIndex` yok — splat ilk RT kurulumunda boştu;
   bu yol bulutu SIFIRDAN kurmaz, ancak tam kurulum kurar) ya da `shouldUseProceduralSpherePath` kapalı ve splat üçgen
   mesh örneği olarak çiziliyor (mesh splat/köpük örnekleri bu hızlı yolda HÂLÂ tazelenmiyor — bilinen sınır).
   ★ Sinsi: Studio Rendered + skin animasyonu + splat sıvı birlikteyse bulut karede iki kez güncellenir
   (`updateSceneGeometry` + `updateInstanceTransforms`); doğru ama gereksiz maliyet.
   Kullanıcı belirtisi (eski binary): RT görüntüsü donuk; pencereden çıkıp geri gelince birikmiş çikolata görünüyor.
   Açıklama: odak dışında Player render ETMEZ ama sim ilerler; havuz büyüyünce yapısal değişiklik → bir sonraki
   render'da tam RT kurulumu → güncel konumlar bir kez görünür. Düzeltme sonrası odakta da sürekli akmalı.
   **Skin regresyonu:** splat'sız skinned sahnede Studio Rendered ve Player RT kare süresi değişmemeli.
3. **Studio'da playtest başlat/durdur:** splat domain'i playtest sırasında kaybolmamalı. Boya damlaları (parçacık sistemi)
   **ikinci kez** çizilmemeli — 4×62k havuz meselesi yalnız parçacık sistemlerindeydi ve o çöküş korunuyor.
4. **Maliyet:** `player.display` → `advance_ms_avg` önceki ~200 ms'den belirgin artmamalı; `perf.list` içinde
   `player.advance.fluid_splat_instances`'a bak. 188k parçacıkta CPU köprüsü birkaç ms ise normal (Studio da aynısını ödüyor).
   ★ **Sinsi durum:** akış görünür ama her karede donup takılır → yapısal değişiklik her karede tam raster yeniden kurulum
   yapıyordur (`raster_rebuilds` sayacı kare sayısıyla birlikte artıyorsa bu). Normalde yalnız `raster_refits`/transform yolu artmalı.
5. **Boyama Odası regresyonu:** balon sahnesi eskisi gibi açılır, damlalar ve ıslak boya değişmez, FPS düşmez.

SurfaceSDF ve sis görünümleri ayrı yoldan (saatteki `syncSimulationRenderVolumes` → hacim tablosu) yayınlanıyor;
bu partide değişmedi, ayrıca canlı doğrulanmadı.

## ★ Gerçek kurulum testi — kamera eşleme + beden vekili (Claude, 2026-12-01 gece)

**Kim için:** sahada (AVM / hedef salon) kurulumu yapan ve test eden kişi. Sırayla yapın; her madde bir öncekinin
sonucuna güvenir. Derleme: Studio + Player artımlı (shader değişikliği yok). Notlar:
`docs/dev/PLAYER_CAMERA_MATCH.md`, `docs/dev/PLAYER_BODY_PROXY.md`.

**A. Kurulum (derlemeden önce de yapılabilir)**
1. Kamera 1,2–2,0 m yükseklikte, aşağı eğik, düz (yana yatık değil), sabit. Oyun alanının tamamı ve **ayaklar ön kenarda
   bile** görüntüde. *Yanlışsa:* ayaklar kesilince takip kalçadan tahmin eder, derinlik zıplar.
2. Zeminde metreyle ölçülmüş, köşeleri bantlı bir dikdörtgen; panelde **gerçek ölçüsü** girilir. Dikdörtgen görüntü
   yüksekliğinin **en az %30'unu** (tercihen üçte birinden fazlasını) kaplamalı.
3. Panel → Kamera → "Kamera kurulum rehberi"ni açıp okuyun; köşeleri işaretleyin, ızgara zemine oturana kadar sürükleyin, kaydedin.

**B. Kalibrasyon kontrolü (panel, kaydettikten hemen sonra — derlenmiş yeni Player)**
4. "KALİBRASYON KONTROLÜ" bölümü görünür: tahmini kamera yüksekliği, aşağı bakış açısı, görüş açısı, derinlik hassasiyeti.
   - **Kamera yüksekliği gerçeğine ±15 cm yakın olmalı** (metreyle ölçün). *Uzaksa:* girilen ölçü ya da köşeler yanlış —
     kamera eşleme de yanlış olur. ★ En sinsi durum: uyarı çıkmaz ama yükseklik 20–40 cm yanlıştır (ör. dikdörtgen
     tam dik açılı değil); her şey "biraz kaymış" görünür ve kimse bunu kalibrasyona bağlamaz.
   - Derinlik hassasiyeti arkada **≤ 2–3 cm/piksel** olmalı. Değilse arka kenarı görüntüde yukarı taşıyın.
   - Uyarı satırı varsa önce onu düzeltin. Görüş açısı uyarısında lens açısını girin (telefon ~45–55°, web kamerası 40–50°).
5. Geliştirici notu: aynı hesap çevrimdışı `python scripts/test/check_floor_camera_pose.py <kalibrasyon.json>`.

**C. Kamera eşleme**
6. "Sahne kamerası = gerçek kamera" açık, takibi başlatın: oyun görüntüsü gerçek kameranın açısından görünür; kartın ayakları
   zemine oturur, kart boyu balonlara göre doğru. Takibi durdurun → oyunun kendi kamerası geri gelir.
   *Bozuksa:* görüntü hiç değişmiyorsa panelde kırmızı "uygulanmadı" satırını okuyun (`player.operator status →
   camera_match.error`); kamera ters/yanlış yöne bakıyorsa köşe adları (ön = kameraya yakın kenar) yanlış.
7. Ayna modu açıkken de 6 tekrar: sağa adım ekranda sağa, kart zemine oturuyor.
8. Oyun değiştirip geri dönün, takip durdurup başlatın: kamera her seferinde doğru yere gelir, oyunlar birbirinin
   kamerasını almaz.

**D. Oyun (beden vekili)**
9. Kimlik sabit: 10 s durun → `input.body_poses` kişi id'si değişmez.
10. Kart balonların arasında: önündeki balon kartı örter, arkadakini kart örter.
11. Açık el hareketsiz balonun içinde 20 s: patlamaz. Hızlı vuruş (Dokun ve patlat modu): patlar. Yavaş itme: balon kayar,
    yerine yavaşça döner. Ayarlar panelde "Patlatma hızı" (1,8 m/s).
12. Tut ve taşı modunda iki elle tutup sürükleme çalışır; elleri açınca bırakır.
13. Zeminde kişinin gölgesi; kart ortamın ışığını alır (karanlık köşede koyu, kırmızı balonların yanında hafif kırmızı).
    Güç: "Kamera kartına sahne ışığı" (0 = ham görüntü). Prob alanı kapalıysa kart değişmez (hata değil).
14. Panel Türkçe seçiliyken bütün yeni alanlar Türkçe.

**Rapor için:** `player.operator status` (`camera_match`, `calibration_summary`, `camera.outside/rejected`),
`paint.wet_demo status` (`body_proxy`: `pops`, `unsteady_skips`, `reach_skips`, `physics.restarts`; `body_interaction.grabs`),
`input.body_proxies` (`steady`, `jumps`).

## ★ Beden vekili TUR 2 (Claude, 2026-12-01 akşam) — ilk canlı denemeden sonra, DERLENMEDİ

İlk canlı deneme (iVCam telefon kamerası, Player 19:52 derlemesi): gölge VAR, gövde balonları itiyor, aşırı sıçrama yok.
Ama: (a) açık, hareketsiz el balonu patlattı, (b) iki elle tutuş HİÇ olmadı, (c) kart hiç balon arkasına girmedi,
(d) yeni panel alanları Türkçe seçiliyken İngilizce. Canlı IPC ölçümü kökleri gösterdi:
- **Kişi kimliği ~0,3 s'de bir yenileniyordu** (5 s'de 307→315): takipçi pelvisin 0,9 m'lik tek kare sıçramasını 9 m/s hız sanıp
  tahmini kapıdan dışarı atıyordu. Her yeni kimlikte tutuş zamanlayıcısı ve vekil sıfırlandı → `grabs 0`.
- Hareketsiz bilek: yanal σ 30 cm, derinlik σ 58 cm, 0,1 s'de ~8,5 cm; vekil ön kol hızı medyan 0,8, tepe 4 m/s; `capped_steps` 12 s'de 774.
  14 patlamanın hepsi vekil ön koldan (`taps 0`).
- Operatör kamerası köprüyü `synthetic_depth`'siz başlatıyordu → Player 2D EKRAN kartını her şeyin üstüne çiziyordu
  (derinlikli kart yalnız komut satırındaydı). Derinlik verisi doğruydu (pelvis z −2,0…−2,6, balonlar −1,0…−3,5).

Düzeltmeler: `tracking.py` (hız yumuşatma + 2,5 m/s tavan, tek iz/tek kişi 2 m kapı; yeni birim testi), `operator_camera.py`
(`synthetic_depth=0.0` → derinlik testli düz kart). **Bu ikisi Python: derleme gerekmez, `dist/RayTrophiPlayer/perception/bridge`'e de kondu;
panelden kamerayı kapat-aç yeter.** C++: pelvis tek örnekte > `jump_reset_m` (0,5 m) sıçrarsa vekil yeni yerde yeniden doğar
(sensör kemikler de "sakinleşir" — önceden sensör ön kol balonun içinde doğup 4 m/s'lik sahte vuruşla patlatıyordu);
patlatma = temas hızı ≥ eşik **ve** elin kendi süzülmüş uç hızı ≥ eşik **ve** kişi oturmuş **ve** o balon bu kişinin tutmaya
uzandığı balon değil; varsayılan `body_pop_speed` 1,2 → **1,8**; süzgeç varsayılanları 0,04/0,12 → 0,06/0,20.
Çeviri: 13 anahtar `assets/i18n/{en,tr}.json` (repo + dist) — Player yeniden açılınca görünür.

Kontroller (sırayla):
1. **Kimlik sürekliliği (derlemesiz, şimdi):** kamerayı yeniden başlat, 10 s dur → `input.body_poses` kişi kimliği SABİT.
   *Bozuksa:* köprü eski kopyadan çalışıyor (Player `dist/.../perception/bridge` okuyor).
2. **Kart derinliği (derlemesiz):** önündeki balon kartı örter, arkadaki balonu kart örter. *Bozuksa:* 2D kart hâlâ çiziliyor
   (`player.display video_card` true ama köprü depth haritasına yazmıyor → köprü yeniden başlamadı).
3. **Türkçe panel:** Beden kontrolü altında "Patlatma hızı / Neyle patlar / Eller balonu iter", Balon fiziği altında
   "Balonlar ara sıra düşsün".
4. (derleme sonrası) Hareketsiz açık el 20 s balonun içinde: patlamaz; `paint.wet_demo status → body_proxy.unsteady_skips`
   / `reach_skips` sayaçları gürültünün yutulduğunu gösterir. ★ Sinsi olan: hiç patlamıyorsa (hızlı vuruş da) eşik
   çok yüksek ya da `steady` hiç true olmuyor — `input.body_proxies` → `steady`, `jumps`.
5. (derleme sonrası) Tut ve taşı modunda iki elle tutuş: `body_interaction.grabs` artar, balon sürüklenir.
6. Ardından aşağıdaki ilk turun 1–9. maddeleri (kabul betiği dahil).

## ★ Beden vekili V1–V3 (Claude, 2026-12-01) — yazıldı, `/Zs` 16 dosya Studio+Player PASS, audit OK, DERLENMEDİ

Not: `docs/dev/PLAYER_BODY_PROXY.md`. **Studio + Player ARTIMLI** derleme (3 yeni `.cpp`, vcxproj'lar ve
`player_sources.cmake` üretildi). Shader'lar (`material_preview_frag`, `material_preview_covered`,
`player_depth_card`) **zaten derlendi**, `source/shaders` + `x64/Release/shaders` + `shaders_vk11`.
Eski exe + yeni shader güvenli (gölge `sceneFlags` bit7'ye bağlı, kart tonu 0 = tonsuz) — ama kabul yeni exe ister.
Testler BOŞ/atılabilir sahnede (balon demosu hazır, mesh balonlu): betik demo config'ini değiştirip geri yükler.

1. **IPC yüzeyi (saniyeler).** `input.body_proxy_config {}` → 7 alanlı config; `input.body_proxies` → `persons: []`;
   `paint.wet_demo body_proxy {}` → `physics`, `pops`, `pushes`… alanları.
   *Bozuksa:* "unknown method" = eski exe ya da dispatch kaydı eksik; "capability" hatası = `RtIpcSecurity`/Player politikası.
2. **Beden kontrolü açılınca Jolt kuruluyor.** `jolt_motion:false` hazırlanmış demoda `paint.wet_demo body {enabled:true}` →
   status `jolt_motion.enabled = true`, `body_proxy.physics.enabled = true`; kapatınca ikisi de false (jolt_motion istenmediyse).
   *Bozuksa:* `syncBodyControlMotion` çağrılmıyor; balonlar betik animasyonunda kalır, vekil hiçbir şeye değmez.
3. **Süzülme görünümü (gözle, 30 s).** Kimse yokken Jolt balonları yerinde asılı, `float_amplitude` kadar yavaşça iner-kalkar;
   periyodik "bırakıp düşme" YOK. `jolt_drop_cycle:true` → eski düşüş geri gelir.
   *Bozuksa:* bob yok = `setMotionStyle` uygulanmıyor (configure/prepare yolu); balonlar tavana kaçıyorsa bob hızı işareti.
4. **Kabul betiği:** `python scripts/test/rt_body_proxy_ipc.py --run` (Player: `--player`). 6 madde PASS.
   - #1 şekil: 10 kemik, kafa ucu ≤1 cm, boy ≈1,24 m.
   - ★ **#2 en sinsi:** duran (gürültülü) çocuğun yanındaki balon **< 2 cm** oynar. Geçmezse balonlar çocuğun yanında
     hafifçe kayar/titrer — "rüzgâr" sanılır, kimse bug diye raporlamaz. Bakılacak: derinlik süzgeci, `max_speed_m_s`,
     sensör→katı geçişi (`settled`).
   - #3 yürüyerek itme > 0,3 m, patlamaz. *Bozuksa* temas yok: kapsül yaratılmıyor (`physics.bodies` 0) ya da sensör kalmış.
   - #4 hızlı (2,5 m/s) ön kol patlatır, yavaş (0,6) patlatmaz. *Bozuksa:* `closing_speed` işareti/birimi; `last_pop_bone`
     ön kol değilse kemik maskesi yanlış.
   - #5 1 m bilek sıçraması `capped_steps` artırır, patlatmaz. *Bozuksa:* ışınlanma yolu (setBodyTransform) hâlâ kullanılıyor.
   - #6 balonun içinde yeniden beliren kişi balonu fırlatmaz/patlatmaz (`settled` artar).
5. **Taşıma regresyonu:** `python scripts/test/rt_balloon_body_ipc.py --run --exercise-disposable` hâlâ PASS
   (carry modunda eller sensör → iki elli tutuş oluşur). *Bozuksa:* `hand_contact` auto taşıma modunda katı kalmış;
   eller balonu 0,12 s dolmadan itip kaçırıyor.
6. **Gölge (gözle, Player RayFusion).** Sahte kişi (betiğin #2 pozu, `hold`) sahnede dururken zeminde kapsül gölgesi görünür,
   kişi yürüyünce gölge onu izler; poz temizlenince gölge kalkar. RT Shadow açık ve kapalı (atlas) ikisinde de.
   Android/vk11'de de görünmeli. *Bozuksa:* hiç gölge yok = `sceneFlags` bit7 yazılmıyor ya da `recordBodyCapsuleShadows`
   HDR geçişi dışında; kare kare titreşen/çizgili gölge = SSBO yazımı ile okuma arası bariyer.
   ★ Sessiz başarısızlık: gölge **yalnız doğrudan ışığı** keser — güneşsiz, yalnız ortam ışıklı sahnede gölge görmemek beklenen.
7. **Kare maliyeti.** Gölgeli ve gölgesiz (poz yok) `perf` farkı küçük olmalı (64 kapsül sınırı, ışık başına).
   Android tablette ayrıca ölç. *Bozuksa:* kapsül döngüsü her ışıkta tam koşuyor — kişi başı sınırlayıcı küre eklenmeli.
8. **Kart tonu (gözle, prob alanı açık).** Kırmızı balonların yanında kart hafifçe kırmızıya döner, 0,5 s'de yumuşak;
   `input.body_proxy_config {card_ambient_tint:0}` → tonsuz. Prob alanı kapalıyken kart değişmez (hata değil).
   *Bozuksa:* kart kararıyor/siyah = itme şeridi okunuşu (ton − 1 kodlaması) ters.
9. **Panel.** Player operatör paneli → Body controls altında Pop speed / What pops / Hands push balloons; Balloon physics
   altında "Balloons sometimes drop". Değiştirince demo yeniden hazırlanmaz (balonlar yerinde kalır).
   Studio Game Design'da aynı dört alan; tasarım kaydet/aç sonrası korunur.
   *Bozuksa:* kaydetme sonrası alanlar varsayılana dönüyorsa `draftConfig` onları taşımıyor.

## ★ Parti 3 canlı tur (Claude, 2026-11-30 gece — Studio 20:14 / Player 20:10 TAM derleme)

Regresyon (Studio): physics_runtime, playtest_restore, rules_v2_hud, design_undo, game_flow, observe, systems_bridge **hepsi PASS**.
Player (audio_acceptance/Macera projeleriyle): observe, flow (+ projesiz kütüphane ekranından gerçek `scene.load`), bridge, rules_v2_hud **PASS**.
`msf.ignite` **PASS** (MSF'siz sahnede açık hata; Oak küp 293 → 1158 K; süresi dolan field silinir). Şimşek: argüman/kapalı hataları PASS,
tetikleme OK dönüyor ama **flaş görünmüyordu** → aşağıda B.

**✔ Player 20:55 derlemesi:** A CANLI PASS — `rt_player_character_planet_ipc.py` (audio_acceptance/Minik_Dunya.rtp, radyal):
configure canlıya ulaştı, gezegende 2,04 m yürüdü, yarıçap 7,009 → 6,975 m (yüzeyde), zıplama tepe 0,98 m, iniş on_ground.
Player regresyonları (observe, flow — yürüyüş dahil —, bridge, rules_v2_hud, virtual_input) PASS.
**Studio henüz yeniden derlenmedi (exe 20:14):** B (şimşek) ve C (`timeline.set_range`) Studio tarafında bekliyor →
`python scripts/test/rt_world_oneshot_ipc.py`.
**✔ Yapıldı (2026-11-30 gece, derlenmedi, `/Zs` PASS):** `kinematic_snap` yolu ve `movement` alanı SİLİNDİ — kontrolcü her zaman
Jolt karakteri. JSON'da `movement` gelirse açık hata ("movement was removed…"); `local_assets` altında bu anahtarı taşıyan proje yok.
`ground_snap` kaldı (= stick_to_floor). Status'ta `movement` yok, `on_ground`/`velocity` hep dolu.
**✔ 2026-11-30 21:2x canlı (Studio 21:13):** `rt_world_oneshot_ipc.py` **9/9 PASS** (şimşek bulut saati donukken görünür, `timeline.set_range`).
Düz sahne karakter testi **6/6 PASS** — yerleşme, yürüme 1,37 m/s, zıplama +0,99 m, duvar boyu kayma kayıpsız (1,16 m), 0,3 m basamak, kenardan düşme —
audio_acceptance karakteriyle (radyal ayar test süresince kaldırılıyor). ⚠ Studio 21:13 ikilisi `PlayerThirdPersonController.obj`'yi 21:00:57'de,
yani silme bitmeden (21:02) derlemiş: çalışan Studio hâlâ iki modlu; test `movement:"character"` ile karakter yolunu koştu (silmeden sonra kalan yol).
**✔ Eski hareket yolu kaldırıldıktan sonra canlı kabul (2026-11-30).** İki test de `movement` anahtarı verilmeden
`audio_acceptance/Minik_Dunya.rtp` ile çalıştırıldı.

- **Studio Release x64 21:46 — 6/6 PASS** (`rt_player_character_movement_ipc.py`). İki ilgili `.obj` 21:43'te yeniden derlendi.
  Başlangıçta yere yerleşme, ileri yürüyüş (1,37 m), zıplama (+0,99 m) ve iniş, duvar boyunca kayma,
  0,30 m basamağa çıkma ve kenardan düşme geçti. Test geçici düz zemin kurdu. Sonunda Studio boş sahneye döndü.
- **Player Release x64 21:32 — 5/5 PASS** (`rt_player_character_planet_ipc.py`). Kontrolcü ayarı canlıya uygulandı.
  Karakter 2,04 m yürüdü, yüzeyde kaldı (yarıçap 7,009 → 6,975 m), 0,994 m sıçradı ve yere indi.
  Kabul sahnesi Player'da açık kaldı.

Kabul projesi kaydedilmedi.

Test düzeltmeleri: Studio odak dışındayken sanal girdi yoksa kontrolcüyü askıya alıyor → bekleme sırasında sıfır hareket enjekte; çapraz girdi normalize
(duvar eşiği 0,6 m); kenar yürüyüşü ölçülen hızdan.
Regresyon: `rt_player_character_planet_ipc.py`, `rt_game_virtual_input_ipc.py --player`, `rt_game_flow_ipc.py --player`.

**Artımlı derleme bekleyen (yalnız .cpp + `RtApi.h`'ye bir satır):**
- **A. `controller.configure` Player'da canlıya hiç ulaşmıyordu** — yalnız authored belgeye yazıyor, canlı kontrolcü proje açılışında
  hazırlanıyor; proje yeniden açılınca da dosyadan sıfırlanıyor. Artık Player'da kontrolcü hazırsa hemen yeniden uygulanır
  (oyuncu spawn'a döner), yanıt `applied` alanıyla nerede uygulandığını söyler (Studio: Playtest başlangıcında).
  Doğrula: Player'da `audio_acceptance/Minik_Dunya.rtp` açıkken `python scripts/test/rt_player_character_planet_ipc.py`
  → Canlı uygulama, yürüyüş, yüzeyde kalma (yarıçap sapması < 0,15 m), zıplama ve iniş yukarıdaki 21:32 derlemesinde doğrulandı.
- **B. Zorlanan şimşek bulut saati dururken görünmüyordu** (`CloudLightningParams.h`: pozlama penceresi `[age-shutter, age]`, age=0 → pulse 0).
  Zorlanan vuruşta örnek yaşları 0'a kırpılıyor. Saat donukken yalnız öncü (leader) fazı görünür; tam flaş için timeline oynamalı.
- **C. `timeline.set_frame` aralık dışını sessizce uca kırpıyordu** (yeni projede 250 kare = 10,4 s bulut saati). Artık açık hata;
  yeni IPC/Python **`timeline.set_range {start_frame, end_frame}`** (authored aralık). Doğrula: `python scripts/test/rt_world_oneshot_ipc.py` ALL PASS.

Ayrıca bulundu (önceden var, dokunulmadı): `world.set_clouds storms.enabled=true`, `storms.derive_from_climate=true` iken **sessizce yok sayılıyor**
(çağrı OK, alan false kalıyor) — iklim sahipliği belirtilmeli ya da çağrı hata vermeli. `render.set_settings` bilinmeyen anahtarları sessizce yok sayıyor.
Not: `adventure/Minik_Dunya_Macera.rtp` (28 Kasım) hiç `game_design` taşımıyor — kontrolcülü kopyalar `adventure/*_acceptance/Minik_Dunya.rtp`.

## Parti 3 (Claude, 2026-11-30 gece) — yazıldı, `/Zs` Studio+Player PASS, audit OK, DERLENMEDİ

**⚠ TAM derleme.** Header/struct değişti: `RtApi.h` (`msfIgnite`), `JoltWorld.h` (karakter API), `PlayerThirdPersonController.h`
(config alanları: `movement`, `jump_speed`, `gravity`, `max_slope_deg`, `step_height` — yaygın struct), `LightningStrike.h`,
`CloudLightningParams.h` (yalnız satır içi mantık; GPU struct düzeni aynı).

Kapsam: (a) `entity.move` `position` ve **Mover** artık DÜNYA konumu (final = current × base; eskiden base ötelemesi olan nesne
kayık giderdi); (b) Studio Playtest 60 Hz tempo (Player varsayılanı; eskiden odakta sınırsız ~1,8 kHz); (c) `JPH::CharacterVirtual`
hareket yolu — **geçici bayrak** `controller.movement: "character"` (varsayılan `kinematic_snap` değişmedi): yerçekimi, zıplama,
duvarda kayma, basamak (0,4 m), eğim sınırı, kenardan düşme, hareketli zemin hızı; `game.input_inject action:"jump"`;
(d) `msf.ignite` (geçici Thermal field, yarıçap içinde) + IPC/Python/kural aksiyonu; (e) `world.trigger_lightning` (tek vuruş,
`rate_per_minute=0` iken de) + kural aksiyonu `weather.trigger_lightning`.

15. **Mover/entity.move dünya konumu.** `python scripts/test/rt_playtest_restore_ipc.py` PASS kalmalı (delta kipi). Ek elle:
    ötelemesi olan içe aktarılmış bir nesneye `entity.move position:[0,1,0]` → `scene.get_world_transform` tam (0,1,0).
    ★ Sinsi: Mover'lı bir platform artık Paths overlay'indeki çizgiyle ÇAKIŞMALI; eskiden kayıksa bu düzeltmedir, regresyon değil.
16. **Studio Playtest temposu.** `game.trace` start → 2 s → read: kare sayısı ≈120 (60 Hz), `dt` ≈ 0,0167. Bozuksa: sayılar
    binlerdeyse tempo dalına girilmiyor (tier1/tier2 değil mi?).
17. **`python scripts/test/rt_player_character_movement_ipc.py`** — karakterli bir sahne gerekir (rigli karakter + klipler), yoksa SKIP.
    Yerleşme, ileri yürüme, zıplama (y artar sonra iner), duvar boyu kayma, 0,3 m basamağa çıkış, kenardan düşme.
    ★ Sinsi: karakter 2–5 cm havada ya da gömülü (CharacterVirtual padding 0,02 vs eski kSkin 0,025) — testler yakalamaz, gözle bak.
    **Minik Dünya (radyal/gezegen) bu yolda HİÇ denenmedi** — önce düz sahnede kabul, sonra gezegende `movement:"character"`.
18. **`python scripts/test/rt_world_oneshot_ipc.py`** — boş sahnede `msf.ignite` açık hata; matter domain + Oak küp ısınır (>100 K),
    süresi dolan field silinir; storm preset + rate 0 → `world.trigger_lightning` sonrası `world.cloud_stats` aktif şerit.
    Bilinen: zorlanan vuruş gök gürültüsü sesini sürmüyor; duraklatılmış timeline'da şimşek görünmez.

Kabul sonrası iş: `movement` varsayılanını `character` yap ve `kinematic_snap` yolunu SİL (kodda 2026-11-30 TODO).

## ★ Canlı tur sonucu (Claude, 2026-11-30 akşam — TAM derleme 14:49 Studio / 14:55 Player)

Studio (boş proje) ve Player (Minik_Dunya_Macera) üzerinde koşuldu:

| Test | Studio | Player |
|---|---|---|
| `game.modules` 12 aksiyon + 2 olay | PASS | — |
| `rt_physics_runtime_ipc.py` | 1 FAIL → düzeltildi (aşağıda), diğerleri PASS | — |
| `rt_observe_invariants_ipc.py` | PASS | PASS |
| `rt_playtest_restore_ipc.py` | **PASS 9/9** (test okuyucusu düzeltildi) | — |
| `rt_game_design_undo_ipc.py` | PASS | — |
| `rt_game_flow_ipc.py` | PASS (test düzeltildi) | PASS + **gerçek `scene.load`, persistent korundu** |
| `rt_game_studio_systems_bridge_ipc.py` | PASS | PASS |
| `rt_game_rules_v2_hud_ipc.py` | **FAIL** delayed_done → düzeltildi | PASS |

**✔ 2026-11-30 19:23 artımlı derleme sonrası (Studio): A ve B CANLI PASS** — `rt_physics_runtime_ipc` ALL PASSED (motor menteşeyi
döndürüyor), `rt_game_rules_v2_hud_ipc` ALL PASSED; restore/undo/flow/observe/bridge yeniden PASS. Rules/HUD testi yeni Stop anlamına
göre güncellendi: runtime toast'ları Stop'tan ÖNCE okunuyor, Stop sonrası Blackboard Play öncesi değere (10) dönüyor (Player'da 35).
Player bu derlemeyle yeniden denenmedi (önceki derlemede 4/4 + gerçek scene.load PASS; A/B Player'a da girer).

**Artımlı derleme bekleyen iki düzeltme (yalnız .cpp) — yukarıda kapandı:**
- **A. `GameRuntime.cpp` — iki saat karışıyordu.** Dış olaylar (`game.post_event`) ve beden temas olayları `Input::bodyPoses().seconds()`
  ile damgalanıyordu, Rules v2 `delay_ms` kuyruğu ise kare başına 0,25 s'ye kırpılan `runtime_clock_s` ile boşaltılıyor. Herhangi
  bir uzun karede (proje açma, Playtest başlangıcı) beden saati öne kaçıyor → gecikmeli aksiyon **sonsuza dek bekliyor**
  (`rules_v2 status` → `pending_delayed: 1`, kural tetiklenmiş). Artık olaylar oyun saatiyle damgalanıyor.
  Doğrula: `python scripts/test/rt_game_rules_v2_hud_ipc.py` (Studio) PASS.
- **B. `JoltWorld.cpp` — eklemle bağlı gövdeler birbiriyle çarpışmıyor** (Unity `enableCollision=false` varsayılanı; `OnContactValidate`).
  Ölçüm: tabana değen menteşe motorla 0,5 s'de 0,04 rad, dünyaya bağlı temassız menteşe 1,2 rad (sınır). Doğrula:
  `python scripts/test/rt_physics_runtime_ipc.py` PASS.

Test düzeltmeleri (ürün değil): physics testi motor açısını adımlarla **aynı batch'te** okuyor (kare döngüsü IPC `physics.step`'i geri
alıyor); restore testi `scene.get_world_transform` okuyor (`get_transform` yalnız authored `base`); trace testi tampon taşmasını
hata değil hesap tutarlılığı (`count + dropped == cursor`) olarak denetliyor.

Yeni gözlemler (açık): (1) `entity.move` `position` kipi `Transform::current` ötelemesini yazıyor; `base`'in ötelemesi varsa mutlak konum
VERMEZ (final = current × base) — `delta` doğru. (2) Studio Playtest boş sahnede bir koşuda ~1,8 kHz döndü (0,5 ms kare), sonraki koşuda
~23 Hz — kare sınırı yok mu, ölçülmeli (CPU yakar). (3) Görsel/panel maddeleri (5, 9, 14) ve yürüyen karakterli trace bu turda
denenmedi (karakter yok).

## Faz 1 kapanış partisi (Claude, 2026-11-30) — denetim: `GAME_ENGINE_V2_AUDIT_2026_11_30.md`

**⚠ TAM derleme (Studio + Player).** Yaygın struct düzeni değişti: `Game::Event` (+`other`), `RigidBodySystem`
(+`constraints_`, `eventSerial`), `ModuleHooks` (+`draw_runtime_overlay`), `TriggerVolumeComponent` (+`detect_bodies`).
Artımlı derleme eski `.obj` bırakır; ilk karede erişim ihlali görürsen kod hatası değil, budur.

Kapsam: Jolt eklemleri (fixed/hinge/slider/distance + motor), sensör giriş/çıkış, `overlapSphere`, gerçek `addImpulse`;
`physics.*` 8 IPC/Python metodu; `physics.impact` + sensör `zone.*` olayları; `TriggerVolume.detect_bodies`; 10 yeni kural
aksiyonu (`entity.spawn/despawn`, `anim.*`, `audio.signal`, `sim.*`, `weather.set_climate`, `physics.set_constraint_motor`);
`observe` 3 invariant + `observe.snapshot` + `agent.get_diagnostics`; eklemlerin `.rtp` kaydı + Rigid Body → **Joints** sekmesi;
Paint HUD çağrısı çekirdekten modül kancasına; Studio Playtest'te rüzgâr oyun saatiyle.

1. **Statik (derlemeden önce de geçer).** `python scripts/audit_ipc_capabilities.py` → `OK`.
   Bozuksa: dispatch ile descriptor/yetki aynası ayrışmış; `python scripts/gen_ipc_descriptors.py` sonra tekrar.
2. **Açılış + modül kaydı.** Boş sahne, `game.modules`: `game.core` aksiyonlarında `entity.spawn`, `entity.despawn`,
   `anim.set_param`, `anim.trigger`, `audio.signal`, `sim.emit_burst`, `sim.set_force_field`, `weather.set_climate`,
   `physics.set_constraint_motor`; olaylarda `physics.impact`; `paint` kancalarında Player'da `draw_runtime_overlay`.
   Bozuksa: `GameCoreActionsWorld.cpp` derlemeye girmemiş (vcxproj) — aksiyonlar kural doğrulamasında reddedilir.
3. **`python scripts/test/rt_physics_runtime_ipc.py`** (Studio, boş sahne). Hinge ekle/listele/motor/sil, impulse J ve 2J
   oranı, `set_velocity`, `raycast`, `overlap_sphere`, 12 hatalı girdi **hata döner, abort etmez**.
   Bozuksa: motor açısı değişmiyorsa eklem canlı kurulmamış (`list_constraints[].live=false` → gövde adı eşleşmiyor).
4. **`python scripts/test/rt_observe_invariants_ipc.py`** ve `--player`. `reachable_from_spawn` sonucunda
   `method: straight_line_ground_probe`; `light_luminance_ok` kare yoksa `not_measured` (ihlal değil).
   ★ Sinsi: `ok=true` ama `not_measured` içinde her şey var → hiçbir şey ölçülmemiş; `results`'a bak.
5. **Eklem kaydı (panel).** Bir kutu seç → Rigid Body → **Joints** → Add Joint → Hinge, diğer gövde World, limit ±45°.
   Kaydet, projeyi kapat-aç, `physics.list_constraints`. Eklem yerinde olmalı, limit derece/radyan çevrimi doğru (±0.785 rad).
   ★ Sinsi: açılışta eklem **sessizce yok** → log'da `[ProjectManager]` uyarısına bak (gövde adı yeniden adlandırılmış olabilir).
6. **★ Impulse anlamı değişti.** `physics.impulse` aksiyonu ve `physics.apply_impulse` artık gerçek impuls (Δv = J/m).
   Eskiden değer doğrudan hıza ekleniyordu. Minik Dünya / mevcut `game_design` kurallarında impulse kullanan varsa
   ağır cisimler artık **çok az** itilir. ★ Sinsi: "itme zayıf" bir ayar sorunu gibi görünür, bug olarak raporlanmaz;
   eski davranış için değeri kütleyle çarp.
7. **Playtest spawn/despawn geri yüklemesi.** Kural: bir olayda `entity.despawn` bir kutu; Playtest'te tetikle (kutu kaybolur,
   içinden geçilir), Stop → kutu geri görünür **ve çarpışır**. `entity.spawn` (Studio; prefab kütüphanesi) → Stop → yaratılan silinir.
   ★ Sinsi: Stop sonrası kutu görünür ama **collider yok** (rb.enabled geri dönmemiş) — oyuncu içinden geçer, hata yok.
   Not: `entity.move` / `entity.set_visible` / Mover hâlâ yazılan sahneyi kalıcı değiştiriyor (genel Playtest sahne geri
   yüklemesi YOK — ayrı iş, denetim notu §4).
8. **Fizik olayları → kurallar.** Kural `physics.impact` → `hud.toast`; bir kutuyu yere düşür → toast + `game.rules_v2` tetik
   sayacı artar. `TriggerVolume` (`detect_bodies: true`) olan bir plakaya kutu it → `on_enter_event` olayının `other`'ı kutunun adı.
   Bozuksa: olay her karede tekrar ediyorsa `eventSerial` kontrolü çalışmıyor; hiç gelmiyorsa contact capture açılmamış.
9. **Studio Playtest rüzgârı.** Foliage'lı bir sahnede timeline durdurulmuşken Playtest başlat → otlar sallanmalı (Player gibi).
   Bozuksa: sallanma yalnız timeline oynarken → `Main.cpp` rüzgâr koşulu render bloğuna girmiyor.
10. **Davranış değişikliği: dinamik sensörler artık kinematik gövdeleri görür** (`mCollideKinematicVsNonDynamic`). Hareketli
    platform taşıyan bir sahnede gereksiz `zone.enter` görürsen buradandır.

### Parti 2 (Claude, 2026-11-30 gece) — aynı TAM derlemeye dahil, yukarıdaki 1–10'dan SONRA

Kapsam: Playtest Stop = Play anındaki sahne (`Game/PlaytestSnapshot`), HUD/kural/bileşen/değişken düzenlemelerinde undo
(`GameDesignEditCommand`), `game.trace` (kare döngüsünde toplanan AI playtest izi), `scene.load` kuyruğu (Player gerçek yükleme,
Studio'da `deferred_in_studio`), oyun ilerleme kaydı `game.save_progress/load_progress/list_progress/delete_progress`
(+ kural aksiyonları `scene.load`, `game.save`, `game.load`), Rules v2 olay koşulunda `other`/`other_tag` + `$other`,
Joints paneli `physics.*` rtapi'sinden geçiyor, kural editöründe `target/other/other_tag` alanları.

11. **`python scripts/test/rt_playtest_restore_ipc.py --new-project`** (Studio). Kural `entity.move` + `set_visible` + `light.set` +
    `entity.despawn` → Playtest → olay → değişti → Stop → hepsi Play anındaki değerlerine döndü; status `snapshot.last_restore` sayıları.
    ★ Sinsi: Stop sonrası görünüm doğru ama **kaydet-aç** sonrası nesne kaymış → restore yalnız GPU tarafını yenilemiş, transform değil;
    `scene.object_info` ile transformu oku. Fizik gövdeleri `resetRuntime(true)` ile oluşturuldukları poza döner.
12. **`python scripts/test/rt_game_design_undo_ipc.py`** (Studio). HUD set_widget / rules_v2 configure / components authored.patch →
    undo → redo. `undo_description` "HUD: …" gibi etiket göstermeli. Playtest sırasında bileşen undo'su bilerek reddedilir (WARN).
13. **`python scripts/test/rt_game_flow_ipc.py`** ve `--player`. trace start → input_inject → read: kayıt > 0, oyuncu konumu değişti;
    save/list/load/delete progress roundtrip; geçersiz slot hata; Studio `scene.load` → `deferred_in_studio`. Player'da gerçek seviye
    geçişi: `--player --scene <ikinci.rtp>` → persistent değişken yükleme sonrası korunmuş olmalı.
    ★ Sinsi: yeni sahnenin `game_design.variables.persistent` varsayılanı canlı değeri ezerse ilerleme "sıfırlanır" ve oyun hatasız
    görünür — testteki persistent sayaç kontrolü bunu yakalar. Kayıtlar `SDL_GetPrefPath("RayTrophi", <proje>)/saves/`.
14. **Kural editörü:** Game Tools → Gameplay Rules → bir `zone.enter` koşulunda Target/Other/Other tag alanları görünür, Apply sonrası
    `game.rules_v2 status` JSON'unda yazılı. Joints panelinde DragFloat sürüklerken eklem her karede yeniden kurulmamalı (bırakınca uygulanır).

Yazılmadı (bilerek): `msf.ignite`, `weather.trigger_lightning` (tek vuruş servisi yok), `scene.load` (ortak "sonraki karede yükle"
kuyruğu yok), `JoltCharacterVirtual`, `game.bot_step`, Rules v2'de `other` koşulu, `TriggerVolume.detect_bodies` panelde JSON bileşen editöründen. Çok alt adımlı karede yalnız son fizik adımının olayları görülür.

---

## Codex — önceki parti başlığı

> **Durum:** CANLI — 2026-11-29: Faz 3 kabulü sonrası parti. Kapsam: blueprint abort düzeltmesi, akıllı FSR/SVGF (Player), raster FSR düşük render ölçeği, skinned AS frustum/ekran önceliği, WorldBlueprint YAML, basınç plakası çökme görseli ve yeni prefablar. Kod yazıldı, `/Zs` Studio ve Player bayraklarıyla PASS. **Derlenmedi, canlı çalıştırılmadı.** Önceki sürüm `NEXT_BUILD_CHECKS_2026_11_29_GAME_V2.md` (ARŞİV).

## Faz 5 — Game Design ve HUD Canvas kabulü

**İlk canlı tur (2026-11-30):** Studio ve Player HUD/Rules IPC testi geçti.
Canlı Blackboard bağlama, taslak ölçü değişikliği ve mesaj zamanlaması
doğrulandı. Geniş pencerede Game Editors alt dock'un üstünde yüzüyordu
ve sağ Inspector kesiliyordu. Dar pencerede Inspector sekmesi göründü
ancak alt panel taşmaya devam etti.

Test edilen Release x64 ikililerinin SHA-256 değerleri:

- Studio `19A43871F64B21D9E69B062F191E4B49FE9A49358723093A031FA470F5A99CB4`
- Player `C58C68842C06A46D9CEA24BCB18762E6C5B216DA924AEFDB5C6D9BA7A212BFE6`

Alt dock hedefi kaydedilmiş bölünmüş düzenlerde yaprak düğümden seçilecek
ve yüzen paneller ana pencerenin çalışma alanında tutulacak şekilde
düzeltildi. Studio Release x64 artımlı derlemesinden sonra mevcut
oturumda `View → Game Tools → Reset Game Layout` ile yeni yerleşimi uygula.
%100/%150 dock matrisi, HUD tuval etkileşimleri ve mesajların görsel
Playtest karşılaştırması kapanış için bekliyor.

**Artımlı Studio canlı turu (2026-11-30):** Studio SHA-256
`0EB006CA17ADD00E4B7E7E5ECC2931559083BB1E48B70D4CBF13F2D24BB29EAE`.
Reset sonrası geniş ve yarım ekran pencerede Game Editors, Timeline ile
aynı alt dock'a oturdu. Genişte sağ Inspector, darda Inspector sekmesi
göründü. Fit kapatıldığında Zoom girdisi açıldı. Farklı zoom değerinin
uygulanması, kaydırma ve %150 dar/geniş turu henüz doğrulanmadı.

Playtest'te 10 saniyelik geçici mesaj ile saydamlık, dikey hareket ve
giriş ölçeği gözlendi. Tam pencere ankrajı mesajı dar düzende sol
panelin üzerine taşıdı. Studio Playtest HUD'u artık merkezi viewport
dikdörtgenine göre yerleştiriliyor ve orada kırpılıyor. Yeni Studio
Release x64 derlemesinde dar Playtest viewport'unda mesajın panel
üzerine taşmadığını, ardından kalan Fit/Zoom ve DPI matrisini doğrula.

1. **İkili doğrulaması.** `x64/Release/RayTrophiStudio.exe` ve
   `x64/Release/RayTrophiPlayer.exe` dosyalarının zamanını ve SHA-256
   değerini kaydet. Açık süreçlerin bu çıktılardan çalıştığını doğrula.
2. **Studio ve Player IPC.** Depo kökünden, uygulamaların dışında çalıştır.
   Bu test HUD, kurallar ve sahne Blackboard verisini değiştirir.

   ```powershell
   python scripts/test/rt_game_rules_v2_hud_ipc.py
   python scripts/test/rt_game_rules_v2_hud_ipc.py --player
   ```

3. **Game Design dock matrisi.** Her satırda Game Design'a gir, HUD/Rules/
   Debugger sekmelerine geç, çık ve geri dön. Başlangıçta ve Reset Game
   Layout sonrasında ana viewport görünür olmalı.

   | Windows ölçeği | Geniş | Dar |
   |---|---|---|
   | %100 | Alt editör ve sağ Inspector | Alt editör ve Inspector sekmesi |
   | %150 | Alt editör ve sağ Inspector | Alt editör ve Inspector sekmesi |

   İlk kullanım ile kaydedilmiş bir düzeni ayrıca dene. Elle taşınmış
   panelleri ve seçili sekmeyi yeniden girişte kontrol et. Reset Game Layout
   komutundan sonra Timeline ve diğer çalışma alanlarını da kontrol et.
4. **HUD ve mesajlar.** Aşağıdaki kontrolleri aynı geçici sahnede tamamla.
   Gerçek mesajı Playtest sırasında `hud.toast` ile gönder ve canlı HUD'daki
   süreyi aynı süreli editör örneğiyle karşılaştır. Üç saniyelik referans
   örneğinde giriş, tam görünür bölüm ve çıkış ayrı gözlenmeli.
5. **Kapanış.** IPC, yerleşim ve HUD etkileşimleri için ayrı sonuç kaydet.
   Düzeltme yapılırsa etkilenen ikiliyi kullanıcı yeniden derler ve
   ilgili kontroller tekrarlanır.

Sağ Inspector varsayılan olarak sağa yerleştirilen bir bağlam penceresidir.
Game Editors mevcut alt dock'a yerleşir. Görsel kabulde Inspector'ın
viewport ve alt editör kontrollerini örtmediğini ayrıca doğrula.

HUD'u 16:9, 4:3 ve dikey hedeflerle dene. Hedef boyutunu ve önizleme
yüksekliğini ayrı değiştir. Fit'ten zoom'a geçip kaydır; öğenin kayıtlı
koordinatları değişmemeli. Dar inspector'da bağlama etiketini, sayısal
alanları ve Apply/Revert'i sınayıp metin hizasını ve kaydırmayı Playtest
ile karşılaştır. Bir mesaj ekle. Fade, dikey slide ve giriş ölçeğini
ayarla; oynat, duraklat, zaman çizgisinde ilerle ve süreli bir Playtest
toast'ıyla karşılaştır. Eski bir HUD belgesini aç.

Python'da `rt.hud.status(canvas_size=[960,540], message_time_s=0.5)` çıktısını
IPC ile karşılaştır. Hatalı zaman/efekt alanları kayıtlı HUD'u değiştirmeden
reddedilmeli.

## Faz 4 kapanış paketi — Windows Studio ve Player

**Durum (2026-11-30):** İlk temiz Release x64 kabulü çalıştırıldı.
Studio batch v2, YAML, boş sahnede prefab RTP roundtrip, HUD/rules ve
karakterli Playtest taşıyıcısı geçti. Temiz ZIP açılımı Release hash'iyle
eşleşti. Player kendi kütüphanesini açtı, paket içi sahne yüklemesi ve
Player HUD/rules IPC geçti. Paket ses bütünlüğü (7 dosya), algı runtime ve
model hash'i doğrulandı.

**İkinci Studio turu (2026-11-30):** Release x64 Studio 11:49:46 ikilisiyle
Minik Dünya'nın harcanabilir oturumunda tüm Faz 4 IPC duman testi geçti.
Particle proxy bulunan sahnede küre, kapsül, kutu, mesh, convex hull ve
bileşik Jolt şekilleri ile çözüm süresi doğrulandı. Outliner prefab
rozetini gösterdi ve silinen kontrol nesnesini listelemedi. AI Action Card
`Test & Verify` 0 bulgu döndürdü, `Undo AI Turn` test prefabını kaldırdı.
HUD Canvas IPC değişken güncellemesini 42 → 73 olarak gösterdi. Panelde
genişlik 220 → 300 değiştirilip Apply ile kaydedildi, IPC aynı ölçüyü okudu.
%100 DPI'da geniş dock listeyi, dar dock öğe seçicisini gösterdi.
Merkez ankrajlı HUD test öğesi sağ alt köşeden sürüklendi. Apply öncesi
kayıtlı dikdörtgen `[370, 240, 220, 60]` kaldı. Dar dock'tan Apply
sonrasında IPC sonucu `[370, 240, 330.365, 123.066]` oldu. Karşı köşe sabit.

**Güncel Player kabulü (2026-11-30):** Proxy düzeltmesini içeren Release x64
Player 12:01:52 ikilisiyle kanonik klasör ve ZIP yeniden üretildi. Release,
aktif paket ve temiz ZIP açılımı exe SHA-256 değeri
`815C6EC67D30255C9AFCC4F843909D7D6348BE0E0EC89B0C9025149A046886D6`
ile eşleşti. Temiz açılımda Gizli Resimler sahnesi 39 nesneyle yüklendi.
Modül kaydı ve Player HUD/Rules IPC geçti. Yedi ses dosyası, algı runtime'ı
ve model hash'i doğrulandı.

**Faz 4 kapandı (2026-11-30):** Windows monitör ölçeği %150 olarak doğrulandı.
Geniş HUD dock öğe listesini ve tuvali, dar dock ise öğe seçicisini gösterdi.
Dar dock'ta kaydırarak ölçülere ve Apply/Revert düğmelerine erişildi.
Dar dock'ta metin bağlama etiketi kısmen kırpılıyor. Açılır denetim görünür.

Faz 3'e ait kalan render kabulü bu belgenin sonraki bölümündedir.

1. **Derleme.** Kullanıcı, Visual Studio'da **Release | x64** ile
   **RayTrophiStudio** ve **RayTrophiPlayer** hedeflerini temiz yeniden derler.
   Paylaşılan `TriangleMesh.h`, `RtApi.h` ve oyun/simülasyon başlıklarının
   bağımlıları güncellenmeli. Çıktılar `x64/Release/RayTrophiStudio.exe`
   ve `x64/Release/RayTrophiPlayer.exe`. Dosya zamanı ve hash ile test
   edilen ikilileri kaydet. Bu Faz 4 paketi shader değişikliği içermez.
2. **Studio IPC.** Kullanıcı yeni Studio ikilisini açar. Aşağıdaki
   betikleri depo kökünden ayrı süreçte ve harcanabilir sahnede çalıştır.
   HUD testi mevcut HUD, kurallar ve Blackboard sahne kapsamını değiştirir.
   Roundtrip için yeni bir `.rtp` yolu seç. Betik yeniden açtığı sahneyi
   etkin bırakır. Başarısız bir grubun ardından önce fixture'ı yeniden yükle.

   ```powershell
   python scripts/test/rt_ui_engine_v2_smoke_ipc.py --exercise-disposable
   python scripts/test/rt_atomic_batch_v2_ipc.py
   python scripts/test/rt_blueprint_yaml_ipc.py
   python scripts/test/rt_blueprint_prefab_ipc.py --roundtrip "$env:TEMP/raytrophi-phase4-prefabs.rtp"
   python scripts/test/rt_game_rules_v2_hud_ipc.py
   ```

3. **Studio panel kabulü.** Hazır karakterli bir sahnenin kopyasında
   Play/Pause/Step/Eject/Possess/Resume/Stop, kamera devri, Render Tier,
   Ctrl+K ve Inspector'ın beş çalışma alanını doğrula. Aynı turda HUD
   taslak/bağlama/boyutlandırma, Gameplay Rules parametre düzenleme,
   AI Action Card doğrulama/geri alma, Outliner prefab kimliği, Jolt,
   Nav / Paths, trigger/grid katmanları ve Live Sim Debugger grafiklerini
   aşağıdaki ayrıntılı adımlarla kontrol et. Dar ve geniş dock'ta %100
   ve %150 UI ölçeğinde klavye/fareyle kullan. VFX şablon kartları
   ve rehberleri açılmalı. Doğrulama ekran görüntüleri geçicidir.
4. **Taşınabilir Player.** Release Player hash'i doğrulandıktan sonra tek
   kanonik paketi üret. Zip'i boş ve yazılabilir bir geçici klasöre çıkar.
   Oradaki exe'nin hash'ini Release çıktısıyla karşılaştır. Repo dışındaki
   bu çalışma dizininden Player'ı parametresiz başlat. Kütüphaneden
   Gizli Resimler sahnesini aç. Shader'lar, sesler ve algı yükü paket içinden
   erişilebilir olmalı. Canlı
   IPC'de `project.path` paket içindeki RTP'yi göstermeli. Release Player'ı
   önce kapat, böylece test tek Player pipe'ına bağlanır.

   ```powershell
   .\scripts\package_player.ps1 -Zip
   python scripts/test/check_player_package.py dist/RayTrophiPlayer
   $phase4PackageCheck = Join-Path $env:TEMP ("raytrophi-phase4-" + [guid]::NewGuid())
   Expand-Archive -LiteralPath dist/RayTrophiPlayer.zip -DestinationPath $phase4PackageCheck
   python scripts/test/check_player_package.py $phase4PackageCheck
   Get-FileHash x64/Release/RayTrophiPlayer.exe, (Join-Path $phase4PackageCheck RayTrophiPlayer.exe)
   ```

   Player açıldıktan sonra ayrı terminalde, depo kökünden çalıştır.

   ```powershell
   python scripts/test/rt_game_modules_ipc.py --player
   python scripts/test/rt_game_rules_v2_hud_ipc.py --player
   ```

   Son HUD/rules testi için harcanabilir sahne kullan. Açılış kabulünü
   sahne durumunu değiştiren testlerden önce kaydet. Normal paket ses ve
   algı yüküyle üretilir. [Player paketleme](PLAYER_PACKAGING.md)
5. **Kapanış.** IPC, panel ve taşınabilir Player sonuçlarını ayrı kaydet.
   Canlı hatayı yeniden üret, düzelt ve etkilenen kontrolleri yeniden çalıştır.
   C++ düzeltmesi gerekiyorsa kullanıcı değişen hedefi yeniden derler. Faz 4
   ancak bu üç grubun kabulünden sonra kapatılır.

## ⚠ ÖNCE OKU — Faz 3 derleme kapsamı

- **Yaygın struct değişti:** `include/Game/GameComponents.h` → `TriggerVolumeComponent` yeni alanlar aldı (`press_offset`, `press_time_s`, `press_amount`, `press_base`, `press_base_valid`). Artımlı derleme bu başlığı include eden bir `.obj`'yi eski bırakırsa oyun bileşenlerinde **erişim ihlali** görürsün. Bu kod hatası değil: o projeyi temiz yeniden derle.
- Değişen diğer başlıklar (az includer): `Viewport/SkinnedAsScheduler.h`, `Api/RtApiPresentationTier.h`, `Api/RtApiBlueprint.h`, `src/Api/RtPlayerIpcPolicy.h`, yeni `Blueprint/BlueprintYaml.h`.
- **Yeni `.cpp`:** `src/Blueprint/BlueprintYaml.cpp`. Yalnız Studio vcxproj'una eklendi; Blueprint Player'da yok.
- **Shader değişmedi.** Binding, push constant ve `VulkanBackend.h`/`IBackend.h`/`RtApi.h` düzeni aynı.
- Studio **ve** Player derlenmeli. Android `player_sources.cmake` dokunulmadı (yeni Player `.cpp` yok).

## Kontroller (sırayla)

Studio testleri boş geçici sahnede çalıştırılır. Önce başlangıç küpünü sil (`scene.delete name=Default_Cube`).

1. **Studio: `python scripts/test/rt_blueprint_prefab_ipc.py` → PASS, Studio ayakta.**
   - Görmen gereken: geçersiz patch'ler reddediliyor (`WorldBlueprint patch: path does not exist` / `test failed at`). `prefab.list` içinde `moving_platform`, `interactive_door`, `pressure_plate` var; her biri instantiate oluyor ve tek undo ile siliniyor.
   - Bozuksa: Studio kapandıysa abort sürüyor demektir (`StartupCrash.log` içinde `signal 22`, yığın için `cdb -z StartupCrashSignal.dmp`).
   - ★ Sinsi: ret maddeleri başarıyla dönüyorsa bozuk belge sessizce sahneye taşınıyor demektir.
2. **Studio: `python scripts/test/rt_blueprint_yaml_ipc.py` → PASS.** `prefab.list` içinde `mesh_quad_yaml` olmalı (vcxproj kopya glob'u `*.rtprefab.yaml`).
   - Bozuksa: `mesh_quad_yaml` yoksa `x64/Release/assets/prefabs/` altına kopyalanmamıştır. Hatalı YAML `YAML line L:C` mesajıyla reddedilmeli; Studio kapanırsa parser yolunda bir nlohmann fırlatması kalmıştır.
3. **Regresyon:** `rt_atomic_batch_v2_ipc.py`, `rt_scene_authoring_ipc.py`, `rt_phase3b_graph_domain_ipc.py` → üçü PASS (bu partiden önce PASS'ti).
4. **Studio raster FSR düşük ölçek: `python scripts/test/rt_phase3_rt_fsr_motion_ipc.py`** (MaterialPreview, hibrit katman).
   - Görmen gereken: `raster_fsr_scale` değeri quality ≈0,667, balanced ≈0,588, performance 0,500, ultra_performance ≈0,333 (±0,01); `raster_fsr_dispatches` artıyor. Logda bir kez `[RasterFSR] scene extent WxH -> display WxH` satırı.
   - Gözle (ultra_performance): görüntü ekranı dolduruyor; ızgara/gizmo titremiyor; DoF ve gizmo örtmesi geometriye oturuyor; cam kırılması arkadaki geometriyle hizalı.
   - Bozuksa: sahne sol üst köşede kalıyorsa kompozisyon ekran boyutuna çekilmemiştir. Sis/gaz yanlış yerde örtüyorsa bir pas hâlâ ekran boyutunda örnekliyordur.
   - ★ Sinsi: `raster_fsr_scale` hatasız 1,0'da kalıyor. Bu, D32 derinlik blit'i desteklenmediği için devreye giren yerel ölçek yedeği demektir; raporla.
   - **Native AA:** kalite `native_aa` iken ölçek 1,0 ve FSR gönderim sayacı artmalı.
     Ardından düşük ölçekli bir kaliteye geçince oran tekrar düşmeli. Full RT Player'da
     hareketli karelerde Native AA için FSR etkin ve render/display boyutları eşit olmalı.
5. **Studio skinned AS önceliği: `python scripts/test/rt_skinned_as_budget_ipc.py`.** Sahne `tools/perception_bridge/out/wiezzorek-two-clips.rtp`, `viewport.set_shading mode=material`, iki karakter için `rig.set_pose_view mode=animated`.
   - Görmen gereken: `min_screen_px=4096` iken `skin_refits_deferred_small` artıyor ve refit düşüyor. Kamera 180° çevrilince `skin_refits_deferred_offscreen` artıyor ve `skin_refit_peak_staleness_frames` ≤ 45. Test sonunda kamera, politika ve katman geri yükleniyor.
   - Bozuksa: refit hiç düşmüyorsa frustum/ekran boyutu kapısı çalışmıyordur. Görünür karakter takılıyorsa sınırlar çok küçük hesaplanıyordur (normalize edilmemiş ağırlıklar).
   - ★ Sinsi: ekran dışındaki karakterin görünen gölgesi ya da yansıması saniyede ~4 kez güncellenir (`max_defer_frames=15`). Kimse bunu bug diye bildirmez.
6. **Player (`--project local_assets/minik_dunya/adventure/native/Minik_Dunya.rtp`): `python scripts/test/rt_phase3_rt_fsr_motion_ipc.py --player` ve `python scripts/test/rt_render_presentation_tiers_ipc.py --player`.**
   - Görmen gereken: `[PASS] direct RT ran SVGF on a published frame` ve hibritte raster FSR ölçeği <1.
   - Bozuksa: `unsupported_in_player` dönüyorsa eski Player exe çalışıyordur (politika derlenmemiş).
   - Not: Önbellek soğukken ilk Full RT geçişi RT pipeline derlemesi yüzünden 1–2 dk donabilir.
   - RT iskelet hareketi için donanım RT destekli Player'da döngüde klip oynatan bir
     iskeletli karakter sahnesi aç. Yerel Minik Dünya örneğinde karakter `3` ve
     klip `3_Walk` kullanılabilir. Full RT'yi ısıt, sonra ayrı süreçte
     `python scripts/test/rt_phase3_rt_fsr_motion_ipc.py --player --require-skinned-motion --character 3`
     çalıştır. Bu ölçüm sırasında kamerayı elle hareket ettirme.
     `[PASS] Player skinned motion` için klip zamanı ilerlemeli, doğrudan RT kare
     sayısı ve aynı cihaz rolünde `skinned_motion_dispatches` artmalı.
7. **Player akıllı FSR/SVGF: `python scripts/test/rt_player_smart_render_ipc.py`.**
   - Görmen gereken: hibritte auto → 720/1080p desktop_balanced'da FSR kapalı, SVGF kapalı. Açık `upscale=fsr` seçimi auto'yu eziyor ve `fsr_active=true`. Full RT'de auto → FSR + SVGF çalışıyor (`direct_rt_svgf`, `direct_rt_fsr`). Panel: "Ölçekleme (FSR)", "FSR kalitesi", "RT gürültü giderici (SVGF)" seçimleri ve altında "Kullanılan: FSR …, SVGF … - gerekçe" satırı. Sunum katmanı seçimi artık `player_operator.json` dosyasına kaydediliyor.
   - Bozuksa: `smart.error` dolu geliyorsa motion AOV ya da FSR DLL reddediyordur (mesajı oku).
   - ★ Sinsi: `smart.upscale=fsr` ama `fsr_active=false`. Panelde "(inactive)" ekiyle görünür; DLL yüklenmemiştir.
8. **Basınç plakası çökmesi: `python scripts/test/rt_blueprint_prefab_ipc.py --press`.** Hazır üçüncü şahıs oyuncusu olan bir Studio sahnesi gerekiyor.
   - Görmen gereken: oyuncu içerideyken plakanın dünya Y'si 0,04 düşüyor; çıkınca 1e-5 içinde geri dönüyor.
   - Bilinen riskler: aynı nesnede `mover` ile basınç birbiriyle çakışır. Basma sırasında `set`/undo/redo yapılırsa taban kaybolur ve plaka çökük kalır. Hareketli bir ebeveynin altındaki plaka tabanı yerel uzayda yakalar.

### Player render paneli

Player'da **F2 → Ekran → Görüntüleme ve ışıklandırma** bölümünü aç. Derlemeden sonra
bunu önce elle kontrol et. IPC testleri panelin yerleşimini ölçmez.

- **Hızlı Raster:** Raster kalite, ışık modu, TAA ve DoF görünür. FSR, SVGF,
  RT gölgesi, izlemeli probe ve iskeletli RT önceliği görünmez.
- **Hibrit RT:** Raster kontrolleri ve uygun olduğunda FSR görünür.
  Native AA seçildikten sonra TAA'yı kapatıp aç. FSR'nin ön koşulu ve kayıtlı
  kalite tercihi doğru yansıtılmalı. Gelişmiş bölümdeki Hybrid RT kontrollerini doğrula.
- **Tam RT:** Başarılı sunumda FSR ve SVGF görünür. Raster seçenekleri
  gizlenir. Donanım geri dönüşünde seçilen ve etkin yollar ayrılır ve
  kontroller etkin yola uyar.
- **Otomatik ve geri dönüş:** Önceki modda seçilen kalite tercihleri modlar
  arasında gidip gelince korunmalı. Sahne ışıkları ve render sıfırlama
  erişilebilir olmalı. Türkçe ve İngilizce etiketlerini kontrol et.

**Canlı sonuç (2026-11-29, Player Release x64):** Minik Dünya'da Hızlı Raster,
Hibrit RT ve Tam RT ekranları görüldü. Hibrit'te TAA kapatıldığında FSR
kontrolleri ön koşul mesajıyla değişti. Üç Player IPC betiği geçti. Raster ve
Full RT Native AA 1,000, Balanced raster 0,587. Karakter `3` klibi ilerlerken
9 yeni iskelet hareketi gönderimi ve 9 doğrudan Full RT sunumu kaydedildi.

## Açık kalanlar (bu parti kapatmıyor)

- Durağan Player Full RT birikimi ve SVGF son kare düzeltmeleri kullanıcı
  kabulü aldı. Studio'da durağan SVGF son kare regresyonu toplu teste dahil.
- Faz 4 Studio: Üst çubuktan Playtest başlat ve `game.playtest`
  (`operation="status"`) ile `active=true` doğrula. IPC ile durdur ve üst
  çubuk etiketinin dönmesini kontrol et. Sonra Python `rt.game.playtest("start")`
  ile başlatıp üst çubuktan durdur. Hazır oyuncu profili olan sahnede editör
  kamerası geri gelmeli. Mevcut IPC regresyonu `rt_game_modules_ipc.py`.
  Faz 4 servis duman testi `python scripts/test/rt_ui_engine_v2_smoke_ipc.py`.
  Geçici sahnede `--exercise-disposable` ile bileşen ekleme, değiştirme,
  geçersiz yamanın atomik reddi ve Playtest taşıyıcısı doğrulanır. Karakterli
  sahnede Pause → Step → Eject → Possess → Resume → Stop dene. Eject'te
  kamera editöre geçmeli ve oturum açık kalmalı. Studio'da Render Tier, Ctrl+K
  ve **View → Game Tools** panellerini ayrıca elle aç. HUD sürüklemesinin
  yalnız Apply ile kayda geçtiğini ve Outliner'da kapatılan alt dalın
  kökte tekrar çıkmadığını kontrol et. Entity Components içinden beş modun
  doğru Properties sekmesini açtığını doğrula. Gameplay Rules'ta iki eylemi
  yeniden sırala, Apply et ve yeniden açınca sıralamanın korunduğunu kontrol et.
  Bir eylemde **Edit parameters** ile geçerli bir parametreyi değiştir ve
  Apply sonrasında yeniden açıp değeri doğrula. Geçersiz bir değer gönder,
  hata mesajı görünürken kaydedilmiş değerin korunduğunu doğrula. Taslak açıkken
  IPC üzerinden kuralları değiştir. Apply devre dışı kalmalı.
  Viewport Debug'da Jolt collision shapes, trigger ve grid domain katmanlarını
  ayrı ayrı açıp kamera hareketinde hizalamayı kontrol et.
  `rt_ui_engine_v2_smoke_ipc.py --exercise-disposable` döndürülmüş kutu, küre,
  kapsül, statik mesh, dinamik convex hull ve bileşik şeklin üçgenlerini kontrol
  eder. Python'da `rt.game.debug_overlay({"collider_object": "<nesne>"})`
  yanıtını IPC ile karşılaştır. Hareket ve dönüş sırasında tel kafesin gövdeyi
  izlediğini, yakın düzlemi kesen kenarların kısmen çizildiğini ve gövde
  hazırlanırken soluk sınırın göründüğünü doğrula. Yoğun bir mesh ile
  `truncated` alanını kontrol et. Dar ve geniş viewport'ta menünün
  klavye ve fareyle erişilebilirliğini doğrula.
  **Nav / Paths** için üç hedefli bir Mover oluştur. Katmanı menüden ve
  `game.debug_overlay` üzerinden aç/kapat. Python'da
  `rt.game.debug_overlay({"path_object": "<nesne>"})` çıktısını IPC ile
  karşılaştır. Playtest'te parlak etap ve ok ilerlemeyi izlemeli. Ping-pong
  dönüşünde ok tersine dönmeli. Loop davranışı için son hedef ile ilk hedef
  arasına yapay bağlantı çizilmemeli. Başka debug katmanlarıyla birlikte çalışmalı.
- Faz 4 Live Sim Debugger için Studio ve Player'ı artımlı derle. Geçici
  sahnede `python scripts/test/rt_ui_engine_v2_smoke_ipc.py --exercise-disposable`
  ile Jolt sayacının bir fizik adımından sonra arttığını doğrula. IPC
  `perf.list` ve Python `rt.perf.list()` aynı ölçümleri göstermeli.
  Ölçüm anahtarları `sim.jolt.solve`, `sim.fluid.grid`, `sim.mpm.cpu`,
  `sim.gas.grid`, `sim.gas.legacy`, `sim.hair.step`,
  `rayfusion.tlas.recorded_refresh` ve `rayfusion.tlas.sync_rebuild`.
  Gaz, MPM CPU ve hareketli groom içeren sahnelerde ilgili grafiklerin
  güncellendiğini kontrol et. Devre dışı yollar ölçüm üretmemeli.
  Paneli dar ve geniş dock'ta %100 ve %150 UI ölçeğinde aç.
  Fareyle örnek değerine bak, klavyeyle referansı değiştir, otomatik
  yenilemeyi durdur ve grafik geçmişini temizle. Geçmişi temizlemek
  motor sayaçlarını değiştirmemeli. GPU sürelerini mevcut ayrı bölümde doğrula.
  Geçici sahnede `python scripts/test/rt_atomic_batch_v2_ipc.py` ile işlem
  kimliği, daha yeni düzenleme varken ret ve redo sonrası kimliği doğrula.
  AI Action Card için geçici sahnede `ai_title` verilmiş bir batch v2
  düzenlemesi uygula ve **View → Game Tools → AI Action Card** panelini aç.
  Başlığı, çağrı sayılarını ve **Test & Verify** sonucunu kontrol et. Daha
  yeni bir düzenleme kartı gizlemeli. O düzenlemeyi geri alıp **Undo AI Turn**
  ile yalnızca etiketli batch grubunun geri alındığını doğrula.
- Faz 4 prefab kimliği için `TriangleMesh.h` ve `RtApi.h` paylaşan Studio/Player
  Windows hedeflerini temiz derle. Studio'da geçici sahnede
  `python scripts/test/rt_blueprint_prefab_ipc.py --roundtrip <yeni-test.rtp>`
  ve `python scripts/test/rt_blueprint_yaml_ipc.py` çalıştır. Roundtrip komutu
  yeni RTP'yi açık bırakır. **View → Game Tools → Outliner** içinde bir kitaplık
  prefabında `[Prefab] <id>` etiketini kontrol et. Yeniden adlandırıp çoğalt,
  kaydet ve yeniden aç. Her iki nesnede etiketi ve Python `rt.scene.objects()`
  çıktısındaki `prefab_source_id` değerini doğrula. Kimliksiz prefab ve doğrudan
  Blueprint mesh satırları rozet göstermemeli.
- Faz 4 HUD Canvas için Studio ve Player'da `HudCanvas.h` bağımlılarını yeniden
  derle. Harcanabilir sahnede `python scripts/test/rt_game_rules_v2_hud_ipc.py`
  çalıştır ve Player için `--player` ile tekrarla. Studio'da
  `rt.hud.status(canvas_size=[960, 540])["preview"]` sonucunu IPC ile karşılaştır.
  `widget` taslağı verilince `preview` değişmeli, kayıtlı `widgets` ve
  `revision` aynı kalmalı.
- HUD Canvas'ı dar ve geniş dock'ta, %100 ve %150 UI ölçeğinde aç. Fare ve
  klavyeyle öğe seç, metne Blackboard değişkeni ekle ve sayısal ölçü gir.
  Oyun çalışırken değişkenin değerini, üst sınırını ve görünürlük koşulunu
  değiştir. Metin ve ilerleme dolgusunu 16:9, 4:3 ve dikey önizlemelerde kontrol
  et. Alt sağ ve merkez ankrajlı öğeleri dört köşeden boyutlandır. Karşı köşe
  yerinde kalmalı. Esc, Revert ve Apply davranışını sınayıp kaydettikten sonra
  RTP'yi yeniden aç. Tuval editöründe düğmeye tıklamak oyun olayı üretmemeli.
  Viewport istatistikleri açıkken kartı önce merkez dock'ta, sonra yüzen
  pencere olarak istatistiklerin üstünde aç. İstatistikler kartın arkasında
  kalmalı ve kart kapandığında viewport'ta geri görünmeli.

- `crate_breakable`, `torch_ignitable`, `patrol_npc` prefabları yazılmadı. Eksik bileşen ve kancalar `WORLD_BLUEPRINT.md` içinde.
- `interactive_door` kayan kapı olarak yazıldı (mover yalnız öteleme yapıyor). Açılması için olayına bir rules_v2 `entity.move` kuralı bağlanmalı.
- Skinned AS yeni sayaçları `rayfusion.scene_as` içinde değil, yalnız `viewport.get_presentation_status` içinde (`IBackend.h`'ye dokunmamak için).


---

## Ek parti — Player beden takibi: oda ↔ sahne eşlemesi v2 (2026-11-29 gece, Claude)

> Plan: `PLAYER_BODY_ROOM_MAPPING.md`. Codex'in yukarıdaki partisinden **bağımsız**; Player
> artımlı derleme + Studio'da `BalloonPaintDemo.cpp` / `BodyPoseRuntime.cpp` yeniden derlenir.
> `/Zs` Player (PlayerOperator, PlayerOperatorCameraUI, PlayerOperatorGameUI, BalloonPaintDemo,
> PaintPlayerSettings, BodyPoseRuntime) ve Studio (BalloonPaintDemo, BodyPoseRuntime) PASS.
> **Struct değişti:** `PlayerOperatorWidgets.h` `Console` (yalnız `PlayerOperator*UI.cpp`
> include eder). Operatör panelinde erişim ihlali = eski `.obj`, o dosyaları temiz derle.
> Yeni başlık bildirimi: `Input/BodyPoseRuntime.h` `BodyPlayArea` (8 includer). Shader yok.
>
> **Python kısmı zaten canlı** (46 test PASS): uzuv yönü homografiden, alan sınırı
> (+0,5 m dışı `outside`), ayna, adım ölçeği, durumda `outside`. ⚠ Eski (v1) kalibrasyonla
> canlı çalışırken 1 × 1 m karenin 0,5 m dışına çıkan oyuncu artık **yerleştirilmez** — bu
> doğru davranış; derlemeden sonra büyük bir dikdörtgenle yeniden kalibre et.

Kurulum: Player'da balon demosu, kamera seçili. Yerde oyun alanını kaplayan ölçülü bir
dikdörtgen (ör. 2,5 × 2 m) işaretli.

1. **Eski kalibrasyon hazır sayılmıyor.** Kamera ve oda sayfası.
   - Görmen gereken: "Kayıtlı kalibrasyon: Hazır değil", *Takibi başlat* kapalı, üstüne gelince
     "Önce ... adlı köşelerle kaydedin". Hızlı kontrolde "Zemin ayarlanmadı".
   - Bozuksa: hazır görünüyorsa `calibrationReady` v1 belgeyi kabul ediyor.
2. **Adlı köşeler + sıra kontrolü.** Kamera testi → *Zemin köşelerini işaretle*.
   - Görmen gereken: "Köşe 1 / 4'e tıklayın: Ön sol" … "Arka sol". 4 köşeden sonra 0,5 m'lik
     ızgara; **ön kenar kalın** çizilir. Ön köşeleri bilerek arkaya koy → turuncu "Ön köşeler
     görüntüde arka köşelerden aşağıda olmalı", *Kalibrasyonu kaydet* kapalı.
   - Bozuksa: ızgara zemine değil havaya/yana düşüyorsa köşe adı → oda koordinatı eşlemesi
     ters (`roomToPixel`).
3. **Sürükleme.** Bir köşeye tıkla-sürükle.
   - Görmen gereken: nokta beyazlaşır, fareyi izler, ızgara canlı güncellenir; bırakınca kalır.
     Köşeden uzağa tıklama (4 köşe varken) yeni nokta eklemez.
   - ★ Sinsi: ayna açıkken sürüklenen nokta ters yöne gidiyorsa piksel↔ekran dönüşümü aynayı
     iki kez uyguluyor.
4. **Kapsama uyarısı.** Görüntü yüksekliğinin %25'inden az kaplayan bir kare işaretle → turuncu
   uyarı; büyük dikdörtgende uyarı yok. Kaydet → "Hazır". *Kayıtlı köşeleri düzenle* aynı
   noktaları geri getirir.
5. **Otomatik hizalama + oyun alanı.** Yerleşim "Oyun kamerasını izle" seçili; *Takibi başlat*.
   - Görmen gereken: panelde merkez/dönüş değerleri ve "Şu anki oyun alanı: G × D m".
     `player.operator status` → `play_area` dolu, `room_placement.auto_source = scene_camera`.
     Kameraya doğru yürü → oyunda kameraya yaklaşırsın; ayna kapalıyken sağa (kameranın
     gördüğü) adım → ekranda sağa.
   - Bozuksa: kameraya yürüyünce yana kayma → `roomPlacement` yaw formülü (atan2(−fx, −fz)).
6. **Ayna modu.** Takibi durdur, *Ayna modu* aç, yeniden başlat.
   - Görmen gereken: önizleme aynalı, kendi sağına adım → ekranda sağa, kamera kesiti de aynalı.
     Kalibrasyon "Hazır" kalır.
   - ★ Sinsi: konum aynalı ama kesit değilse (ya da tersi) çocuk kendi görüntüsüyle elini
     ters yönde görür; ikisini birlikte kontrol et.
7. **Balonlar oyun alanında.** Oyun ayarları → Beden kontrolü açık, "En yüksek balon" 1,7 (ya da
   çocuk için 1,3) → Uygula. Takip açıkken patlat.
   - Görmen gereken: `paint.wet_demo status` → `spawn_now.source = play_area`, min/max oyun
     alanının içinde, y üst sınırı = en yüksek balon. Yeni doğan balonlar senin alanında ve
     elinin yetiştiği yükseklikte. Takibi durdur → `source` `room_auto`/`config`'e döner.
   - Bozuksa: balonlar hâlâ odanın her yerindeyse `body_controls` kapalı ya da `play_area` null.
8. **Adım ölçeği.** Elle 1,5 yap → Uygula → takip: 1 m yürüyünce oyunda ~1,5 m; kollar uzamaz
   (uzanma hissi aynı). Oyun alanı boyutu 1,5 katı görünür.
9. **IPC/Python:** `rt.player.operator("calibration.save", {...corners...})` aynı reddleri verir;
   `calibration.placement {"mode": "manual", "center": [1, 0]}` → status aynı.

10. **Oranı korunan önizleme (Python canlı, panel derleme ister).** 640×480 kamera: önizlemede
    görüntü 4:3 kalır, iki yanda siyah şerit. Köşe tıklaması ve ızgara görüntüyle örtüşür.
    - ⚠ **Bu derlemeden ÖNCE kalibrasyon yapma:** worker zaten şeritli önizleme yolluyor, eski
      panel tıklamayı tüm genişliğe eşliyor → köşeler yatayda kayık kaydedilir (takip etkilenmez).
    - ★ Sinsi: ayna açıkken şeritli önizlemede sürüklenen nokta imlecin altından kayıyorsa
      `previewRect` (C++) ile `preview_rect` (Python) farklı yuvarlıyor.
11. **Kamera döndürme.** Kamera ve oda → "Kamera döndürme (derece)" 90.
    - Görmen gereken: önizleme dik (insanlar ayakta), kalibrasyon "Hazır değil" (döndürme
      kalibrasyonu düşürür). Yeniden kalibre et, takip et: konumlar doğru.
    - Bozuksa: "different resolution" hatası → `upright_size` ile panel `uprightSize` uyuşmuyor.
12. **Çözünürlük değişimi aynı oranda.** 640×480 kalibre et, 1280×960 (varsa, aynı 4:3) seç.
    - Görmen gereken: kalibrasyon "Hazır" kalır, köşeler (Kayıtlı köşeleri düzenle) aynı yerde.
      16:9 bir moda geçince "Hazır değil".

Açık kalanlar: oyun alanını `game_design`'da Studio'dan yazmak; eğimin otomatik hesabı; sahne
içinde alan çerçevesi/ayak işareti; takip açıkken kamera kilidi (`force_home`). Arkadaşın
paketine Python + C++ için `scripts/package_player.ps1` ile yeni paket.

- [ ] LW X1 — Kesilen otu kaydet/aç, 14 büyüme günü ilerlet. Ot dönmeli, removed dönmemeli. Dönmezse takvim ve scatter görünürlüğünü denetle. cut ot kuralını kullanır.

- [ ] LW X2 — Ot azaltılıp gün geçince status.population.factor düşmeli, kayıtta korunmalı. Bölgesel toplam yoğunluğa uygulanır. Tekil ölüm AnimalWorld defterinden bir kez düşer.

- [ ] LW X3 — Av yakalandığında world.changes tek kalıcı removed göstermeli. Açılışta av dönmemeli. Kovalamaca olup kayıt yoksa huntLedger bağlantısını kontrol et.

- [ ] LW X4 — Tünek ağacını kaldırınca kuş kalkmalı, arazi üstünde kalmalı, açılışta sürü korunmalı. Tünek yoksa scatter anahtarı ve kaynak yüksekliğine bak.

- [ ] LW R4 — Yakın ve uzak kuşu izle. Süzülen kanat sabit, tüneyen kapalı, uçan hareketli olmalı. Güneş gölgesini alır. Yakın kuş R8 ile ilk güneş kademesine de yazar.

- [ ] LW X5 + R5 — Eğimde izi yakından izle. Yağmurla solmalı, titreşim varsa derinlik ofsetine bak. Yüzey manuel veya auto, eğim hayvanın zemin normalinden alınır.

- [ ] LW X6 — Sivrisinek, koşan tavşan ve geyik seslerini dinle. Uzaklaşınca azalıp durdurunca susmalı. En çok sekiz ayrı kanal, giriş ve çıkış rampalı. Canlı ses sınanmadı.

- [ ] LW R6 — Studio ve Player RT'de duvar arkasını ve durağan kamerada hareketi dene. İz varsa birikim hedefini denetle. Sade siluet, yansıma ve gölge yok. CPU tonemap ve lens bozulması eşleşmesi kapsam dışı.

- [ ] LW A4 — 50 karakterden 45 uyurken anim.model sürelerini beş aktif modelle karşılaştır. Dönüşte pozu incele. Oyuncu ve fizik yapılandırmalı karakter hariç. Kamera hacmi kullanılır. Duvar arkası ayrıca elenmez.

- [ ] LW E3 — Eşya ekle, başka kaba aktar, world_source ile bırak ve al. Bitki alındıktan sonra kaydet/aç. Yığın sayısı yanlışsa world_stack_mismatch beklenir. Beklenmeyen geri dönüşte defter anahtarına bak.

- [ ] LW V2 — Boş sahnede iki kez çalıştır. LV_ nesne sayıları sabit olmalı ve dört canlı grubu etkin olmalı. İki scatter grubu dolmalı. Tür eksikse betik hata vermeli. Canlı ikinci koşu bekliyor.

- [ ] LW M1 — rt_living_budget.py çalıştır. Yükte budget_stage 1→2→3 olmalı. Öndeki hayvan kaybolmamalı. CPU ölçülür. GPU ve tam maliyet için ayrıca canlı ölçüm gerekir.

- [ ] LW K1 — Tam x64 Release sonrası Studio boş sahne ve Player RoadValley ile A1–A5 tablosunu uygula. Açılışta eksik sembol varsa proje listesini denetle. Canlı kabul açık. GPU süresi, RT örtülme, kayıt, kaynak adı ve çizim sayısı doğrulanacak.

- [ ] LW Studio boş sahnede world.time.set hour=23 ardından drive_sun=false. Saat elle güneş değişene dek 23 kalmalı. rt_world_rules.py playtest sonunda doğan nesne bırakmamalı. fauna.around ve yatan geyiğin omuz, bacak ve boynuzlarını incele.
- [ ] LW Player RoadValley sabit kamerada rt_spawn_draw_rows.py <tam_kaynak_adı> ile on turda başlangıç çizim sayısına dönüşü ve günlükte kaynak adını doğrula. Tam sandık griyse malzeme eşlemesini incele.
- [ ] LW Player saat 13,8 civarında 5 saniye arayla konum ve steps toplamını karşılaştır. 56° arazide tavşan olmamalı. Kalan bireylerin ayakları zemine oturmalı. H6/H7 için bulguları Antigravity'ye ilet.

## Işınlı gölge açıkken tanrı ışınları (2026-12-26, Claude)

1. RoadValley, ışınlı gölge AÇIK, güneşe ve ağaca bak: hüzmeler ağaç arkasında kesilmeli, kapalıyken görünenle aynı olmalı.
   Toz hiç yoksa: `world.light_volume.get` → `sun_shadow` = `none` ise haritalar hâlâ çizilmiyor.
2. `viewport.rt_shadow` → `ready` true, `rays` > 0, `cascades_replaced` = 0 (ışık hacmi açık). `world.light_volume` kapalıyken
   yeniden 3 olmalı; değilse kazanç boşa gidiyor.
3. Maliyet: `shadow_atlas` geri gelir, duran kamerada beklenen ~0,35 ms. Dönerken/yürürken ayrıca ölç.
4. Sinsi: güneşin `cast_shadows`'u kapalıysa artık toz hiç çizilmez (eskiden gölgesiz parlıyordu). Bu kasıtlı.
