# RayTrophi Water V4 — Birleşik Su Sistemi Mimari Planı

> **Durum:** AKTİF (2026-12-22). W0, W1 + W1c, W3a, W2a, W4a, W4a-2, W4a-3, W4b, W6a (akarsu–çevre etkileşimi) CANLI. W6b (şelale perdesi, dip havuzu, serpinti, ses) ve W2b (suda sahne/bulut gölgesi, hareket vektörü, derinlik) IPC CANLI PASS, görsel kabul açık. W6d (nehir eğrisi viewport düzenlemesi, geometri, köpük dokusu) IPC CANLI PASS, görsel kabul açık. Sıradaki: W6c (çatal, birleşim, ağız, RT'de nehir), W4b-2 (RT/sinematik izi + madde domain'i/RTVFX köprüsü), büyük sahne pişirme ölçeği, W5, W2c (yerel ışıklar, K4/K5, kostik izdüşümü, köpük dokusu, SSR), W3b.

> **DEVİR NOTU (2026-12-25, dere maliyeti, DERLENDİ, Player'da ölçüldü)** Nehir şeridi, perde ve serpinti ağları sistem belleğindeydi: ekranda su yokken bile her kare 1,2 milyon üçgen veri yolundan okunuyordu (pikseli tamamen kapatmak süreyi değiştirmedi, 5,2 ms). Artık `uploadGeometry` ile ekran kartı belleğinde ve 48 halkalık parçalarla görüşe göre çiziliyor. 6,2 → 1,1 ms. Kutu payı 2 m; köşe shader'ı suyu bundan fazla oynatırsa pay da büyümeli.

> **★ DEVİR NOTU (2026-12-22, W6b şelale — IPC CANLI PASS WF1–WF5, görünüm ve ses kabulü açık)** Şelale eğride bulunur (`buildRiverCurve`: eğim ≥ `waterfall_threshold_slope` ve düşüş ≥ 0,5 m → `RiverCurve::falls`): serbest düşüş profili, enerjiden hız, incelen örtü. Şerit ana örtüdür; `WaterFalls.cpp` yırtık dış perdeyi ve sis/sıçrama kartlarını nehir başına bir kez kurar (`water_fall.*`, derinlik yazmaz, durumsuz: su zamanının işlevi). Desen koordinatı (enine metre, dudaktan beri geçen saniye): hızlanınca kendiliğinden uzar, zamanla kaymaz. Dip köpüğü akış alanına pişer; dibin çalkantısı W4b alanına `Plunge` kaynağı olarak girer (en çok 16). Ses: tek üretilmiş döngü, en çok 4 ses (`AudioWaterVoices`), "Ambience" kanalı, zaman çizelgesi durunca susar. Kart payı: sinematik 1, oyun 0,5, mobil 0,25. Nehir şeridi artık derinlik yazıyor. Yeni alanlar `waterfall_spray`, `river_sound_gain`; `water.river_flow` → `falls`, `spray_cards`; `audio.status` → `water_voices`; `physics.get/set_fluid_coupling`. **Test:** `scripts/test/test_water_w6b_falls.py` WF1–WF5. **Sınırlar:** RT'de yok; perde kayaya çarpıp bölünmez; şelale arkasındaki mağara sesi yok.

> **DEVİR NOTU (2026-12-22, W6a akarsu–çevre etkileşimi — DERLENDİ, RF1–RF6 PASS)** **Tek eğri** (`WaterRiverCurve`): şerit mesh'i, fizik sorgusu ve akış alanı aynı halkaları okur (K10 kapandı). **Akış alanı bir kez pişer** (`WaterRiverFlow` çözücü, sahnesiz; `WaterRiverFlowBake` arazi + statik mesh + rüzgârsız scatter okur, kare başına maliyet yok): nehir uzayında derinlik ortalamalı potansiyel akış, iletkenlik h^(5/3), yazarın hızı kesit ortalaması olarak korunur; kaya önünde Bernoulli kabarması, arkasında iz + köpük. GPU: nehir başına RGBA16F 2 katman; shader yalnız okur. Kaya ölçütü tek/çift kesişim: köprü (çift) kaya değildir. **Shader:** dalgacık eğimi artık nehir uzayından dünyaya döndürülüyor (önceden X/Z sanılıyordu), `zaman × yere göre değişen hız` fazı söküldü (zamanla sınırsız kayıyordu) → çift faz. **W4b alanı akıntıyla taşınır** (step binding 4, 64² akıntı ızgarası). ★ **Ders:** adveksiyon eklenince alan kararsızdı ve bu yalnız çevrimdışı denemede görüldü: Laplasyen taşınmış yükseklikten alınmalı, Lax-Wendroff eksen eksen bölünmeli, akıntının gerinimi kadar sönüm eklenmeli (kaya önünde dalga kırılır). **IPC:** `water.river_flow`, `water.rebuild_river_flow`. **Test:** `tests/water_river_flow_test.cpp` (geçti), `scripts/test/test_water_w6a_river.py` RF1–RF6 (canlı geçti; yüzey ~0,35 ms, iz adımı ~0,01 ms). **Sınırlar:** RT'de nehir yok (W6c); kapalı nehirde dikiş; araziye oturma/yatak oyma yapılmadı.

> **★ DEVİR NOTU (2026-12-21, W4b dinamik dalgalar — DERLENDİ, WB1–WB4 PASS)** Eski "aktif-piksel SWE + köpük adveksiyonu" (`water_swe_step/foam_update.comp`, `water_shore_flow.glsl`, `WaterPhysicsBridge`, `WaterInteractionQueue` wake kuyruğu, IPC `water.wake_impulse`) hiçbir zaman çalışmıyordu (`swe_running: false`) — **söküldü** (kural 5). Yerine: kameranın çevresinde **dünyaya kilitli toroidal** 256² RGBA16F alan (h, v, köpük; 0,25 m hücre, 64 m), REPEAT örnekleyici ile `uv = xz/64` okunur, pencere tam hücre adımıyla kayar, giren hücreler step shader'ında sıfırlanır, kenarda 12 hücrelik sünger. **Sabit adım** 1/60 s su saatinden (kare başına ≤4, fazlası atılır; geri sıçrama / >0,25 s sıfırlar) — iz FPS'ten bağımsız. Dalga denklemi simplektik Euler, c = min(√(g·derinlik), 2,2 m/s), derinlik kıyı alanından (binding 2) yoksa gövdenin `defaultDepth`'i; kuru hücre yansıtıcı duvar. **Kaynak = hacimsiz yer değiştirme** (Q = q₁² − q₂²/4): batma hızı ve yatay hız ayrı terim, yani giriş halkası + pruva/kıç dalgası + çıkış halkası aynı modelden. Kaynaklar `WaterDynamicWaves.h` kaydında (id'nin üst baytı tür): Jolt dinamik rijit cisimler (her `RigidBodySystem` adımında, yüzerlik kapalı olsa da), `PlayerCharacterController` kapsülü, betik izleri (`water.add_wake`); en yakın 64'ü GPU'ya. 15 s kaynaksız → alan temizlenir, boşta. **Yağmur halkaları** analitik (fragment, 3 jitter'lı kafes, ≤40 m), oran `VulkanBackend::setCloudState`'ten (kar = 0). Raster: `water_clipmap.vert` yükseklik, `water_raster_slw.frag` eğim + köpük (binding 7, UBO `dynMeta`, 368→384 B). **IPC:** `water.add_wake`, `water.dynamic_status` (`arm` → GPU geri okuma, `points` örnekleme, `height_sq_integral`). **Sınırlar:** yalnız raster — RT/`render.start` izi göstermez (W4b-2); NPC kaynak değil; derin su dağılımsız (2,2 m/s tavan); tek alan. **Test:** `scripts/test/test_water_w4b_wakes.py` (WB1–WB5), `tests/water_v4_core_test.cpp` §11. Sıradaki doğal adım W4b-2: RT köprüsünde aynı dokuyu oku + madde domain'i/RTVFX klibi → kaynak (sınır bağlaşımı).

> **★ DEVİR NOTU (2026-12-21, W4a-3 ıslak kum — DERLENDİ, kullanıcı gördü)** Swash'ın geçtiği kum koyulaşır ve kurur; raster (RayFusion) ve RT aynı formül. **Karar:** `atmosphere::surface` ıslaklık alanına su kaynağı olarak beslemek (devir notunun önerisi) YAPILMADI: o alan kameraya bağlı 6,4 / 20 / 64 m'lik üç ızgara, kumsal uzaktan kuru görünürdü. Onun yerine geçmiş **analitik**: surf (`waterSurfAt`) konum + su saatinin deterministik fonksiyonu, yani her noktada son 8 dalgaya geriye bakılıp tepesi noktayı aşan en yeni dalga ve ne zaman çekildiği bulunur — doku yok, durum yok; `render.start` temiz başlangıçta da aynı kare. Model: en yüksek run-up çizgisinin altı %55 nemli bant (+ üstünde 15–25 cm kılcal saçak), taze swash 1'den bu banda ~45 s'de iner, su filmi (parlak, mikro kabartmayı doldurur) ~3 s'de söner; albedo ×(1−0,5·nem), pürüzlülük düşer. **Kodda:** `water_shore_field.glsl` (`waterSurfCount/WaveAmp/Reach/Shape` ayrıştırıldı, `waterShoreWetness`, `waterApplyShoreWet`); RT `water_rt_bridge.glsl` `waterV4ApplyShoreWetness` → `closesthit` (hava yüzeyinden sonra, transmission < 0,5); raster `material_preview_frag` materyal seti **binding 32** + `RayFusionFrameUniform` 224→272 B (`shoreRegion/Wave/Meta`), `WaterVulkanRenderer::sceneShoreBinding`, descriptor `Viewport/RayFusionShoreBinding.h` (rüzgâr 30/31 ile aynı drain yolunda); CPU aynası `WaterShoreline.cpp evaluateShoreWetness` → `water.shore_status points` (`wet_moisture/film/seconds_dry`, `swash_level/reach`, `[x,y,z]` desteği). Ölü statik ıslaklık bandı (`ShoreFieldData.wetness`, `evaluateShorelineWetness` — hiçbir shader okumuyordu, yalnız IPC'de raporlanıyordu) söküldü. **Sınırlar:** yağmur ıslaklığıyla çarpımsal (iki kez koyulaşır); yalnız birincil ocean/lake; raster binding'i raster GPU cull hazır değilse yazılmaz (o zaman kapalı, okunmaz). **Test:** `scripts/test/test_water_w4a3_wet_sand.py` (salt okunur, kullanıcı sahnesinde koşar), `tests/water_v4_core_test.cpp` §10.
>
> **★ DEVİR NOTU (2026-12-21, W4a-2 — DERLENDİ, CANLI; commit 2d296158)** Canlı: pişirme 460→172 ms, su çizgisi raster+RT tırmanıyor, kullanıcı TAA titremesinin kaybolduğunu doğruladı. Karada beyaz örtü hatası (temas halkası) düzeltildi. Koşturulmadı: `test_water_w4a_shore.py` (boş sahne ister). Açık öneriler: swash→`atmosphere::surface` ıslak kum; büyük sahne için GPU/işçi pişirme; sonra W4b (hareketli cisim izi, SWE), W2b, W3b.
>
> (Önceki metin:) Kullanıcı W4a'yı derledi: titreme azaldı, köpük izi sınırında kaldı; dalgalar kıyıya hep aynı geliyordu. Eklenen: (1) deniz durumundan surf `ShoreWaveParams` (Hb, T, R=swash·Hb ≤ 2,4 m, faz=su saati/T — RT kamera saati duvar saati olduğu için faz CPU'dan), dalga grupları + kıyı boyu dağılım, yüzey kumda gerçekten tırmanır (clipmap + RT displace `surf.level`); (2) işaretli derinlik (karada −yükseklik), bant 3 m, bant üstü kara kuralı; (3) terrain yükseklik haritasından pişirme (460 ms ölçüm → beklenen onlarca ms), heykel düzenlemesi seyrek hash ile yakalanır; (4) `inherit_atmosphere` bağlandı. Bilinen sınır: suyun TAA hareket vektörü yok → ince köpük TAA'da hâlâ biraz oynar; açık iş: su için reactive/velocity maskesi. Önerilen sonraki: swash çizgisini `atmosphere::surface` ıslaklık alanına su kaynağı olarak vermek (ıslak kum + kuruma); büyük sahnede GPU üstten-raster pişirme veya işçi iş parçacığı.
>
> **★ DEVİR NOTU (2026-12-21, W4a partisi — YAZILDI, derlenmedi)**
> - **Rapor 1 (W4 kapsamı):** kıyı köpüğü ekran kalınlığından türetiliyordu (kamerayla kayıyor, uzak düz denizde her yerde), statik engel etrafında köpük yoktu, kıyı alanı üreticisi yoktu (B7), SWE boşa koşuyordu (B6).
> - **Rapor 2 (kullanıcı, ara):** RayFusion'da kıyıdaki çok ince su tabakası titriyor. **Kök:** su fragmanı sahne derinliğini İKİLİ test ediyordu (`gl_FragCoord.z > sahne` → discard); su ile zemin neredeyse eş düzlemde iken fark TAA jitter'ı/derinlik hassasiyetinin altında kalıyor, piksel her kare su↔zemin arasında zıplıyordu. Ayrıca açık deniz FFT'si sığda tam boy kalıp çukurlarıyla kumu deliyordu.
> - **Kodda:** (1) `Water/WaterShoreBake.{h,cpp}`: sahnenin statik, görünür bütün mesh'leri (terrain, kaya, iskele; dinamik/kinematik rigid, trigger, NPC hariç) ilk açık ocean/lake etrafında düğüm merkezli ızgaraya rasterlanır: su düzlemini kesen her üçgenin kesişim doğrusu KARA işaretlenir (dikey kolonlar buradan yakalanır), zemin = su+1 m altındaki en yüksek yüzey. → `buildShoreFieldFromHeightmap` → `WaterInteractionQueue::setShoreField`. Ocean bölgesi = su düzlemini kesen geometrinin kutusu + 40 m; ≤1024 düğüm, hücre ≥ 0,25 m, ≤4096 m. Kare döngüsü (`Main.cpp` su saati bloğu, `PlayerMain.cpp`) `serviceShoreBake` ile 0,25 s'de bir anahtar (geometri nesli + mesh dönüşümleri + gövde düzlemi) kontrol eder, 0,35 s sessizlikte yeniden pişirir. (2) GPU: sabit 1024² RGBA16F kıyı dokusu (derinlik, sdf, kıyı normali) cihaz başına BİR kez oluşturulur — descriptor'lar bir kez yazılır, uçuştaki karenin altından değişmez; farklı boyutlu alan yüklemede yeniden örneklenir. Raster yüzey set binding 6, RT displace binding 1, RT set 0 binding 44; bölge (`shoreRegion`) push / UBO / `GpuWaterBodyParams` ile gelir, 0 = alan yok. (3) Ortak shader `water_shore_field.glsl`: `waterSampleShore`, `waterShoalLimit` (genlik ≤ 0,39·derinlik, McCowan), `waterShoreFoamEnergy` (kırılan tepe + swash + nefes alan temas halkası) — raster ve RT AYNI formül. (4) Titreme: ikili test yerine `waterLin > sceneLin + (3 cm + 0,2 %·mesafe)` → discard, kenar alfa genişliği aynı toleransla büyür (yüzey + nehir). (5) SWE `kSweHasConsumer=false` ile kapalı. (6) IPC: `water.shore_status` gerçek alan + `bake` istatistiği + `points` örneklemesi; yeni `water.rebuild_shore`.
> - **Arayüz:** `GpuWaterBodyParams` 128 B, displace push 96 B, clipmap push 128 B (tavan), su UBO 352 B; RT set binding 44. TAM derleme.
> - **Doğrulandı:** bütün değişen shader'lar derlendi + `spirv-val` (raygen, closesthit dahil); /Zs Studio+Player temiz (VulkanBackend.cpp bilinen ffx ortam hatası dışında); IPC denetimi OK; Player vcxproj + Android cmake üretildi. **Canlı test ve görsel yok.**
> - **Bilerek yapılmadı:** alan yalnız İLK açık ocean/lake için (farklı kottaki ikinci göl alanı okumaz, kıyı köpüğü yok); kıyıya göre yönlü kırılma dalgası (`slopeOffset`) ve ıslaklık bandı (arazi/kaya) bağlanmadı; pişirme ana iş parçacığında (RoadValley ölçümü NEXT_BUILD_CHECKS 6. madde); göl kapalı kıyısı (K9) yok.
> - **Test:** `scripts/test/test_water_w4a_shore.py` (S1–S5).

> **★ DEVİR NOTU (2026-12-21, W2a partisi — CANLI, kullanıcı görsel onayı Studio + Player)**
> - **Rapor:** RayFusion'da gün batımı kızıllığında ve gün battıktan sonra deniz gündüz renginde kalıyordu.
> - **Kök:** `water_raster_slw.frag` gökyüzünü elle yazılmış sabit mavi/turuncu gradyandan hesaplıyordu; `resolveWaterSun` ışığın RENGİNİ okumuyor, şiddeti `clamp(I·0,35, 0,25, 3)` ile tabanlıyordu; derin su saçılımı (0,32) ve köpük (0,42) sabit tabanlıydı → gece de aydınlık deniz. Nehir shader'ında aynısı.
> - **Kodda:** Su artık RayFusion yüzeylerinin okuduğu şeyle aydınlanıyor: (1) önceden filtrelenmiş ortam (`MaterialPreviewIbl`: HDRI ya da pişirilmiş Physical Sky; aynı UV/döndürme/şiddet, `lod = pürüz × 8`), (2) yönlü ışık `renk × şiddet`, taban yok, ufuk altında 0. Ortak yardımcı `shaders/water/water_sky_env.glsl`. Yansıma = ortamın pürüz lobu (uzakta biraz daha pürüzlü); güneş parıltısı GGX × yarı-vektör Fresnel × güneş; derin saçılım, köpük ve su altı = albedo × (gök ambiyansı + güneş·cos/π); kostik ve su altı pırıltısı güneş payıyla ölçeklenir. IBL hazır değilse: düz renk dünyasında dünya rengi, aksi halde güneşe bağlı loş nötr gök (`source=fallback`).
> - **Arayüz:** `WaterVulkanRenderer::recordSurfaceDrawPass` artık `sunDir, sunIntensity` yerine `const WaterSkyLighting&` alıyor; UBO 272→320 B (`sunRadiance`, `skyEnv`, `skyFallback`); yüzey seti binding 5, nehir seti binding 3 = gök ortamı. `water.status` → `raster_sky` {source, sun_dir, sun_radiance, env_intensity, fallback_sky}.
> - **Doğrulandı:** 4 shader varyantı (PC/mobil × yüzey/nehir) `spirv-val` temiz, iki yere kondu; dokunulan .cpp'ler Studio+Player `/Zs` temiz; IPC denetimi OK. **Görsel ve canlı test yok** (C++ derlemesi bekliyor).
> - **Kalibrasyon riski:** su artık arazi ile aynı ışık ölçeğinde; öğle güneşinde deniz öncekinden daha parlak/koyu görünebilir — bu, `scatteringRgb` ve köpük albedosunun ilk kez gerçek ışıkla buluşması. Güneş parıltısı artık Fresnel'li (dik güneşte %2): önceki yapay ×2,2 yok.
> - **Açık (W2c):** (gölge W2b'de yazıldı, 2026-12-22) SSR hâlâ basit 8 adım; RayFusion'ın doğrudan güneşi atmosfer geçirgenliğiyle renklenmiyor (ışığın rengi neyse o — arazi ile tutarlı, ama gün batımı kızıllığını ışık rengi taşımıyorsa yalnız gök yansıması kızarır).

> **★ DEVİR NOTU (2026-12-21, W3a partisi)**
> - **Kodda:** Mesh'i olmayan okyanus/göl path tracer'da. Gövde başına (en çok 4) kamera merkezli sabit topolojili ızgara: raster clipmap'in aynısı (9 halka × 33², halka0 0,375 m) + ring-8 sınırından 65 km'ye etek (ringIndex 255, yer değiştirmez). `water_rt_displace.comp` dinlenik köşeleri RT cihazının KENDİ FFT'siyle yer değiştirir (clipmap köşe shader'ının portu: çözünürlük sönümü, Jacobian sınırı, göl sınır kırpması), konum (vec3, stride 12) + restXZ (UV akışı) yazar. Prepass iz komut tamponunda: FFT → displace → `recordTriangleBLASRefit` (BUILD) → `VulkanDevice::recordTLASRebuildInPlace`. Yalnız su zamanı/düzeni ya da kırpılmış kamera kökü değişince koşar; durağan deniz birikmeye devam eder. Gövde kümesi değişirse `syncWaterRtFrame` kuyruk dışı TLAS kurar.
> - **Gölgelendirme:** `closesthit.rchit` V4 dalı (`shaders/water/water_rt_surface.glsl`): FFT normali restXZ'den, köpük difüz lob + NEE, aksi halde dielektrik (IOR 1,333, pürüz 0,02). Ortam `raygen.rgen`'de segment başına: kamera ortamı `waterV4CameraMediumSlot`, kırılmada `PL_WATER_V4_CROSSED` (payload meta bit 31) ile slot değişir; geçirgenlik + iç saçılma segment üzerinde.
> - **Düzeltilen eski hatalar:** iki VkDevice vardı ve RT bağlamaları 41–43 HER ZAMAN 1×1 düz dummy alıyordu (viewport'un su renderer'ı raster cihazındaydı) → `WaterVulkanRenderer::forRayTracing()` cihaz başına örnek. `shutdown()` RT fallback'ini yanlış cihazla siliyordu.
> - **Arayüz:** `VulkanBackend.h` düzeni değişti (geniş derleme oldu); TLAS customIndex bit 23 = su ızgarası (`kWaterRtInstanceFlag`); `GpuWaterRtDisplacePush` 80 B; IPC/Python `water.rt_status` (Read).
> - **Doğrulandı:** dokunulan .cpp'ler `/Zs` temiz (VulkanBackend.cpp hariç: ffx include ortam hatası), shader'lar `spirv-val` temiz, IPC denetimi + rtapi dilim bekçisi PASS, Player projesi güncel. **Kullanıcı derledi, RT modda deniz görsel olarak doğru (2026-12-21).** `scripts/test/test_water_w3a_rt.py` yazıldı, henüz koşturulmadı.
> - **Bilinen sınırlar (W3b):** gölge ışınları suyu görmez (su altına güneş zayıflaması yalnız iç saçılmadan); pürüz sabit 0,02 (gövde SSBO'sunda yok); kamera ortamı yalnız Ocean/Lake; Player doğrudan-RT kipinde tek cihaz → iki FFT örneği; fazla ızgaralar bir sonraki tam kuruluma kadar mask 0; dalgasız göl kamera testinde set 0 yüksekliğini okur.
> - **Yeni rapor (kullanıcı, 2026-12-21):** RayFusion'da gün batımı kızıllığı ve gün batımından sonra deniz aynı renkte kalıyor. Kök: `water_raster_slw.frag` gökyüzünü kendi sabit gradyanından hesaplıyor (`evaluateSkyReflection`, elle renkler) ve `resolveWaterSun` ışığın RENGİNİ hiç okumuyor, şiddeti 0,25'in altına indirmiyor. RayFusion'ın materyal shader'ı aynı cihazda `worldPrefiltered`/`worldIrradiance`/atmosfer LUT'larını zaten bağlıyor → W2a.

> **★ DEVİR NOTU (2026-12-21, W1 partisi)**
> - **Kodda:** CPU'da tamsayı tohumlu `h0` (`WaterWaveSet.{h,cpp}`): faz (seed, kaskad, kx, ky) hash'inden; ω döngü periyoduna kuantalı, CPU'da çift hassasiyetle hesaplanıp GPU'ya `cycles` olarak gidiyor. GPU spektrum shader'ı artık yalnız canlandırıyor (binding 3 h0 tamponu, push 32 B, yarım texel faz kaydırması ile texel j = (j+0,5)L/N). Gövde başına wave set: eşit parametreli gövdeler paylaşır, PC 4 / Android 2 set, taşan gövde set 0 + log + `water.status`. 4. kaskad 1024 m (bantlar 1,40 / 0,35 / 0,0875 rad/m), ayrı ölü dalga (JONSWAP şekli, cos^32 yayılım, derin su Hm0'ına normalize). CPU sorgusu aynı `h0`'ın 1–3 kaskadlarını topluyor (varyansın %99,96'sı, ~1760 mod), yatay kaymayı sabit noktayla ters çeviriyor; `WaterWaveSetSampler` zaman fazını bir kez, konum fazını eksen tablosuyla hesaplıyor. Toplu sorgu `water.query_batch`; `water.wave_probe` gövde seçimi ve `points` ile CPU↔GPU kıyası. `frequencyScale` söküldü (GPU'ya hiç ulaşmıyordu), dosya sürümü 6. K12 sınırları raporlanıyor. Panel: Wave Seed, Swell, set göstergesi. `WaterVulkanRenderer.cpp` bölündü → `WaterVulkanWaves.cpp` + `WaterVulkanInternal.h`.
> - **Beyaz üçgen raporu (kullanıcı, 2026-12-21):** yüzeye paralel kamera + büyük dalga = kaba clipmap halkaları (96 m aralık) kısa dalgaları geometri olarak örnekliyordu → sivri uçlar, katlanan üçgenler; köşe köpüğü koca üçgene yayılıp düz beyaz yüz oluyordu. Düzeltme: kaskad başına aralık tabanlı yer değiştirme sönümü (halka dikişinde sürekli), köpük piksel başına ve dinlenik konumda.
> - **Doğrulandı (çevrimdışı):** `tests/water_v4_core_test.cpp` ALL PASSED. Sonuçlar:
>   - 64² ve 128² `h0` ortak modlarda bit aynı.
>   - 256 noktada CPU sorgusu ile tam mod toplamı arasında en büyük fark 0,085 m; Hm0 6,25 m, yani %1,4.
>   - Yalnız ölü dalgada Hm0 2,001 m (istenen 2).
>   - Sorgu nokta başına 13,6 µs + set ve zaman başına 59 µs. İlk sürüm 210 µs'ydi.
>   - Dokunulan .cpp'lerin hepsi `/Zs` temiz. Shader'lar `spirv-val` temiz. IPC denetimi OK.
> - **Canlı doğrulandı (2026-12-21):** Canlı (Studio 21.12 09:44 derlemesi): `test_water_w1_acceptance.py` 5/5, `test_water_w0_acceptance.py` 6/6, `test_water_v4_ipc.py` 2/2. CPU↔GPU uzun/orta bant max hata Hm0'ın %1,8–2,5'i (sakin 0,016–0,020 m, fırtına 0,085–0,100 m); ince bant dışı rms artık %0,6–1,1. Göl set 1 / okyanus set 0, oranlar 1,035 / 1,014, göl CPU↔GPU 0,0004 m. W0 Hm0 oranı ort. 0,996 / 1,003, hash belirlenimli, `water_waves` 0,27 ms (4 kaskad; W0'da 0,20). Not: 60 m derinlikte 1,5 m swell 1,35 m'ye iniyor (TMA, beklenen); test eşiği ilk koşuda yanlıştı (tüm kaskad rms'inde CPU'nun bilerek atladığı kılcal bandı hata saydı), düzeltildi.
> - **Beyaz üçgen 2. tur (2026-12-21):** canlı yeniden üretildi (Hm0 10,8 m). Kök: yatay kayma ağı katlıyordu + aşağı yansıma `abs(y)` ile ufka katlanıyordu. Köşe shader'ına ayrık Jacobian sınırı (J ≥ 0,2), yüzey shader'ında aşağı yansıma su rengine. Yalnız shader; uygulama yeniden açılınca doğrulanacak.
> - **Çukurda düz gri alan (3. tur, 2026-12-21):** choppiness 0'da da var → katlanma değil. Su yüzeyi derinlik yazmıyordu, su su'yu örtmüyordu. Yüzey geçişine suyun kendi D32'si, sahne örtmesi shader'da `discard`. Artımlı C++ derleme bekliyor.
> - **RT'de V4 suyu görünmüyor (kullanıcı, 2026-12-21):** yeni değil, B1 (V4 gövdelerinin TLAS/BLAS geometrisi yok) → W3.
> - **Görsel:** W1 + W1c CANLI, kullanıcı görsel onayı 2026-12-21 (beyaz üçgen 2. tur, çukurda düz alan, su kendi derinliği).
> - **Ertelendi (W1b):** paketli FFT ve görünmeyen suda atlama; `inheritAtmosphere` rüzgâr bağlantısı; sim/çizim ortak değişmez anlık görüntü. Şimdilik dalga tablosu değişmez `shared_ptr`; okuma ana iş parçacığında alınır, işçilere geçirilebilir. SWE/kıyı alanı hâlâ ilk gövdeyi kullanıyor.

> **★ DEVİR NOTU (2026-12-20, W0 partisi)**
> - **Kodda:** dış saat (`advanceRealtime`/`syncTimeline`; Studio saati `Main.cpp` "WATER V4 CLOCK", Player saati oyunla donar), fiziksel spektrum (`WaterSpectrum.{h,cpp}`, `heightScale`, preset Hm0 tablosu §3), dosya sürümü 5 + eski dosya dönüşümü, tek soğurma, dinlenik konumda normal, kamera tabanlı su altı, σ'ya göreli köpük/SSS, kare çitli kaynak emekliliği + dalga ölçümü (`WaterGpuResources.{h,cpp}`, `water.wave_probe`), 5 yeni GPU aşaması, panelde Fetch/Height Scale/Hm0.
> - **Doğrulandı:** `tests/water_v4_core_test.cpp` (cl ile bağımsız) ALL PASSED; dokunulan .cpp'ler `/Zs` temiz (PlayerMain'deki tek hata scatter sayfalamanın `refreshSceneIndex`'i, bu partinin değil); IPC denetimi OK.
> - **Canlı doğrulandı (2026-12-21):** Canlı (Studio 21.12 00:01 derlemesi): `test_water_w0_acceptance.py` 6/6 ve `test_water_v4_ipc.py` 2/2 geçti. Ölçülen/beklenen Hm0 oranı sakin denizde ort. 1,003 (0,981–1,022), fırtınada 1,011 (0,930–1,080). Hash t=10 = geri sarma = +3600 s döngü, t=20 farklı; donuk zamanda FFT yeniden koşmadı. Köpük örtüsü sakin %0,01, fırtına %3,4. GPU: `water_waves` 0,20 ms, `water_surface` 0,61 ms (FSR kapalı; `water_surface_fsr` koşmadı, doğru).
> - **Doğrulanmadı:** görsel. RT/path tracer dalgaları hâlâ yalnız raster viewport'un FFT'sini okur (W4).
> - **Bulunan gerçek hatalar:** dalgalar rüzgâra KARŞI gidiyordu (`e^{+iωt}`); choppy işareti ters (tepe düzleşiyor, köpük çukurda); `timeScale` GPU'ya hiç ulaşmıyordu; Player manifestinde `src/Water/*` yoktu (Player linklenemezdi).
> - **Açık:** V4 dosyaları hâlâ git'te izlenmiyor (commit kullanıcı onayıyla). Tek gövde FFT'yi sürer (W1).
> **Hedef platformlar:** PC önce (Vulkan Path Tracer + Vulkan Raster / RayFusion), ardından Android Player.
> **Referans:** Kademeli LOD su simülasyonu, JONSWAP+TMA IFFT, çift fazlı akış haritası, kıyı SDF'i, Beer-Lambert + Henyey-Greenstein. Kaynak kod kopyalanmaz.

**Bu belgede "tamam" ne demek:** üretici, tüketici ve ekranda ya da oyunda görülen sonuç birlikte varsa. Yazılmış ama çağrılmayan fonksiyon **ÖLÜ** sayılır. Önceki sürüm bu ayrımı yapmadığı için iz, kıyı alanı ve su altı sesi gibi parçalar "hazır" görünüyordu.

---

## 1. Hedefler ve ilkeler

1. **Tek çekirdek:** Studio, Windows Player ve Android Player aynı `Water::WaterWorld`'ü çalıştırır.
2. **Tek dalga gerçeği:** Ekrandaki yüzey, fizik sorgusu, kamera su altı testi ve path tracer aynı spektrumdan gelir.
3. **Zaman dışarıdan gelir:** Su kendi saatini ilerletmez. Aynı zaman değeri aynı yüzeyi verir.
4. **Dört su tipi:** `Ocean`, `Lake`, `River`, `Volume` (Portal / FlyThrough / Tunnel / Clip).
5. **Fiziksel birimler:** Dalga yüksekliği metre (`Hm0`), akıntı m/s, soğurma 1/m. Eşikler dalga boyuna ya da yüksekliğe göre olur, mutlak metreyle yazılmaz.
6. **Her parametrenin tüketicisi olur:** UI ve API'deki alan bir shader'ı ya da fiziği etkiler; etkilemiyorsa bağlanır veya silinir.
7. **Her yetenek IPC, Python ve panelden erişilir** (`CLAUDE.md` §1).
8. **İki yol yaşamaz:** V3, V4 eşdeğerini doğruladıktan sonra sökülür (W8). Önceki "V3 stub'ı korunur" maddesi iptal edildi.
9. **Motor oyunu tanımaz:** Su çekirdeği genel olay üretir, oyun kuralları modüllerde kalır (`CLAUDE.md` §9).
10. **Modülerlik:** Yeni kod `include/Water/`, `src/Water/` ve `shaders/water/` altında. `WaterVulkanRenderer.cpp` W1'de bölündü: dalga geçişi `WaterVulkanWaves.cpp`, ortak durum `WaterVulkanInternal.h` (renderer 1928 satır). Yüzey ve su altı ayrımı büyüdükçe.

---

## 2. Doğrulanmış durum (2026-12-20)

Yalnız kod okundu. Uygulama çalıştırılmadı, GPU süresi ölçülmedi. Yollar `RayTrophiStudio/source` altındadır; satır numaraları denetim anına aittir.

### 2.1 Çalışanlar

| Parça | Durum |
|---|---|
| 3 kaskad FFT (16 / 64 / 256 m; PC 128², Android 64²), Stockham IFFT | ÇALIŞIYOR; spektrum enerjisi yanlış (B4) |
| Okyanus/göl raster yüzeyi (9 halka, ±1536 m) | ÇALIŞIYOR; sahne ışığına bağlı değil |
| Nehir şeridi (Catmull-Rom, hazır vertex akışı) | ÇALIŞIYOR; araziye oturmuyor |
| Raster su altı geçişi | ÇALIŞIYOR; kamera testi CPU dalgasını kullanıyor |
| Jolt kaldırma kuvveti (`RigidBodySystem::applyFluidCoupling`, en çok 8 nokta) | ÇALIŞIYOR; nesnede `fluid_coupling_enabled` gerekir, varsayılan kapalı |
| `WaterWorld` CRUD, JSON, V3 içe aktarma, API / IPC / Python | ÇALIŞIYOR |
| Arazi grafiğinden göl ve nehir (`TerrainNodesV2.cpp`) | KISMİ; V3 yüzeyini de üretiyor |
| `SurfaceQuery` su etiketi ve ayak sesi seçimi | ÇALIŞIYOR |

### 2.2 Engelleyici hatalar

| # | Bulgu | Kanıt | Faz |
|---|---|---|---|
| B1 | V4 gövdelerinin TLAS/BLAS geometrisi yok. Mesh'siz okyanus final renderda görünmez. Eski su mesh'i vurulursa yalnız normal değişir | `buildRiverRibbonMesh` tek çağrı: raster; `closesthit.rchit` su dalı mesh isabeti ister | W3 |
| B2 | Zamanı yalnız raster viewport, duvar saatiyle ilerletiyor. `Timeline` modu `Realtime` gibi davranıyor. FFT de yalnız oradan güncelleniyor | `VulkanViewportBackend.cpp:5071-5082`, `WaterWorld.cpp:548` | W0 |
| B3 | Fizik 4 sabit sinüs, ekran FFT kullanıyor. İki yüzey ilişkisiz | `WaterQuery.cpp` `evaluateWaveBaseline` | W1 |
| B4 | `S(ω)` doğrudan `P(k)` gibi kullanılıyor, `(dω/dk)/k` çarpanı yok; yönsel dağılım da 1'e integrallenmiyor. Kısa dalgalar aşırı baskın | `water_common.glsl` `waterJonswapTmaSpectrum` | W0 |
| B5 | Bütün gövdelerin dalgası `bodies().front()`'tan geliyor, o gövdenin `enabled` değerine bakılmıyor | `WaterVulkanRenderer.cpp:1492` | W1 |
| B6 | SWE ve yerel köpük her kare çalışıyor, çıktıları hiçbir çizime bağlı değil. Alan kamerayla taşınırken durum kaydırılmıyor, `sweFlow` hep sıfır | `sweState` / `localFoam` yalnız compute setlerinde | W4 |
| B7 | `setShoreField` ve `buildShoreFieldFromHeightmap` hiç çağrılmıyor. Kıyı köpüğü ekran kalınlığından türetiliyor, `heightOffset` uygulanmıyor, arazi ıslaklığı bağlı değil | repo geneli arama | W4 |
| B8 | Soğurma iki kez: `mix(scatter, bed*T, T)`. Raster, RT köprüsünün su altı fonksiyonu | `water_raster_slw.frag`, `water_rt_bridge.glsl` | W0 |
| B9 | Nehir tamponları, uçuştaki kareler beklenmeden yok ediliyor. Cihaz kaybı riski | `WaterVulkanRenderer.cpp:1849-1877` | W0 |
| B10 | Yansıma sabit kodlu gökyüzü; SSR yansıma ışınını değil normalden türetilmiş bir ekran yönünü izliyor. Gölge, yerel ışık, atmosfer yok | `water_raster_slw.frag` | W2 |
| B11 | Su derinlik ve hareket vektörü yazmıyor. FSR kapalıyken TAA'dan sonra, açıkken hareket bilgisi olmadan FSR'den önce çiziliyor | `VulkanViewportBackend.cpp:5903, 6003` | W2 |

### 2.3 Kalite hataları

| # | Bulgu | Faz |
|---|---|---|
| K1 | Normal, yer değiştirmiş `inWorldPos.xz` ile örnekleniyor; yatay kaymada tepe ile normal ayrışır. Eğim 1.65 (raster) ve 1.75 (RT) ile elle büyütülüyor | W0 |
| K2 | Su altı dalı `dot(normal, viewDir) < 0` ile seçiliyor; sıyıran açıda su üstü pikseli su altı gibi boyanabilir | W0 |
| K3 | Köpük kapıları mutlak metre (`0.06–0.26`, `0.16–0.42`). Fırtınada yüzeyin çoğu köpürür, göl hiç köpürmez | W0 |
| K4 | Bütün halkalar aynı 0.5 m adıma oturuyor; kaba halkaların köşeleri kamera hareketinde yüzer. `inMorphFactor` kullanılmıyor | W2 |
| K5 | Uzakta eğim `exp(-d)` ile siliniyor, pürüzlülüğe aktarılmıyor; uzak deniz aynalaşır. Okyanus 1536 m'de bitiyor | W2 |
| K6 | Kaskadlar 256 m ile sınırlı; uzun ölü dalga sığmaz ve 256 m'de tekrar görünür | W1 |
| K7 | `fmod(t, 3600)` saat başı faz sıçratır | W0 |
| K8 | Spektrum tohumu doku koordinatından geliyor; 128² ve 64² farklı deniz üretir | W1 |
| K9 | Göl eksene hizalı kutu; kıyı çizgisi yalnız derinlik kesişimi | W4 |
| K10 | Nehir sorgusu doğrusal parça, mesh Catmull-Rom; virajda fizik ile görüntü ayrışır | W6a (canlı) |
| K11 | FFT kare başına 126 dispatch. Görünmeyen ya da donuk suda da çalışıyor. Su için ayrı GPU zamanlayıcısı yok | W0 / W1 |
| K12 | 16 gövde ve 4 clip hacminden fazlası sessizce düşüyor | W1 |
| K13 | RT köpüğü `payload.radiance`'a sabit ışıma ekliyor; gece de parlar | W3 |

### 2.4 Etkisiz parametreler

| Grup | Alanlar | Karar |
|---|---|---|
| Dalga | `inheritAtmosphere`, `shoalingStrength`, `swashStrength`, `microRippleStrength`, `microRippleScale` | W1 / W4'te bağlanır |
| Dalga, yalnız CPU'da | `frequencyScale`, `timeScale` | W1'de iki tarafta aynı ya da silinir |
| Materyal | `depthMax`, `ior`, `clarity`, `causticIntensity`, `causticScale`, `causticSpeed` | W2 / W3'te bağlanır; `clarity` soğurmanın kopyasıysa silinir |
| Köpük | `threshold`, `noiseScale` | W0 köpük düzeltmesinde bağlanır ya da silinir |
| Su altı | `audioLowPassHz` | W5 |

### 2.5 Yazılmış ama çağrılmayan kod

`evaluateBodyBuoyancy`, `publishBuoyancyEvents`, `drainSplashEvents`, `buildShoreFieldFromHeightmap`, `setShoreField`, `plungePools`, `justExitedWater`, `justEnteredWater`. Her biri aşağıdaki fazında gerçek tüketicisine bağlanır ya da silinir. Kaldırma kuvvetinin tek sahibi `RigidBodySystem` olarak kalır; ikinci hesap (`evaluateBodyBuoyancy`) sökülür, iz ve sıçrama olaylarını Jolt yolu üretir.

---

## 3. Teknik kararlar

Ölçüm ya da kullanıcı onayı bekleyenler **[ÖNERİ]** ile işaretli.

### 3.1 Zaman
- Kaynak: Studio'da `Timeline` modunda kare/fps; Player'da simülasyon saati; `Realtime` yalnız önizleme. Saati backend değil, ana döngü ya da render işi bir kez ayarlar.
- Açısal frekans `2π/T`'nin tam katına yuvarlanır (`T` = döngü süresi). Böylece sarma noktasında sıçrama olmaz, sinematik döngü de kusursuz kapanır.
- SWE ve yerel köpük geçmişe bağlıdır. Geri sarmada sıfırlanır ve belirlenmiş sayıda ön adımla yeniden kurulur; çevrimdışı render sabit adım kullanır.

### 3.2 Spektrum ve tek dalga gerçeği
- `P(k,θ) = S(ω)·D(θ)·(dω/dk)/k`, `dω/dk = g·(tanh(kh) + kh·sech²(kh)) / (2ω)`, `∫D dθ = 1`. İki yönlü toplam normalizasyonu sayısal testle doğrulanır.
- Rüzgâr dalgası ve ölü dalga ayrı tanımlanır; her birinin yönü, `Hm0`'ı ve tepe periyodu vardır.
- `amplitude`'un anlamı değişeceği için adı da değişir: `heightScale` (1.0 = fiziksel). Eski dosyalar açıkça dönüştürülür.
- `h0(k)` **CPU'da** üretilir ve yalnız parametre değişince GPU'ya yüklenir. Rastgele sayı `(seed, kaskad, kx, ky)` tam sayılarından gelir; çözünürlükten ve sürücüden bağımsızdır.
- Fizik aynı `h0`'ın uzun ve orta bandını CPU'da çözer. Bu bantlar mevcut sınırlarda yaklaşık 17 mod indeksini aşmadığı için 64² ızgara yeterlidir. Yatay kayma 3–4 yinelemeyle tersine çevrilir. GPU geri okuması kullanılmaz: gecikme getirir ve determinizmi bozar.
- Dışarıda kalan ince bandın RMS yüksekliği sorgu sonucunda raporlanır.

### 3.3 FFT düzeni **[ÖNERİ]**
- Sekiz gerçek alan (`h, Dx, Dz, ∂h/∂x, ∂h/∂z, ∂Dx/∂x, ∂Dz/∂z, ∂Dx/∂z`) iki `RGBA32F` dokuya paketlenir; bütün kaskadlar tek dispatch'in katmanlarıdır. Dispatch sayısı 126'dan 14'e iner, üstüne normal ve Jacobian analitik olur.
- Doğru normal yatay sıkışmayı da içerir; elle eğim çarpanı kalkar.
- Köşe shader'ı yer değiştirmemiş XZ'yi fragment'a verir.
- Çıktılara mip üretilir. Kaybolan eğim varyansı GGX pürüzlülüğüne eklenir.

### 3.4 Dalga setleri
Gövde, kendi spektrumuna sahip bir `WaveSet`'e başvurur. Aynı parametreli gövdeler aynı seti paylaşır. Sınır PC'de 4, Android'de 2 **[ÖNERİ]**. Aşıldığında sessiz düşme yok: durum alanı ve log uyarısı verilir.

### 3.5 Path tracer geometrisi **[ÖNERİ, W3 başında ölçülür]**
- **A (önerilen):** Compute ile yer değiştirmiş, sabit topolojili kamera merkezli ızgara ve GPU'da BLAS kurulumu. Photon, gölge ve mevcut `closesthit` yolu doğal çalışır.
- **B:** Prosedürel AABB ve yükseklik alanı intersection shader'ı. Bellek az, dalga detayı sınırsız; hit grubu ve pipeline maliyeti yüksek.
- Uzak okyanus, yansıma ve gölge ışınları için kaba dış halka gerekir.
- AS ömrü mevcut kurala uyar: tutamaç ve adres yeniden kullanımı bayat descriptor üretmiş ve cihaz kaybına yol açmıştı. Binding 41–43 zaten bağlı.

### 3.6 Su veri kanalları

| Kanal | Bugün | Hedef |
|---|---|---|
| `AnimatedWaves` | GPU, çiziliyor | Analitik türevlerle, `WaveSet` başına |
| `Foam` (FFT) | GPU, çiziliyor | Dalga boyuna göre eşik |
| `DynamicWaves` (SWE), yerel köpük | Hesaplanıyor, çizilmiyor | Dünyaya kilitli kayan pencere, yüzey shader'ında örneklenir (W4) |
| `Depth` + kıyı SDF | Üreticisi yok | Arazi ve statik engellerden (W4) |
| `Flow` | Hep sıfır | Nehir ve akış girdilerinden (W6) |
| `Level` | Gövde başına sabit | Nehir ağzı ve kot geçişleri için doku (W6) |
| `Clip` | En çok 4 AABB | Mesh / hacim maskesi (W5) |
| `Absorption`, `Scattering` | Gövde başına sabit | Yerel karışım gerektiğinde doku (W6) |
| `Albedo`, `Shadow` | Yok | `Shadow` W2'de sahne gölgesinden; `Albedo` ihtiyaç çıkmadan açılmaz |

---

### 3.x W0 spektrum sözleşmesi (kodda, `WaterSpectrum.{h,cpp}` + `water_common.glsl`)

- `P(k) = S(ω) · TMA · D(θ) · (dω/dk) / k · exp(-0.0004 k²)`; `D = (0.15 + 0.85 cos²₊θ) / (0.725 π)` (1'e integrallenir); `dω/dk = g (tanh kh + kh sech² kh) / (2ω)`.
- Mod genliği `|h0| = sqrt(P/2) · dk · sqrt(maske) · heightScale`, rastgele faz, sabit modül; Nyquist satırları ve DC sıfır. Zaman çarpanı `e^{-iωt}`, yatay kayma `+i k̂ h`. ω, 3600 s döngüsüne tam tur kuantalanır.
- CPU ile GPU aynı formülü çift/tek hassasiyette taşır; `computeWaterSpectrumStats` ızgaranın beklenen σ'sını verir (dalga ölçümünün referansı ve köpük/SSS kapılarının σ'sı).
- Preset'ler 15 m derinlikte (hepsi `heightScale 1`, `timeScale 1`):

| Preset | Rüzgâr | Fetch | Choppy | Hm0 | Tp |
|---|---|---|---|---|---|
| calm | 4,5 m/s | 60 km | 0,9 | 0,79 m | 4,0 s |
| storm | 22 m/s | 120 km | 1,4 | 3,45 m | 8,6 s |
| tropical | 5 m/s | 25 km | 0,8 | 0,54 m | |
| lake | 4 m/s | 2 km | 0,7 | 0,11 m | |
| pond | 2 m/s | 0,2 km | 0,5 | ~16 mm | |
| river | 3 m/s | 0,3 km | 0,5 | ~26 mm (nehir şeridi analitik: 0,10 m × heightScale) | |
| pool | 1 m/s | 0,03 km | 0,3 | ~0 | |

- Dosya sürümü 5: `waves.amplitude` → `waves.height_scale`, `foam.threshold`/`noise_scale` silindi. Yamada eski alan **reddedilir**; dosyada okyanus/göl eski Hm0'ını koruyacak `height_scale`'e çevrilir (stderr'e yazar), nehir `amplitude/0,10`, `time_scale` 1'e döner (eskiden GPU'ya hiç ulaşmıyordu).

## 4. Yol haritası

Her faz sonunda: ilgili API / IPC / Python / panel açılır, `.spv` iki yere konur, descriptor üreticisi çalıştırılır, `scripts/test/rt_matter_smoke.py` benzeri **tek** su smoke testi güncellenir. C++ derlemesini kullanıcı alır.

### W0 — Temel ve ölçüm
- [ ] V4 kaynaklarını ve shader'larını git'e ekle (denetim anında tamamı izlenmiyordu).
- [x] B2 ve K7: dış zaman kaynağı, çalışan `Timeline`, kusursuz döngü. *(kodda, derlenmedi)* ω döngü periyoduna (3600 s) tam tur kuantalandı; `timeScale` uygulanıp sarılır.
- [x] B4: spektrum dönüşümü, normalizasyon, `heightScale`. *(kodda)* Ayrıca yön (`e^{-iωt}`) ve choppy işareti (`+i k̂ h`) düzeltildi.
- [x] B8, K1, K2, K3: tek soğurma, doğru normal konumu, kamera tabanlı su altı seçimi, göreli köpük eşiği. *(shader derlendi)* Eğim ×1.65/×1.75 sökülerek fiziksel eğim.
- [x] B9: nehir ve boyut değişimi kaynaklarını kare çitiyle yok et. *(kodda)* `WaterGpuRetireQueue`, 3 kare gecikme.
- [x] K11: GPU zamanlayıcısına `WaterWaves`, `WaterSurface`, `WaterSurfaceFsr`, `WaterUnderwater` (+ `TransientVfx`) aşamaları; `viewport.frame_timings`. Donuk/aynı zamanda FFT atlanır.
- [x] Kabul (§5) sayısal kısmı: `scripts/test/test_water_w0_acceptance.py` 6/6 CANLI geçti (2026-12-21). Görsel sahne kontrolleri açık.
- [ ] V4 dosyalarını git'e ekle (kullanıcı onayıyla).

**Kabul:** Ölçülen `4σ(h)`, ızgaranın beklenen `Hm0`'ına 8 farklı zamanın ortalamasında ±%5, her tek zamanda ±%10 içinde (numpy kopyasıyla ölçüldü: tek anlık görüntü sakin denizde ≤%3,8, fırtınada %7,5'e kadar sapar; bu istatistik, hata değil). Aynı zaman iki kez istendiğinde dalga tamponu bit düzeyinde aynı. Zaman ileri-geri sarılınca aynı kare. Su süreleri `rt.perf`'te görünür.
**Sinsi arıza:** Eski `amplitude` değeri yeni fiziksel ölçekle çarpılırsa deniz "biraz sakin" görünür ve kimse bildirmez; `Hm0` sayısına bakılır.

### W1 — Tek dalga gerçeği
- [x] §3.2 `h0` üretimi ve CPU sorgusu (B3, K8), toplu sorgu API'si. *(CANLI 2026-12-21, W1 5/5; kullanıcı görsel onayı 2026-12-21)*
- [x] §3.4 `WaveSet`'ler (B5), sınır uyarıları (K12). *(yazıldı)*
- [ ] §3.3 paketli FFT, donuk ve görünmeyen suda atlama. → W1b (donuk zamanda FFT W0'dan beri atlanıyor).
- [x] K6: 1024 m kaskad ve ayrı ölü dalga. *(yazıldı)*
- [~] Global rüzgâr bağlantısı (`inheritAtmosphere`) → W1b. `frequencyScale` SÖKÜLDÜ (dosya sürümü 6); `timeScale` iki tarafta aynı (`waterWaveLoopTime`).
- [~] İş parçacığı sözleşmesi: dalga tablosu değişmez `shared_ptr` (`acquireWaterWaveSets`, ana iş parçacığında alınır). Bütün `WaterWorld` için anlık görüntü → W1b.

**Kabul:** Rastgele 256 noktada CPU yüksekliği, aynı bantların GPU yüksekliğinden `Hm0`'ın %3'ünden az sapar. Göl ve okyanus aynı sahnede farklı dalga gösterir. 64² ve 128² aynı uzun dalgayı verir.
**Sinsi arıza:** Tekne doğru genlikle ama yanlış fazda sallanır; gözle fark edilmez, sayısal karşılaştırma şart.

### W2 — Raster sahne entegrasyonu
- [x] Canlı gökyüzü / IBL, RayFusion yansıması — W2a CANLI 2026-12-21 (Studio + Player görsel onay). Gerçek yansıma ışınıyla SSR (B10) açık.
- [x] Sahne ve bulut gölgesi — W2b, IPC CANLI 2026-12-22 (bulut gölgesi gözle bakılmadı). RayFusion'ın güneş kaskadları ve bulut gölge haritası aynen okunur; su varken RT gölge kaskadları kapatmaz.
- [ ] Kümelenmiş yerel ışıklar (W2c).
- [x] Su derinliği ve hareket vektörleri; FSR, TAA ve DoF ile doğru sıra (B11) — W2b, IPC CANLI 2026-12-22 (iz ve titreme gözle bakılmadı). Sıra: su → Hi-Z → derinlik birleştirme → TAA/FSR → sis → su altı → DoF. Hareket: önceki karenin dalga dokusu; köpük akıntıyla taşınır.
- [ ] K4 ve K5: halka başına oturtma, geomorph, eğim varyansı, ufka kadar yüzey.
- [ ] Batık geometriye kostik izdüşümü, `ior` bağlantısı.
- [ ] Köpük için gerçek doku seti ve ışıklandırma.

**Kabul:** Gün batımında yansıma gökyüzüyle aynı renkte. Bulut ve ağaç gölgesi su üstünde görünür. Kamera kaydırmada köşe yüzmesi ve hayalet izi yok. Süre bütçesi §6 içinde.

### W3 — Path tracer ve sinematik çıktı
- [x] §3.5 geometrisi (B1), gerçek kırılma ve su altı ortamı — W3a CANLI 2026-12-21. Gölge ışını açık (W3b).
- [x] Çevrimdışı render ve animasyon dışa aktarımı FFT'yi kare zamanında günceller; viewport açık olmak zorunda değil — W3a (RT cihazının kendi FFT örneği).
- [ ] Köpük yansıtıcı malzeme olarak (K13); V4 materyali yüzey isabetinde kullanılır; photon kostikleri.
- [ ] Hareket bulanıklığı: alt kare dalga örneği. Denoiser AOV'leri.
- [ ] Çevrimdışı kalite seviyesi (512² ve üstü FFT, ek ince kaskad).
- [ ] Su parametreleri için keyframe ve undo/redo.

**Kabul:** Kullanıcı mesh'i olmayan okyanus `render.start` çıktısında görünür. Aynı kare temiz başlangıçtan iki kez aynı görüntüyü verir. Aynı zamanda raster ve RT siluetleri çakışır.
**Sinsi arıza:** Viewport daha önce çalışmışsa RT bayat ama makul bir dalga gösterir; test **arayüzsüz / ilk kare** ile yapılır.

### W4 — Kıyı, derinlik ve etkileşim
- [x] Arazi yüksekliği ve statik engellerden derinlik + işaretli mesafe alanı (W4a: sahne mesh'lerinden, değişince tam yeniden pişirme; kısmi yenileme yok) (B7).
- [ ] Göl şekli: arazi taşma dolgusundan kapalı kıyı (K9), gölde fetch'e bağlı dalga.
- [~] Sığlaşma ve kırınım; `heightOffset`'in köşeye uygulanması; tırmanma ve çekilme. (W4a: derinlikle genlik sınırı + kıyı köpüğü; yönlü kırılma dalgası ve kırınım yok.)
- [x] SWE ve yerel köpüğün yüzeye bağlanması; dünyaya kilitli kaydırma, sabit alt adım (B6). (W4b: dalga denklemi alanı, 64 m toroidal pencere, 1/60 s su saati adımı; yalnız raster, RT W4b-2; yazıldı, derlenmedi.)
- [~] İz kaynakları: rijit cisim, karakter, tekne, yağmur halkaları. (W4b: Jolt dinamik cisimler [tekne dahil], oyuncu kapsülü, betik, analitik yağmur halkaları; NPC yok.)
- [x] Arazi, kaya ve bitki tabanında ıslaklık bandı; raster ve RT'de aynı. (W4a-3: swash izinden analitik ıslak kum + kuruma; yazıldı, derlenmedi.)

**Kabul:** `water.shore_status` gerçek arazi alanını raporlar. Yürüyen karakterin izi ekranda görünür ve kamera hareketinde dünyada sabit kalır. 30 ve 120 FPS'te iz hızı aynı.

### W5 — Oynanış, fizik ve ses
- [ ] Karakter: sığda yürüme, yüzme, dalma, sudan çıkma; akıntı sürüklemesi; nefes süresi oyun modülünde.
- [ ] Genel olaylar: `water.entered`, `water.exited`, `water.submerged`, `water.surfaced`, `water.splash`.
- [ ] Sıçrama → `TransientVfx`; çıkış → `VulkanLensWeather`; su altı alçak geçiren filtre ve su gövdesine bağlı ortam sesleri.
- [ ] Tekne: gövde örnekleme noktaları, itki ve dümen, yüzey dikey hızı, yönlü sürükleme.
- [ ] NPC navigasyonunda derinlik ve geçiş maliyeti. Dalga yüksekliği navmesh'i etkilemez, yalnız durgun kot kullanılır.
- [ ] Clip mesh'i / hacmi; tekne içi, tünel ve mağara. Portal türlerinden kullanılmayan silinir.

**Kabul:** IPC ile sürülen senaryo: karakter yürüyerek girer, yüzer, dalar, çıkar; olaylar sırayla ve birer kez gelir. Tekne 10 dakika boyunca devrilmeden ve görünen yüzeyden ayrılmadan durur.

### W6 — Akarsu sistemi
- [ ] Araziye oturma ve yatak oyma; kıyı eğimi.
- [x] Sorgu ile mesh'in aynı eğriyi kullanması (K10) — W6a, canlı.
- [ ] Çatal, birleşim, göl ve deniz ağzı; kot, akış ve renk geçişi.
- [x] `Flow` dokusu, engel etrafında sapma, çift fazlı akış; iz ve yağmur halkası nehirde — W6a, canlı.
- [x] Çağlayan ve şelale: ayrı perde geometrisi, dip havuzu köpüğü, serpinti ve ses — W6b, IPC CANLI 2026-12-22 (görünüm ve ses kabulü açık).
- [x] W6d: eğri viewport'ta çizilir ve elle düzenlenir (`water.river_edit`, `RiverGizmoUI`), tek geri alma adımı — IPC CANLI PASS 2026-12-22, fareyle denenmedi.
- [ ] W6d: basamaksız eğim, taşmayan genişlik, katlanmayan viraj; döşenebilir köpük/dalgacık dokusu, su derinliğiyle ölçülen kırılma, havalı su, kabaran perde — derlendi 2026-12-22, görünüm kabulü açık. Aynı doku okyanus ve kıyıda henüz kullanılmıyor (W2c).

**Kabul:** Arazi grafiğinden üretilen nehir havada kalmadan göle bağlanır. Şelalenin perdesi, köpüğü ve sesi aynı gövdeden sürülür.

### W7 — Yüksek kalite sinematik ekler
- [ ] Kırılan tepeden sprey ve köpük parçacığı (mevcut GPU parçacık / whitewater sistemi).
- [ ] Yakın plan etkileşim için FFT yüzeyi ile parçacık sıvı domain'inin sınır eşleşmesi.
- [ ] Devrilen dalga: yükseklik alanı bunu gösteremez; yerel sıvı domain'i ya da özel mesh ile. Yöntem ölçümle seçilir.
- [ ] Menisküs, hacimsel su altı ışık huzmeleri, gemi dümen suyu.

### W8 — V3'ün sökülmesi ve ürünleştirme
- [ ] V3 proje içe aktarma testi geçtikten sonra `WaterManager`, `RiverManager`, `WaterSystemHost`, eski UI ve CUDA kancaları sökülür. `scene_ui_water.hpp` şimdiden ölü.
- [ ] `TerrainNodesV2` yalnız V4 gövdesi üretir.
- [ ] Android: depolama dokusu biçim denetimi, çalışma zamanı kalite seçimi, 64² profil.
- [ ] Büyük dünyada gövde ve kıyı alanı akışı; oyun kaydında su durumu.

**Bağımlılık:** W0 → W1 → (W2, W3) → W4 → (W5, W6) → W7. Kullanılmayan V3 dosyaları daha erken silinebilir; kalan V3 sökümü W3 ve W6'dan sonra.

---

## 5. Kabul sahnesi ve testler

`RoadValley.rtp` varsayılan proje olmaya devam eder, ama **içinde su yok** (`water_surfaces` ve `rivers` boş, `water_v4` kaydı yok). W0'da ayrı bir yerel su sahnesi IPC betiğiyle kurulur:
açık okyanus + farklı spektrumlu göl, eğimli kumsal, kayalık kıyı, nehir → göl bağlantısı, bir düşü, yüzen kutu ve küre, clip hacmi, gündüz / gün batımı / fırtına ayarı. Kullanıcının RoadValley dosyasına izinsiz su eklenmez.

| Test | Yakaladığı hata |
|---|---|
| `Hm0` ve tepe periyodu | B4 |
| CPU–GPU yükseklik ve normal farkı | B3, K1 |
| Zaman sarma, döngü kapanışı, ilk kare render | B2, K7 |
| Mesh'siz okyanus render'ında su pikseli sayısı | B1 |
| İki gövde, iki spektrum | B5 |
| Her parametreyi uçlara çekip çıktının değiştiğini doğrulama | §2.4'teki etkisiz alanlar |
| JSON gidiş-dönüşünde bütün alanlar | Sessiz kayıp |
| 17 gövde, 5 clip hacmi | K12 |
| Nehir noktalarını sürekli düzenleme | B9 |

Şu an `tests/water_v4_core_test.cpp` ve `scripts/test/test_water_v4_ipc.py` CRUD, sorgu ve mesh topolojisini denetliyor; yukarıdakilerin hiçbirini denetlemiyor. `water.query` ve `water.cascade_info` salt okunur olduğu hâlde `SceneWrite` yetkisi istiyor, W0'da düzeltilir.

---

## 6. Süre bütçesi **[ÖNERİ, ölçülmedi]**

W0 zamanlayıcıları geldikten sonra gerçek değerlerle değiştirilir.

| Aşama | PC 1080p | Android |
|---|---|---|
| Dalga FFT | 0.4 ms | 0.8 ms |
| Yüzey çizimi | 1.0 ms | 2.0 ms |
| SWE + yerel köpük | 0.3 ms | kapalı ya da 64² |
| Su altı | 0.5 ms | 1.0 ms |

---

## 7. Dosya yerleşimi

- **Çekirdek:** `WaterTypes.h`, `WaterWorld`, `WaterQuery`, `WaterCascadeManager`, `WaterInteractionQueue`, `WaterShoreField`, `WaterShoreline`, `WaterRiverMesh`, `WaterUnderwater`, `WaterPhysicsBridge`.
- **GPU:** `WaterVulkanRenderer`, `WaterGpuAbi.h`; W1'de `WaterSpectrum` (CPU `h0` ve sorgu) eklenir.
- **API:** `Api/RtApiWater.h`, `RtApiWater.cpp`, `RtIpcWater.cpp`, `RtPythonWater.cpp`.
- **Shader:** `water_common`, `water_fft_{spectrum,ifft,combine}`, `water_swe_step`, `water_foam_update`, `water_clipmap.vert`, `water_raster_slw.frag`, `water_river.{vert,frag}`, `water_underwater.comp`, `water_shore_{flow,break}`, `water_rt_{shade,bridge}`.
- **Ortak, dikkat isteyen dosyalar:** `VulkanBackend.cpp`, `VulkanViewportBackend.cpp`, `TerrainNodesV2.cpp`, `RtIpcMethodDescriptors.cpp` (üretilmiş). Dokunmadan önce `AJAN_KOORDINASYON.md` okunur.

---

## 8. Geçmiş

- **2026-12-20, Faz 1–7 ve Paket 1–7:** Prototip yazıldı. Ayrıntılar `AJAN_KOORDINASYON.md` §2'de. Stockham FFT, sarmalı Hermitian indeks, 3 kaskad `REPEAT` örnekleme, sızdırmaz halka dikişi ve RT binding 41–43 bu partilerden kaldı.
- **2026-12-20, denetim:** Panoda "Kapanış özeti §6" olarak anılan bölüm bu dosyada bulunamadı; içeriği burada temsil edilmiyor. Eski P0–P5 listesi W0–W8 ile değiştirildi.
