# Ada macerası: iş paketleri

> **Durum:** AKTİF — 2026-12-23. Kullanıcı Codex ve Antigravity'nin boşta olduğunu ve kullanılmasını istedi. Tasarım kararı ve birleştirme Claude'da. Bağlam: [HANDOFF_ISLAND_ADVENTURE.md](HANDOFF_ISLAND_ADVENTURE.md).

## Ortak kurallar

- **Studio ve Player tek elden kullanılır.** Claude A2 için kullanıyor. Panoda §4'te "STUDIO BOŞ" yazana kadar uygulamayı açmayın, `x64/Release`'e yazmayın.
- `scripts/island/*.py`, `island.json`, `AJAN_KOORDINASYON.md` dışındaki notlar ve `NEXT_BUILD_CHECKS.md` Claude'da. Siz yalnız paketin altında yazan dosyaları oluşturun.
- Var olan motor kaynağına doğrudan yazmayın: değişiklik yama olur. Kaynakta derleme bekleyen dört dosya var: `WaterCascadeManager.cpp`, `WaterVulkanRenderer.cpp`, `TerrainManager.cpp`, `TerrainNodesV2.cpp`. Yamayı bu hâllerinin üstüne hazırlayın.
- C++ derlemesini kullanıcı alır. `/Zs` için `scripts/dev/Invoke-ZsCheck.ps1`. Commit ve `git add -A` yok. Bridge klasörlerindeki dosyalar değişmez ve repoya kopyalanmaz.
- Çekirdeğe "ada" adı girmez, çözüm genel motor özelliğidir.
- Cevap: ne yapıldı, hangi denetim hangi sayıyla geçti, ne denenmedi. En çok on satır, panoda §4'teki maddenin altına.

- **Bridge izni (kullanıcı, 2026-12-23):** Quixel Bridge açık; kaplama, 3B varlık, çayır ve çim eksikse indirilebilir. Önce eldeki 39 bitki ve 149 yüzey. Eksik olan ad, asset kimliği, çözünürlük ve gerekçesiyle `ISLAND_PLANTS.md` içindeki "İndirilecekler" tablosuna yazılır. Bridge'i sürebilen ajan yalnız o tablodakileri indirir; süremeyen tabloyu bırakır, kullanıcı indirir. Hedef `E:/bridgeKlasoru/Downloaded`, 2K doku, bitkide LOD'larıyla. Satın alma ya da hesap ayarı yok.

## Codex

### C1. Patika yürüyüş denetimi (önce bu)

`scripts/test/rt_trail_walk.py` + sahte IPC testi `scripts/test/test_rt_trail_walk.py`.
Player'da oyuncuyu bir nokta listesi boyunca `game.input_inject` ile yürütür. Girdi: `[[x, z], ...]` JSON dosyası. Başlangıçta oyuncunun ilk noktaya nasıl konacağını koddan bulun; yol yoksa bunu açıkça yazın, Claude oyunu o noktada başlatır.
**Bitti:** çıktı her noktada geçen süre, takılma (2 sn'de 0,5 m'den az ilerleme), düşme, çizgiden en büyük sapma, toplam süre ve ortalama kare süresini verir. Takılma varsa çıkış kodu 1 ve dünya koordinatı. Kontrolcüsü olmayan projede anlaşılır hata. Kaydetmez.

### C2. Arazi ayrıntı kademesi

Ölçülen durum: 2048² arazi tek mesh, her karede 8.380.418 üçgen ve 2 çizim. Çıplak ada 1080p'de 7,5–9,0 ms. Kaynakta araziye ait kademe ya da parça kodu bulunamadı. Orman gelmeden bu bütçe açılmalı.
1. Önce yazılı tasarım: raster ana geçiş, derinlik ön geçişi, gölge kademeleri, RT yapısı ve karakter çarpışmasının bugün aynı mesh'i nasıl kullandığı (dosya:satır). Beklenen kazancı üçgen sayısıyla gösterin. 1 ms'den az çıkıyorsa durun ve öyle yazın.
2. Yama: `docs/dev/TERRAIN_LOD.patch`. Raster ve gölge için parça + görünürlük eleme + ekran hatasına göre kademe. RT, yükseklik sorgusu ve çarpışma tam çözünürlükte kalır.
**Bitti:** parça sınırında çatlak ve geçişte sıçrama yok (bağımsız testle), kademe seçimi kamera sabitken değişmez, ayarlar ve sayaçlar IPC + Python + yetki + tarif katmanlarında, `/Zs` iki hedefte geçer, `git apply --check` temiz.

### C3. Araziden otomatik bitki örtüsü (C1'den sonra, C2'den önce; kullanıcı istedi)

Kullanıcının sorusu: "vegetation sistemimiz otomatik arazi, iklim, konuma göre ağaç, çalı üretebilecek mi". Bugünkü durum (Claude, koddan): `src/Vegetation/BiomeRules.h` üç profil tanıyor (grass, oak, pine), bir noktanın sıcaklık/nem/eğim/yüksekliğinden çarpan hesaplıyor ve yalnız VAR OLAN grubun hedef sayısını öneriyor (`RtApiEcosystem*.cpp`). Tür seçme, üretme ve dağıtma zinciri yok.
Yapılacak: bir arazi ve tür listesi alıp önce **plan**, sonra **uygula** işlemi. Plan araziyi örnekler ve tür başına alan, sayı, yükseklik/eğim aralığı, neden seçildiği ya da elendiğini döner. Uygula, türün bitkisini Vegetation Studio tarifinden üretir (ya da verilen varlığı kullanır), 2–4 varyantla dağıtım grubu kurar, tek geri alma adımıdır.
- Profiller veri dosyası olur; yeni tür eklemek C++ değişikliği istemez. Değerler yazar ayarıdır, ölçülmüş tür bilgisi diye sunulmaz.
- Komşuluk: orman içi gölge seven alt bitki, su kenarı türleri (nem ve suya uzaklık), ağaç sınırı üstünde yalnız bodur bitki. Patika, yol ve su dışarıda kalır.
- Aynı tohum aynı sonucu verir. Elle düzenlenmiş grubun üstüne yazmaz.
- Yama: `docs/dev/BIOME_POPULATE.patch`. IPC, Python, yetki, tarif ve Vegetation panelinden aynı işlem.
**Bitti:** bağımsız test: sıcak-nemli, soğuk-kuru, dik ve ağaç sınırı üstü örneklerde beklenen türler; toplam sayı üst sınırı aşmıyor; ikinci uygulama çoğaltmıyor; `/Zs` iki hedefte geçiyor.

## Antigravity

### A1. Bitki kuşakları listesi (önce bu, uygulama gerekmez)

`scripts/island/plants.json` + kısa gerekçe `docs/dev/ISLAND_PLANTS.md`.
Beş kuşak: kumsal kenarı, dere boyu, orman (4–190 m), çayır (vadi, ~90 m yükseklik), yamaç (195 m üstü). Yükseklikler deniz üstüdür; bölge sınırları `island.json` içindeki `zones` ile aynı kalsın.
Her tür için: kaynak (Studio ön ayarı `assets/vegetation/presets`, yoksa `E:/bridgeKlasoru/Downloaded`), tam yol, gerçek üçgen sayısı ve boy (dosyadan okunmuş), hektar başına adet, eğim ve yükseklik aralığı, ölçek dağılımı, LOD var mı.
**Bitti:** kuşak başına en çok altı tür. Önce Studio üretimi, Megascans yalnız Studio yetmezse ve nedeni yazılı. Toplam örnek ve üçgen tahmini tabloda. 100 bin üçgenden ağır model listede yok. İklim tek: ılıman-kuzey; tropik tür yok. Lisansı yazmayan dosya işaretli.

### A2. Ahşap yaya köprüsü (tarif)

`scripts/island/models/footbridge.json`: `model.*` dilinde tarif. Şemayı ve yazım kurallarını var olan `model.library` kaynaklarından alın.
Açıklık 8 m, yürüme genişliği 1,8 m, iki yanda korkuluk, taş ayak. Kuzey denizi yamaç istasyonuna uyan yıpranmış ahşap; `wear.*` için önerilen değerler ayrı alanda.
**Bitti:** çevrimdışı şema denetiminden geçer; "STUDIO BOŞ" yazılınca tek komutla üretilip ölçüsü ve üçgen sayısı doğrulanır.

### A3. İstasyon parça dökümü (öneri, karar Claude'da)

`docs/dev/ISLAND_STATION_PARTS.md`. 86 kütüphane modelinden dağ işaret istasyonuna uyanlar, eksik parçalar ve her eksik için en yakın Studio yolu. Model üretmeyin; üslup kararı beklenir.

## İkinci tur (2026-12-23, kullanıcı gözlemlerinden)

Birinci turun ortak kuralları geçerli: kaynağa yazmayın, yama verin; uygulamayı açmayın; `Island.rtp` üzerine kaydetmeyin. C2 ve C3 kaynakta. `material_preview_frag.frag` bugün değişti (arazi örtü katmanları 4–7, eğik bakışta normal bükme); yamayı güncel dosyaya karşı üretin. Shader yaması verirken bayrakları `compile_shaders.ps1 -ListPlan` çıktısından alın, `.spv` dosyalarını teslim etmeyin.

### Codex, sırayla C4 → C5 → C6

**C4. Dere suyu canlı görünsün.** Kullanıcı: "su altı fazla düz, berrak". Bugün `water_river.frag` sığ suda yatağı neredeyse cam gibi gösteriyor.
Yama `docs/dev/RIVER_SHALLOWS.patch`: yatak derinliğine göre bozulan kırılma, sığ ve hızlı yerde küçük dalga ve köpük çizgisi, durgun yerde (havuz) sakin yüzey, kıyıda ıslak taş bandı. Ölçüt akış hızı ve derinlik olsun, sahneye özel sayı olmasın. RT yolu aynı görünümü versin ya da farkı yazın.
**Bitti:** eklenen doku okuması ve tahmini maliyet yazılı, ayarlar IPC'den okunur ve yazılır, shader iki hedefte derlenir ve `spirv-val` geçer.

**C5. Arazi katman geçişi ve doku tekrarı.** Patikanın kenarı maske hücresi (1,17 m) yüzünden yumuşak ve ayrıntısız, uzak kayada doku tekrarı görünüyor.
Yama `docs/dev/TERRAIN_BLEND.patch`: (1) katman yüksekliğine göre keskin geçiş; taş çimin içinden çıkar. Megascans `*_Displacement.jpg` hazır; yeni malzeme alanı gerekiyorsa en küçük değişiklik. (2) Uzakta ikinci, büyük ölçekli örnekle harmanlama. (3) Dik yamaçta üç eksenli örnekleme; bugün xz izdüşümü kayada dikey uzama yapıyor. Üçü ayrı ayrı açılıp kapanır, örtü katmanlarını da kapsar, raster ve RT eşit.
**Bitti:** her birinin doku okuma sayısı, yakın/uzak davranış testi, varsayılan kapalıyken eski sahnede piksel farkı yok.

**C6. Uzak denizde seyrek koyu çizikler.** 580 m yükseklikten bakınca 3–6 km uzakta, dalgayla kayan koyu kısa çizgiler. Aday: `water_raster_slw.frag` içindeki `downReflect`; piksele sığmayan dalga yüzünü karartıyor. Pikselin sudaki ayak izine göre söndürün. Önce adayı hesapla doğrulayın ya da çürütün.
**Bitti:** `docs/dev/SEA_FAR_FACETS.patch`, 200 m'den yakın görünüm değişmez (sayıyla gösterin).

### Antigravity, sırayla A4 → A5 → A6

**A4. Dere ve patika çevresi için varlık seti.** `scripts/island/dressing.json` + kısa not. `E:/bridgeKlasoru/Downloaded/3d` (nature_rock_*, rock_granite, rock_sandstone), `3dplant` ve `E:/3d model_arsiv/fab_3d_models` içinden: dere içi taş (0,1–0,5 m), kıyı kayası (0,5–2 m), şelale dibi büyük kaya, su kıyısı bitkisi, patika kenarı ot ve çakıl. Her kayıt: yol, gerçek boyut, üçgen, LOD var mı, malzeme dokuları, lisans, önerilen aralık ve eğim. Dağıtım alanları hazır: `mask.gravel` (dere), `mask.worn` (patika).
**Bitti:** her yol var, aynı taş yan yana tekrar etmeyecek kadar çeşit, eksikler "İndirilecekler" tablosunda Bridge adıyla.

**A5. LOD üretimi.** A1 ve A4'te seçilen, LOD'u olmayan 5.000 üçgenden büyük modeller için Blender ile 3 kademe (%50, %20, %6), UV ve dikişler korunur. Çıktı `E:/RayTrophi_projesi/island_project/assets/lod/`, repoya girmez. Betik `scripts/island/make_lods.py`.
**Bitti:** kademe başına üçgen ve en büyük yüzey sapması tabloda, malzeme sayısı değişmemiş.

**A6. İstasyonun eksik dokuz parçası.** A3'te "eksik" dediğiniz parçalar için `.model` tarifleri, `scripts/island/models/` altına, köprü tarifiyle aynı şemada. `model.help` metnine ve kütüphanedeki örneklere uyun.
**Bitti:** şema denetimi geçer, ölçüler gerçekçi, her parçaya `wear` alanı.

## Üçüncü tur (2026-12-23 akşam, canlı ölçümden)

C4, C5, C6 ve `scatter.add_library_source height_m` KAYNAKTA; yamaları tekrar uygulamayın. C++ kaynağına yazmayın, yama verin. Görsel kalitenin asıl taşıyıcısı yol kenarındaki çim ve çiçek: kullanıcı bol istiyor. Kaynak `E:/bridgeKlasoru/Downloaded/3dplant`. Dokular 2K–8K gelir; oyuna en çok 1K, renk + saydamlık tek dosyada (RoadValley'deki gibi). `scripts/island/bake_cover.py` bunu yapıyor, örnek alın.

### Codex

**C7. Uzak ağaç kartı, ağacın kendisinden pişirilsin (en büyük kazanç).** Ölçüm: Player 1080p'de 5.000 biyom ağacı LOD kapalı 146–156 ms, açık 20–32 ms. Ağaç ancak 24 pikselin altında karta geçiyor; `proxy_instances` 0 kalıyor ve LOD2 hâlâ 38–49 bin üçgen. Eşiği 90 piksele çekince kart görünüyor ama kötü: `ensureScatterProxyMesh` (`VulkanViewportBackend.cpp:8959`) dilim başına ortalama UV alan dolu bir siluet kuruyor; köknar koyu ve turuncu yamalı koni, eğrelti ve çiçek dev düz blok oluyor.
Yama `docs/dev/TREE_IMPOSTOR.patch`: kaynağın GPU'da en az 8 yönden renk + saydamlık + normal atlasına pişirilmesi, kameraya göre iki komşu yönün harmanı, aynı ışık ve gölge yolu, kademe geçişinde dither. Kart yalnız ağaç boyundaki kaynağa; küçük bitkide kart yok, `cull_px` ile kaybolur. Disk önbelleği. Dolu siluet yolu tamamen sökülsün.
**Bitti:** kaynak başına bellek, pişirme süresi, IPC'den okunan kart sayısı, 90 piksel eşikte beklenen üçgen azalması; varsayılan ağaç eşiği bu kartla yeniden seçilmiş.

**C8. Biyom doldurma grupları rüzgârsız doğuyor.** `isFoliage` rüzgâra bakıyor, bu yüzden gölgeye tam ayrıntı gidiyor (`scatter.get_shadow` → `foliage:false`, `effective_lod_bias:0`). Ayrıca doldurma, hedefin 50 katı adayı bütün araziye dağıtıyor; dar maskede hedefin dörtte biri bile dolmuyor (60.000 → 15.063). Aday, maske ağırlığına göre seçilmeli. Bir de IPC'den geri alma yok; `history.undo/redo` önerin.
**Bitti:** `docs/dev/SCATTER_MASKED_FILL.patch`, dar maskede hedefin en az %95'i, aynı tohum aynı sonuç.

**C9. Studio'ya USD içe aktarma altyapısı (OpenUSD ya da TinyUSDZ, kullanıcı isteği).** Studio'nun "İçe aktar" yolu `.usd/.usda/.usdc/.usdz` açar; bu bir betik işi değildir. Depoda hiç USD kodu yok. Örnek veri `E:/bridgeKlasoru/Downloaded/tree_pack` (10 paket, 40 bitki). Dosya düzeni: Y yukarı, metre; bir gövde ağı + en üstte bir `PointInstancer` (150–3.941 dal), bazı dalların içinde ikinci bir `PointInstancer`; yüzler `GeomSubset` ile ayrılmış (`TwoSided*` yaprak, `Tileable*` kabuk); malzeme ve doku yok; iskelet var.
Önce kütüphaneyi seçin ve gerekçesini yazın: TinyUSDZ (küçük, Apache 2) ya da OpenUSD (tam, ama büyük). Ölçüt: bu 40 dosyayı referans ve iç içe instancer ile okuyabilmesi, exe ve DLL boyutu, derleme süresi, lisans.
Ana kural: **instancer açılmaz.** Kızılağaç A açılınca 756 milyon üçgen, açılmadan 0,7 milyon. Her prototip tek flat SoA ağ, örnekler InstanceGroup olur. Açılmış hâli sınırı aşan dosyada içe aktarma hata verip sayıyı söyler, belleği doldurmaz. Okuma arka planda. Player'a USD kütüphanesi girmez.
İlk parti: Mesh, Xform, PointInstancer (iç içe dahil), GeomSubset → malzeme, st, normal, UsdPreviewSurface, birim ve yukarı eksen. İkinci parti, ayrı yama: iskelet ve `*_DynamicWind.json` (eklem → `SimulationGroupIndex`). Bugünkü rüzgâr dalları geometriden çıkarıyor (`FoliageWindBake`), bu yüzden ikinci parti acil değil.
Bu, Studio'nun kendi yeteneğidir; oyundaki orman bunu beklemiyor, ağaçlar `bake_nanite_trees.py` ile oyuna hafif GLB olarak giriyor.
**Bitti:** `docs/dev/USD_IMPORT.patch`, IPC + Python + yetki + tarif; 40 dosyanın tablosu (süre, bellek, prototip, örnek, üçgen) ve Blender'ın `pxr` okumasıyla aynı sayılar.

**C10. Taranmış ağaçlardan ölçü al, Vegetation Studio'yu güçlendir (C9'dan bağımsız, kullanıcı isteği).** Hedef, hazır ağaç paketine ihtiyaç bırakmamak. Geometri kopyalanmaz, ölçü alınır. Yön notu: `VEG_HANDOFF.md`, son bölüm. Okuma örneği: `scripts/island/bake_nanite_trees.py` (Blender'ın `pxr`'ı ile; C++ USD kodu gerekmez).
1. Betik `scripts/veg/measure_scanned_trees.py`: `E:/bridgeKlasoru/Downloaded/tree_pack` altındaki 40 bitki için dal sırası başına sayı, açı, uzunluk oranı, kalınlık oranı ve incelme, gövde eğriliği, ilk dal yüksekliği, taç biçimi, dal ucu başına yaprak, yaprak boyu ve eğimi. Çıktı tek JSON.
2. Aynı ölçüler Studio'nun meşe, akçaağaç, kızılağaç, söğüt ve çam üretiminden alınır; tür başına fark tablosu.
3. En büyük üç fark üreticide kapatılır (yeni sabit değil, tür ayarı ya da kural). Yaprak dokusunda `scripts/island/leaf_paint.py` yaklaşımı (kalıp + damar + ton + leke) `PttMaps` için değerlendirilir.
Dosya tuzakları: ağın eklem sırası iskeletinkinden farklıdır (adla eşle); meşede uç eklemler konumsuzdur, hepsi (0,0,0)'da durur; bazı dallar dosyada köke bağlıdır.
**Bitti:** JSON, önce ve sonra fark tablosu, `docs/dev/VEG_SCANNED.patch`; panel, IPC ve Python'dan aynı ayarlar.

**C11. Kütüphane bitkisinde parlaklık (küçük, ilk bu).** `scatter.add_library_source` ile gelen GLB'de `roughnessFactor` 0,95 iken `material.get_param roughness` 0,30 döndü; yapraklar göğü yansıtıp mavi görünüyordu. `GltfDirectReader.cpp:653` değeri doğru yazıyor, sonraki adımda eziliyor ya da okuyucu başka yerden okuyor. Sebebi bulun, yamayla düzeltin. Geçici çare `plants.py` sonunda.

### Antigravity

**A7. Alındı.** USD ağaçlarını oyuna indirme işini Claude yaptı (`scripts/island/bake_nanite_trees.py`). Sizin sıradaki işiniz A8.

**A8. Yol kenarı bitki seti.** `scripts/island/island.json` içindeki `cover_assets` listesini genişletin: 6 çim, 8 çiçek, 3 eğrelti, 2 yonca; İskoçya kıyısına uygun, tür başına 3–4 varyant, model başına en çok 1.500 üçgen (LOD0'dan başka kademesi olmayanlar için Blender decimate). Her türe gerçek boy, m² başına yoğunluk ve kaç metrede bir öbek önerin.
**Bitti:** `bake_cover.py` hepsini üretir, tablo `ISLAND_DRESSING.md` içinde.

**A9. Yaşayan ada için katı cisim seti (önce bu).** Kaynak sırası: 1) Studio'nun hazır model kütüphanesi (`model.*`, 86 model), 2) yeni `.model` tarifi, 3) yalnız ikisi yetmezse Megascans/Fab. Liste: iskele ve bağlama babası, sandal, balık ağı ve şamandıra, sandık ve fıçı, çit ve kapı, yol tabelası, basamak ve korkuluk, dinlenme bankı, kamp yeri (ocak, kütük, fener), taş duvar parçası, küçük depo kulübesi, telsiz dolabı, kablo makarası. Her parçada gerçek ölçü, 3 yıpranma düzeyi (`wear`: yeni, kullanılmış, terk edilmiş) ve deniz tarafında tuz ve pas.
**Bitti:** `scripts/island/models/` tarifleri şema denetiminden geçer, `ISLAND_DRESSING.md` tablosunda parça, kaynak, ölçü, üçgen, yıpranma; aynı parça yan yana gelince tekrar belli olmaz.

**A10. Yerleşim planı.** `scripts/island/props.json`: patika boyunca (`trail.json`, 648 m) duraklar, her durakta hangi parça, konum, dönüş, yıpranma, neden orada. Oyuncunun gözünü bir sonraki hedefe götürür; patikanın 2 m içi boş kalır, dere ve köprü kapanmaz. İstasyonun 9 parçası (A6) da burada.
**Bitti:** dosya + yukarıdan tek şema; çakışma denetimi betikle.

**A11. Karakter dökümü.** Karakterler RoadValley oyunundan alınır, yenisi üretilmez. Oyuncu ve NPC'ler için: model yolu, iskelet, animasyonlar, sesler, lisans, üçgen ve doku boyu; ada hikâyesinde kime dönüşebileceği (istasyon görevlisi, balıkçı, yürüyüşçü) ve gereken küçük değişiklik. RoadValley dosyaları yalnız okunur.
**Bitti:** `ISLAND_CHARACTERS.md`, durum satırı ve indeks kaydıyla.

Ortak: Studio Claude'da açık, siz açmayın; önizleme Blender ile. Ekran görüntüsü repoya girmez.
