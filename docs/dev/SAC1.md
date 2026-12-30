# SAÇ-1 · Hafif S dalgalı, hacimli yele ve kuyruk

**Durum:** Kullanıcının 20:40 yeni tarifi C kalıcı üreticiye işlendi. 20:09 motoru ile sekiz gerçek render; kaynak /Zs ve çevrimdışı kabul geçti. 30 FPS hedefi eski motor tam kürkte FAIL; kaynak önbellek/iş parçacığı düzeltmesi yeni derleme bekler. Görsel kararı kullanıcı/Claude verir. G-3 ve BÖL-1 başlamadı.

## 1 ve 3 · Malzeme ve geometri
- 20:09 exe SHA 0C94B6A64B1842422CDCDCFB665A1D753E2EDD5271ED3A0CF7F21988C8525441. Kanonik horse.rtanat source/Release SHA 5caf201267a2e086fc38c5475af011af47d84c065afbfe0e82b1ce269bd4bbd3 korundu. Shader/SPV yok; VulkanShapePass sayaç alanına dokunulmadı.
- Gerçek aynı eski head 2 malzeme × 2 güneş yönü (32 spp). Silk .16/.22/.10 ile neutral highlight ROI IoU .216, merkez (1187,418)→(1252,455), luma P95 .444/.375; soft .20/.26/.20 daha yayvan (.399/.359). Silk seçildi. R lobu hareketi fotoğrafta görünür; TRT sıcak şerit bazı açılarda görünür, ayrı BSDF lobe readback değildir. Melanin mode 1 .31 / kızıllık .12, randomValue .035 / randomHue .018 gerçekten strand randomization yoluna giriyor; tint 0; 3 sinematik sekme. Kısa coat .34/.36/.76 ara değer, tint .25 sıcak; güçlü ışığa dönük sırtta hafif parlama, tam gölgede değil.
- A ilk dolgun saç ama düz alt kenar. B düzensiz katman ve tutam. Kullanıcı yeni tarif C (hafif S kıvrımı, dipte ayrık, uçta hafif yaklaşan çocuklar): kalıcı üretici HorseLongGroom.h/BodyMane.cpp, yeni atın Add fur / hair.create yolunda. Aynı kaynak bağımsız C++ fixture üretir; geometry_selected ve geometry_c'nin üç JSON + üç .bin'i 6/6 bayt eşit. A/B/C ve eski SİN-1C ayrı korunur. Yeni at çıplak kurulunca kendiliğinden kürk eklenmez. Oyun kartında eski tek bütçe korunur.
- 1.312 yele +224 perçem +896 kuyruk guide, 45 child/guide = 111.872 uzun; 109.440 çocuk, her kök farklı, gerçek alan örneklemesi. Yele kök şeridi 39,45 mm (4 cm içinde); çocuk root gap .000211 mm, kök çekimi 0, uç çekimi yele P95 1,00 mm/kuyruk 1,81 mm, maksimum 3,96 mm teorik sınır. Kuyruk genişliği ortada 268 mm, uçta118 mm. Dalga gerçek CP; gölge normal/renk hilesi yok. C süreci ve yerel temas denetimi: SAC1_GEOMETRY.md.

## 2 · Malzeme API
SAC1_API.md: hair.get mevcut material adı + material_params 23 alan; hair.update material_params kısmi/atomik (RTP alan adları), gereksiz geometri/child üretimi yok. Paylaşımlı materyale yerel kopya, undo/redo değer/bağ, kayıt. Create history üç uzun groom sekme bütçesini registry silinmeden alır. Native 23 alan +17 invalid, değer snapshot ve texture identity testleri PASS; yeni Studio gerçek SceneHistory/IPC/Python/undo smoke ayrı. Örnek:
rt.hair.update("Yele", material_params={"roughness":0.16,"radialRoughness":0.22,"specularTint":0.1,"colorMode":1,"melanin":0.31,"melaninRedness":0.12,"randomHue":0.018,"randomValue":0.035,"tint":0.0})
Kıl başına pigment değişimi explicit absorption modunda uygulanmaz; burada melanin modu kullanılır.

## 4 · Hareket / kök
- 1.312 yele kılavuzu, 61 gerçek dörtnal örnek zamanı/60 Hz, gerçek 24 kapsül ve deri, 2.400.960 kontrol ve segment-orta örneğinde 0 içeri giriş, RMS uç gecikmesi 17,45 mm, tutamlar arası 15,69 mm, kök .000084 mm. Yeni lokal doğrudan boyun temasında kök sabit, cache edilmiş vertex normal, önceden komşu destek; karede global üçgen taraması yok. Offline örneklenen kılavuz çözümü; bütün çizilen GPU çocuk/continuous B-spline çarpışmasızlık garantisi değildir. Yeni kaynak 20:09 exe içinde değil.
- Gerçek 20:09 C dörtnal kare15 ve oynatma sonrası üç groom (mane IPC ilk 1000, perçem224, kuyruk896) 0,000312 mm worst, CPU örneği+asset paleti, GPU çocuk readback değil; 0,3 mm gate geçti. Bütün guide köklerinin bağımsız fixture denetimi yukarıda.

## 5 · Gerçek render ve performans
- Her C açısı 130° / 40° güneş azimutu, yükseklik35°, intensity10, size.6, atmosfer1, lineer post 1.15; 32 spp native Vulkan RT, 1680×945, giderici kapalı. 4 ayrı temiz süreç, her birinde yalnız güneş azimutu değişen iki gerçek görüntü. Aynı kamerada parlama alanının değişimi sabit uzun saç ROI'lerinde ölçüldü (luma>.18, chroma<.12, IoU; izole R/TT/TRT okuması değil).
| C açı | 130/40 süre (s) | Peak süreç GB | Parlak ROI IoU |
|---|---|---:|---:|
| c01_head |23,55 / 22,11|4,276|0,477|
| c02_mane_top |26,31 / 16,66|4,276|0,251|
| c03_tail_rear |25,34 / 30,83|4,276|0,064|
| c04_gallop |15,74 / 15,75|4,294|0,350|
Sekiz PNG farklı SHA ve doğru boyut/örnek doğrulanmış, en büyük peak 4.293.771.264 B <6GB. Gerçek 1M kısa+111.872 uzun, gallop authored_clip Sin1Gallop frame15, diğerleri bind. Başta yumuşak kıvrımlar ve ayrı katlar, üstten iki yan, kuyruk radial dolgun; halen parlak gümüş renkli bandın görünümü ve küçük tek pikselli firefly görsel karardır. G-3'teki firefly/gölgeye dokunulmadı. Her iki ışık için c01_head_sun130.png gibi adlar; dört native RTP horse_sac1_c_{head,top,tail,gallop}.rtp, .bin/.shared beraber. Gallop açarken Scene→Pose→Sin1Gallop→Scene→Animated→frame15. Renderler 20:09 exe, yeni temas/performans kodu değil.
- Tam C Material+fast_raster+capture gerçek iki pencere 0,3112/0,3142 FPS, A/B karşılaştırmaları ~0,3 FPS. 42 FPS kabulü kürksüzdü! A render.hair.upload 2,3–2,65 s/kare, sim.hair.step ~167–172 ms/çağrı (bir groom'un yüzey/guide/dinamik maliyeti, alt adım değil); B yalnız uzun görünür 0,731 FPS, kısa görünür 0,294 FPS. SAC1_PERF.md. Kaynakta rasterside deterministic bind/nearest3/sample cache, ortak üretici ve bağımsız blok parallel yazım; 400×24 458.497 float bit eşit, 14,22→2,64 ms küçük CPU test; 400×12 guide 16 adım tek/dört thread bit eşit. Tel/görünürlük/LOD düşürülmedi. Full raster 292 MB/kare line buffer/transfer hâlâ var; yeni derleme 30 FPS gate HENÜZ PASS değil, gerekirse GPU raster kendi aygıtında kalıcı child/guide üretimine sonraki yetkili iş. Yeni sayaçlar render.hair.raster_lines / render.hair.raster_transfer.
- 16 benzersiz Release config/TU /Zs PASS (API 9; geometry 7; perf 8 örtüşen son Renderer ve HairSystem/BodyMane/Skinning tekrarları). Native material test, raster bit eşitliği, dynamic determinism, gerçek geometry/children/motion, 1115 metod/49 prefix IPC audit (1101 descriptor), check_file_growth.py OK. Büyük başlık yok, yeni guard baseline yükseltilmedi. Yeni tam build/link ve canlı kabul yapılmadı.


> **Durum:** ARŞİV — 20:58 derlemesinde canlı kabul: yele, malzeme, temas, kökler geçti; tam kürk hızı 0,63 kare/s kaldı, devamı `ANATOMY_WORK_PACKAGES.md` HIZ-2.
