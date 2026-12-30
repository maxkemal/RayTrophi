# HIZ-2 / madde 4: hair.update taranmış yele korunumu

**Durum:** kaynak, 4/4 gerçek Studio/Player /Zs ve bağımsız kılavuz/çağrı-yolu sınaması tamam. Yeni derleme ile canlı IPC kabulü henüz yapılmadı; bu alt iş Studio/Player oturumu açmadı, tam derleme ve shader değişikliği yok.

## Düzeltme

Önceki saç facade'ı her hair.update çağrısında regenerateGroom yapıyordu; görünürlüğe dokunmak bile scalp'tan normal doğrultusunda yeni kılavuzlar üretiyordu. Artık HairGroomEdit.h değişen alanları ayırır:

| Değişiklik | Motor yolu |
|---|---|
| visible; özdeş güncelleme | yalnız görünürlük, dirty ve çizim; özdeş çağrı no-op |
| clumpiness, children_per_guide, child_radius | mevcut kılavuzları kullan; ortak çocuk üreticisi veya procedural modda yalnız parametre; fizik çözümü/yeniden örnekleme yok |
| kalınlık | aynı kılavuz noktaları; yarıçap profili, çocuklar |
| length ve length_variation | kökten göreli ölçekleme, mevcut taranmış/dinlenme/önceki dinamik yollar ve sabit kökler |
| curl, wave, frizz, roughness, gravity, force_influence | var olan groomedPositions üzerinden restyle |
| fizik katsayıları, tangent, spline, subdivision | parametre; guide topolojisi sabit. Dinamik aç/kapa uygun eski simülasyon durumunu sıfırlar |
| guide_count, points_per_strand, use_mesh_map; açık mesh map ile lift | yalnız bu durumda eski kaynak yeniden örnekleme yolu |

Length variation için kayıtlı strand.randomSeed ile deterministik göreli uzunluk çarpanı uygulanır; özgün uzunluk farkları ve sıfır uzunluklu maske kökleri korunur. length, length_variation ve radii sonlu/geçerli olmalıdır. API'de belirtilmeyen defaultMaterialID kaybolmaz. hair.apply_preset aynı updateHairGroom üzerinden geçer. Yeni in-place komutu görünürlük/çocuk ve parametre undo/redo'sunda groom'u silmez, kılavuz vektörünü kopyalamaz, dinamik çözücüyü çağırmaz; esas guide şekli değişecekse rollback için kılavuz snapshot'ı önceden hazırlanır. Bu yolda hiçbir material ya da cinematic_bounces kaydı silinmez.

HairSystem.cpp ortak interpolateChildren üreticisini GroomEdit::refreshChildren olarak paylaşır; mevcut member sarmalı kilidini korur. HIZ-2 kare yüzeyi önbelleği (frameSurface) kullanılır. markDirty sayaç/güncel yüzey ve BVH işaretini günceller. API update aktif render sırasında değişiklik yapmaz. HairSystem.h değiştirilmedi (209 TU); yeni özel başlık HairGroomEdit.h maliyeti **2 TU**.

## Gerçek sınamalar

MSVC Release seçenekleri, /std:c++20 /Y- /Zs (sadece mevcut proje ayarları/toplu derleme yok):

| Kaynak | Studio | Player |
|---|---:|---:|
| RtApiHair.cpp | 0 / 12,03 s | 0 / 11,74 s |
| HairSystem.cpp | 0 / 13,42 s | 0 / 12,06 s |

Bağımsız native scripts/test/test_hair_style_update.cpp gerçek üretim politika/ölçü yordamı ve Vec2/Vec3 ile çalıştı: 32 eğri ve taranmış kılavuz, 256 nokta; görünürlük, clumpiness/çocuk parametresi ve parametre geri dönüşü bit eşit, kök/barycentric/ID/rest/prev verileri sabit, uzunluk ölçeği ve radius uçları geçti; yeniden üretim koşulları doğrulandı. Native 0,037 s, exit 0. Bu, canlı SceneHistory testi değildir.

scripts/test/check_hair_style_update_scope.py: gerçek facade ve preset geçişi, görünürlük/çocuk değişiminde guide kopyası ve dinamik/yeniden üretim çağrısının bulunmaması, ortak child generator ve dirty cache doğrulandı. Log: docs/dev/.captures/hiz2/update/results.json ve *.log.

**Yeni derlemede canlı kabul:** oynatma duraklatılmış, taranmış yeleli at olan atılabilir sahnede
python scripts/test/rt_hair_style_update_ipc.py --groom <yele-adı> --disposable-scene --also-topology
(doğrudan gizle/göster, clumpiness, childRadius, çocuk sayısı, gerçek undo/redo: hair.get include_strands nokta float bitlerinden SHA256; preset ve gerçekten yeni topoloji için kök/sayı/geri alma kontrolü). Test kendi tarihçe kayıtlarını geri alır; sahneyi kaydetmez. 20:58 executable eski hatalı çağrı yolunu içerdiğinden yeni kod kabulü sayılamaz.
