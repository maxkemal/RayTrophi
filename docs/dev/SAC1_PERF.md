# SAÇ-1 — Tam yoğunlukta oynatma

> **Durum:** ARŞİV — 20:58 derlemesinde canlı kabul: yele, malzeme, temas, kökler geçti; tam kürk hızı 0,63 kare/s kaldı, devamı `ANATOMY_WORK_PACKAGES.md` HIZ-2.

**KISMİ: 30 kare/sn geçmedi.** Canlı sayılar 20:09 motorundan; son kaynak bu çalışmada Studio/Player olarak derlenip çalıştırılmadı. HIZ-1'in tüysüz 42 FPS sonucu bu sahnenin sonucu değildir.

## Canlı A ölçümü (önce)

Gerçek at, dört groom görünür, material + fast_raster, viewport capture açık, authored gallop. FPS, geçen süreye bölünen gerçek gönderilmiş kare farkıdır. Ham dosya: .captures/sac1/sac1_native_checks_a.json.

| Pencere | Gerçek FPS | loop.frame | render.hair.upload | sim.hair.step | loop.viewport_render |
|---|---:|---:|---:|---:|---:|
| 1 | 0,2853 | 3381 ms | 2651 ms | 172 ms/çağrı | 92,8 ms |
| 2 | 0,3243 | 3003 ms | 2299 ms | 167 ms/çağrı | 87,8 ms |

Kapsam başına ortalama; her pencerede 6 kare ve 20 sim.hair.step çağrısı. Bu süre tek Verlet alt adımı değil: bir groom'un yüzey pozu, kılavuz aktarımı, şekillendirme ve varsa dinamik adımlar aynı kapsamda. İç içe kapsamlar toplanarak GPU süresi elde edilemez. Kılavuz kökü ölçümü tüm GPU çocuklarının okunması değildir.

## Kaynakta iki farklı saç yolu

* Renderer::uploadHairToGPU, Rendered dışındaki Vulkan viewport modlarında çocukları CPU'da üretip 8 float/vertex çizgi listesine yazıyordu. Her karede yeniden bind yüzü seçimi, üç yakın kılavuz hesabı, poz, çizgi üretimi ve GPU kopyası. RayFusion raster material da bu yolu kullanıyor.
* RT aynı fonksiyonun **ayrı** hairGpuAvailable/uploadHairGuidesGPU yolundan hair_expand ile B-spline/segment/AABB üretir. RT buffer'ı raster çizgi listesi değildir. Studio'nun raster ve RT arka uçlarının aynı Vulkan aygıtında olduğu varsayılamaz. Canlı render.hair.upload üst kapsamı alt süreleri ayırmadığından 2,3–2,65 saniyenin tümünü tek alt işleme yüklemiyoruz.
* Raster semantiği korunur: çocuk sayısı sıfır değilse çocuklar çizilir, kılavuz ayrıca çizilmez. 1M kısa / 111.872 uzun nominal tel için 975.000×3 + 109.440×15 çizgi segmenti; çıplak kök retlerinden **önce** 292.262.400 bayt/kare (278,72 MiB). Çocuk sayısı, kılavuz dinamiği, görünürlük ve LOD değiştirilmedi.

## Sınırlı kaynak düzeltmesi

HairRasterLines.h yalnız Renderer'dan girilen özel dosyadır. Bir büyük groom için bind yüzü, barycentrik koordinatlar, üç yakın kılavuz/ağırlık, ret ve RNG devam durumu saklanır. CDF, köşe sırası/bind konumu/uzunluk haritası, kd ağacı, seed ve boyutlar **tam** karşılaştırılır (adres veya kısmi hash yok). Yön/renk, pozlu konum/normal ve dinamik kılavuz her kare taze okunur. Eski üreticinin ortak generateSampled kısmı kullanılır. Bağımsız bloklar paralel yazılıp özgün sırada sıkıştırılır. Çıplak alanda ret yine sıfır çizgidir. Tutulacak groom kalmayınca sonraki yüklemede önbellek bırakılır. Üst sınır 1.048.576 kayıt; atın kısa groom'unda 975.000 × 44 B ≈40,9 MiB + doğrulama anahtarı. Groom başına 512 MiB üzeri spekülatif alan ayırmak yerine eski ekleyerek üretim kullanılır.

HairChildSurface.h: sadece poz/temas için kullanılan buildGuides=false, kullanılmayan CDF/önem listesini oluşturmaz. allFaces, boundFace, vertex-first skin, posed vertex/normal değişmedi. HairGuideDynamicsMath.h: komşu grafiği zaten sadece ilk kurulumda yapılır. Sıra bağımlı komşu itişleri **seri** kaldı. Uzunluk/kapsül kısıtları yalnız ayrı kılavuzlarda paralel; her kılavuzun temas sırası, sabit adımları ve son projeksiyonu korundu. Kuvvet callback'i paralel çalışmaz.

Sonraki derlemede render.hair.raster_lines (transfer dahil) ve render.hair.raster_transfer (yalnız backend çağrısı ve beklemesi) eski birleşik süreyi ayırır. Shader, Vulkan backend ve yaygın başlık değişmedi.

## Doğrulama ve açık kapı

* scripts/test/test_hair_raster_lines.cpp: 400×24 örnek/4 nokta. Birincil çıktı 458.496 float + bir ön koruma değeri. Soğuk, yeni poz/renk/yön, bind ayarı değişikliği, çıplak alan ve saklanan ret testleri: eski seri raster ile **bayt bayt aynı**. Pozda cache isabeti; CDF/harita/kd değişiminde yeni kayıt. Ayrı 400 kılavuz ×12 nokta, 2 kapsül, 16 sabit adım, gerçek komşu itişi: 1 ve 4 iş parçacığında konum VE önceki konumlar birebir. Bu test canlı oynatma ölçümü değildir. Günlük: .captures/sac1/perf/native_unit.log.
* Studio/Player Release /Zs: Renderer, HairSystem, HairSystem_Skinning ve BodyMane. Birinci bağımsız test /MD ve eldeki /MT matematik objelerinin uyuşmazlığı nedeniyle bağlanamadı; eşleşen /MT ile geçti. Kanıt: .captures/sac1/perf/{checks,checks_retry}.json; tam derleme/commit yok.
* Hareketli pozda tam raster çizgi akışı ve GPU kopyası **hâlâ var**. Tam yoğunlukta, aynı kamera/hareket ve iki süre penceresi ile 30 FPS, dinamikler, kök ve VRAM yeni ikilide tekrar ölçülmeli. Transfer baskın kalırsa raster **kendi aygıtında** kalıcı çocuk bind indisleri ve güncel kılavuz/skin pozlarıyla doğrudan vertex/compute çizmelidir; renk ve sıra dahil birebirlik testi gerekir. Simülasyon hâlâ baskınsa pozu, şekillendirmeyi ve sabit adım çözücüyü ayrı ölç; aynı skine kayıtlı groom'larda doğrulanmış aynı poz ve revizyonlar için vertex pozunu ortaklaştırmak adaydır. Kazancı ölçülmeden FPS geçişi ilan edilemez.

## B görünürlük ayrımı (eski 20:09, tanı; kabul değil)

- Tüm B groomları açık 0,30/0,32 FPS, aynı nominal tel sayısı. Kısa coat gizli, uzun 111.872 görünür: 0,731 FPS, loop.frame 1104 ms, upload 522 ms, sim.hair.step 179 ms/çağrı, viewport 42,5 ms. Yalnız kısa 1M görünür: 0,294 FPS, frame 3017 ms, upload 2531 ms, sim 161 ms/çağrı, viewport 80,3 ms. Kısa tüy raster yeniden üretimi baskın; uzun dinamiklerin etkinliği de hedefi kendi başına geçmiyor. Gizli groomun başka sim işleri varsa kapsamlar buna dahil olabilir. JSON sac1_native_checks_b04_gallop.json. Yeni kaynakta tel/LOD/görünürlük azaltılmadı; 30 FPS canlı yeni derleme kapısı.
