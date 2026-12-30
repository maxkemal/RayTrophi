# K-1A / 5 — Yoğunluk, bellek ve 4 nokta B-spline ölçümü (2026-12-30)

**Offline ölçüm tamam, GPU canlı kabul KISMİ/bekliyor.** Studio açılmadı, Windows proje build yapılmadı. K-1A-6 kök bağlama geometri değişiklikleri veya SİN-1 doku/kürk verisi bu test tarafından değiştirilmedi.

## Gerçek kaynak ve yöntem

- Tek betik: scripts/test/rt_hair_density_ipc.py. Offline gerçek ONB1B 95.074 köşe / 190.144 üçgen dense horse rest ve gallop base ağını kullanır; topoloji bit-eşit. Alan 5,31257 m². Yüzeyden alana göre seçilen gerçek üçgen/barycentric kökler, mevcut body_cage.fur yön alanı ve normaller; poz değişiminde aynı barycentric üçgen kökü ve onun surface frame'i taşınır. Yeni nearest-3 root solver'ın kabulü ayrı K-1A-6'dadır.
- Şu anki horse coat map gerçek vertex boyu 1,36 mm min / 7,76 mm median / 37,81 mm P95 / 37,95 mm max. Bu yüzden 2–8 mm kısa tüyü açıkça **benchmark fixture** olarak seçtik; mevcut at verisinin tümünü 2–8 mm diye göstermedik. 45 µm kök / 18 µm uç yarıçapları varsayılan test değerleri, biyolojik ölçüm iddiası değil.
- 4 kontrol noktası = B-spline end-clamp sonrası P+4=8 CP, 5 span; subdivisions=0 → Kmax=1, 5 gerçek rounded-cone segment. Kaynak: Renderer.cpp uploadHairToGPU, VulkanBackend.cpp prepareHairExpandBuffers/uploadHairStrands, hair_expand.comp, hair_intersection.rint. Komut:

      python -B scripts/test/rt_hair_density_ipc.py --offline --report docs/dev/.captures/k1a_density/offline.json

## Dört nokta + bölmesiz yeter mi? Gerçek eğri örneklemesi

Her boy/stil 1.024 tel, gerçek horse root/direction. Source-like statik gravity/roughness/length constraint; stress wave/frizz ayrı sentetik duyarlılık fixtures. Her spline span, 65 nokta/subsegment örnek; centerline→LSS eksen mesafesi + gerçek spline yarıçapı ile doğrusal chord radius farkının toplamı (koruyucu siluet proxy), yerel yarıçapa oran. Bu ölçüm render piksel karşılaştırması değildir. 4 CP ve 16 CP gerçek spline eğrileri ayrıca eşit normalize arc-length boyunca karşılaştırıldı; bu ikinci ölçü CP çözünürlüğü, tessellation farklı bir ölçü.

| Stil, boy | K=1 P95 sapma µm | K=1 max µm | K=1 P95/r | K=1 >1r tel % | Adaptive Kmax=2 >1r % | K=2 gerçek segment/tel |
|---|---:|---:|---:|---:|---:|---:|
| straight, 2 mm | 0.009 | 0.011 | 0.000 | 0.000 | 0.000 | 5.000 |
| straight, 4 mm | 0.009 | 0.011 | 0.000 | 0.000 | 0.000 | 5.000 |
| straight, 6 mm | 0.008 | 0.011 | 0.000 | 0.000 | 0.000 | 5.000 |
| straight, 8 mm | 0.008 | 0.011 | 0.000 | 0.000 | 0.000 | 5.000 |
| short_moderate, 2 mm | 8.595 | 9.885 | 0.274 | 0.000 | 0.000 | 5.000 |
| short_moderate, 4 mm | 17.182 | 19.785 | 0.548 | 0.000 | 0.000 | 5.000 |
| short_moderate, 6 mm | 25.765 | 29.663 | 0.823 | 0.000 | 0.000 | 5.000 |
| short_moderate, 8 mm | 34.374 | 39.541 | 1.097 | 11.426 | 0.684 | 5.107 |
| short_stress_wave, 2 mm | 19.721 | 43.140 | 0.633 | 0.781 | 0.098 | 5.012 |
| short_stress_wave, 4 mm | 37.345 | 75.935 | 1.197 | 9.668 | 0.684 | 5.110 |
| short_stress_wave, 6 mm | 55.698 | 108.474 | 1.786 | 33.691 | 1.270 | 5.391 |
| short_stress_wave, 8 mm | 73.993 | 140.832 | 2.368 | 53.809 | 2.832 | 5.660 |

**Karar:** düz kısa tüyde 4 CP + bölmesiz tüm 2–8 mm örneklerinde çok iyi (max 0,011 µm). Orta hafif bükülmede 2–6 mm bütün tel örnekleri radius içinde; 8 mm'de K=1 %11,426 radius üstünde, Kmax=2 bunu %0,684'e indiriyor (tam sıfır değil; max 1,006r). Stress dalga 8 mm: K=1 %53,809, Kmax=2 %2,832, Kmax=4 %2,734; bu durumda 4 nokta/bölmesiz koşulsuz kabul edilemez. Ayrıca 4 vs 16 CP arc-registered orta-8mm P95 52,249 µm, max 1.066,251 µm; stress-8mm P95 111,556 µm, max 2.128,992 µm. Bu büyük uç örnekleri source-like uzunluk kısıtının bükülmüş kontrol poligonunda farklı örnekleme tepkisi; radius/curve karşılaştırmasının ayrı sınırı, yok sayılmadı. Kısa sakin gövdede P=4 K0 tercih, 8 mm veya kıvrık groom için ayrı Kmax ve/veya P tuning, yele/kuyruk aynı kısa-kürk profiline sıkıştırılmasın. Son görsel karar gerçek Vulkan RT görüntüsüyle.

## Bellek: exact logical kapasite + ölçülmüş CPU host fill

Bir segment 80 B (4xvec4 + 4xuint32), AABB 24 B (6xf32). N strand × 5 span × Kmax. GPU worst-case slots ayrılır; adaptif K<Kmax kullanılmayan slotlar da VRAM'de ayrılmıştır. Guide ve child sayısı: G=10.000; çocuk/tel 50/100/200/400. GPU path children>0 ise N=G×children, guide çizimi ekstra N değildir (human-facing point_count ayrı). Final K-1A-6 root ABI gerçek HairChildSurface.append: 2 vec4 header (32), 1 vec4/face (16), 5 vec4/vertex (80), KD 2 vec4/guide (32) + length/clump vec4/guide (16). Mevcut control points 16×P×G, coat 4×G. Tüm 190.144 dense triangle area>1e-14; valid roots, tüm 10k dört-CP guides koşuluyla tek guide region 11.768.256 B, coat 40.000 B. Device iki region=23.616.512 B, host staging tek region=11.808.256 B. Root table per-child değil. BLAS gerçek sürücü allocation ve kalıcı scratch vb buna eklenir; vkGetAccelerationStructureBuildSizesKHR'dan gelen gerçek değer olmadan uydurulmadı.

| Tel | Tel/cm² | Segment | Segment + AABB gerçek host array MB | GPU bilinen alt sınır MB (K=1) | Kmax=4 rezerv alt sınır MB | CPU setup fill s | CPU in-place refill s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500,000 | 9.41 | 2,500,000 | 260.00 | 283.62 | 1063.62 | 0.882 | 0.991 |
| 1,000,000 | 18.82 | 5,000,000 | 520.00 | 543.62 | 2103.62 | 1.935 | 2.355 |
| 2,000,000 | 37.65 | 10,000,000 | 1040.00 | 1063.62 | 4183.62 | 4.785 | 4.641 |
| 4,000,000 | 75.29 | 20,000,000 | 2080.00 | 2103.62 | 8343.62 | 7.206 | 7.570 |

CPU fill ölçümü gerçek 80B segment ve 24B AABB record arrays (numpy, 32.768 tel block); gerçek bileşenleri yazar ve OS fiziksel Working Set artışı gözlenir. Setup allocation+full fill; in-place refill mevcut arrays tam aynı count gerçek gallop posed triangle root/axes ile; GPU expansion/BLAS yok. Her case tek seferde, max RAM guard, largest 2,08 GB output, Working Set peak case 2,177 GB, free RAM ~33,4 GB. 257 deterministic gerçek record sample'ında AABB formülü farkı 0 m, pose değişimi max 0,50–0,52 m. Çıkış 0, toplam 34,28 s. Bu süreler CPU proxy, **GPU refit/kurulum süresi değildir**. Yeni nearest-3 KD kök aramasını ve gerçek Vulkan komutlarını burada çalıştırmadık.

8 mm moderate adaptive Kmax=2 gerçek ortalama 5,107 segment/tel ama 10 slot/tel reserve; Kmax=4 aynı gerçek 5,107, 20 reserve. Bu yüzden düz gövdeyi global K4'e geçirmek 4x segment/AABB alanı, faydasız slot artışı. 4M K1 bile salt bu alanlar ≈2,10 GB, Vulkan BLAS ve scratch daha eklenir; 4M seçiminden önce gerçek VRAM ve görünüş ölçülmeli.

## Build sonrası aynı betiğin gerçek motor ölçümü

Yalnızca kullanıcı Release build'inden sonra, disposable boş Studio ve Vulkan RT:

    python -B scripts/test/rt_hair_density_ipc.py --live --confirm-empty-scene --report docs/dev/.captures/k1a_density/live.json

Oturumu başlatmaz, boş olmayan sahne reddedilir. Kamera/kalite sabit, gerçek cinematic horse, tek kısa fixture groom (5mm +/-60%, P4, subdivisions0, physics off), 10k guides, N=0,5/1/2/4M. Her case öncesi gerçek perf.get_gpu_memory budget/usage sorgusu; muhafazakâr admission 3×logical +768MiB headroom, yetersizse SKIP, zorlayıp GPU reset yok. Gerçek create setup API wall, same-topology restyle host wall, viewport render frames, native selected 12-stride animation frame ilerlemesi ve host telemetry, driver VRAM ve tracked allocation farkı kayıt. Çocuk sayısı API'den ölçülür; gerçek procedural GPU path yalnız count'tan kanıtlanmaz (log [Hair GPU/compute] worst-case segment doğrula).

**GPU prepass/refit timestamp ve BLAS/scratch private size ayrımı için mevcut IPC alanı yok.** Camera GPU dispatch zamanını refit diye etiketlemiyoruz. GPU zaman alanları null, live sınır KISMİ; ayrı dar cihaz timestamp/counter eklendiğinde gerçek refit GPU ms okunmalıdır. Şu an canlı GPU memory/build/refit **NOT_RUN**.

Çıktı docs/dev/.captures/k1a_density/offline.json (tüm 12 fidelity fixture × dört Kmax + 4 density case). Kaynaklar ve K-1A-6 arşivi değişmedi.

K-1A-6 ayrı gerçek shader fixture notu (aynı paket, wolf ajanı): RTX 3060 rest/roll 4.096 child, P4/K1, 512 guides ve use_mesh_map bare-face filtreli yaklaşık 169k faces için gerçek root buffer 10.261.312 B, standalone compute 3,42 ms rest / 2,0 ms roll. Bu ayrı shader/geometry doğrulaması (scripts/test/test_hair_child_surface.cpp ve make_hair_child_fixture.py), 0,5–4M yoğunlukta BLAS kurulum/refit veya Studio performansı değildir; extrapolasyon yapılmadı. Bizim full-surface density fixture use_mesh_map=false ve 10k guides, tüm 190.144 faces, bu nedenle logical root buffer büyük. Üretim VulkanBackend.cpp guide cihaz buffer 2 region, staging 1 region (fixture harness ayrı olabilir).
