# Görünürlük tamponu: sahneyi bir kez çiz, pikseli bir kez gölgele

> **Durum:** AKTİF — 2026-12-25. V1 ve V2 yazıldı, ölçüldü, masaüstünde varsayılan; kalanlar aşağıda.

## Sonuç (25 Aralık, 1920×1080, RTX 3060, aynı süreçte geçiş)

| Sahne | Yol | GPU | Derinlik | Ana geçiş |
|---|---|---:|---:|---:|
| Vadi patikası, 35 M üçgen | ileri | 48,6 | 10,2 | 24,7 |
| | tek geçiş | **33,2** | 11,5 | **7,7** |
| RoadValley başlangıcı, 5,8 M | ileri | 11,4 (82 FPS) | 2,9 | 6,9 |
| | tek geçiş | **9,2 (100 FPS)** | 2,8 | 4,8 |

Görüntü: Vadi'de bütün bölgelerin parlaklığı eşit, 16/255'i aşan fark piksellerin %0,2'si. RoadValley'de fark yalnız rüzgârda oynayan dallarda.
BAKILMADI: hareketli kamerada TAA izi (kullanıcı deneyecek), Studio'da boyama ve sculpt (taşıma, renk, silme geçti), malzeme grafiği olan sahne, AMD/Intel kart.

## Görünmeyen örneği eleme (25 Aralık öğleden sonra, CANLI, varsayılan açık)

Kimlik tamponu hangi scatter örneğinin gerçekten piksel ürettiğini bilir. `visibility_fetch.glsl` örneğe "görüldü" karesini, `raster_cull.comp` "çizildi" karesini yazar (`Seen[]`, binding 15, örnek başına 8 bayt). 48 kare piksel üretmeyen örnek yalnız 4 (kamera hareketli) ya da 8 karede bir çizilir (`hiddenLastDraws`). Her zaman çizilenler: ekran kenarına taşan, göze yakın (3 yarıçap içinde), herhangi bir LOD düzeyi ileri yolda kalan. Kamera bir karede 1 m'den fazla atlarsa o kare hepsi çizilir. Kaynak kimliği sıkıştırılmış önceki matrisin `col0.w` alanında; tüketiciler o alanı sıfırlar.

| 1080p, kapalı → açık | GPU ms | derinlik geçişi | üçgen M |
|---|---|---|---|
| Vadi patikası, sabit | 33,7 → 30,6 | 12,2 → 9,5 | 38,2 → 29,4 |
| Vadi patikası, dönerken | 35,9 → 32,9 | 12,8 → 10,4 | 39,9 → 34,3 |
| RoadValley | 10,1 → 10,0 | 2,9 → 2,7 | 5,6 → 5,0 |

Görüntü farkı aynı ayarda çekilen iki karenin farkı kadar. Anahtar: `viewport.set_raster_path mode=visibility skip_hidden=false`. **GÖRÜLDÜ (kullanıcı, Player):** yana hızlı yürüyüş ve çok hızlı dönüşte ağaç sıçraması yok.

Denenip bırakılan: köşe sırasını önbelleğe göre dizme (ağaçlarda köşe işi yalnız %3–4 azalıyor).

## Kod haritası

- `src/Viewport/VisibilityRaster.cpp`: kimlik geçişi, çizim tablosu, gölgeleme boru hattı. Hangi mesh'in girdiğine `prepareVisibilityRaster` karar verir; ileri döngü tam o mesh'leri atlar.
- `shaders/visibility_fetch.glsl`: üç köşeyi okuyup yüzeyi yeniden kurar. **`material_preview.vert` ile birlikte değişmeli.** `VisDraw` düzeni C++'taki `DrawGPU` ile aynı kalmalı.
- `material_preview_frag.frag` `RT_VISIBILITY_RESOLVE` türevi; yerleşik değişkenler `MP_*` adlarıyla geçer. Yeni kodda `dFdx(vWorldPos)` yerine `MP_WORLD_DX` kullan.
- `material_preview_shadow.vert/_frag` `RT_VISIBILITY_ID` türevi: kimlik geçişi derinlikle aynı ifadeyi kullanır.
- IPC: `viewport.set_raster_path mode=forward|visibility`, `viewport.raster_path` (gerçekte ne çizildi, neden).
- İleri yolda kalanlar: cam, saydam, malzeme grafiği, kar yaması, küre, su, mega tampon, sayfalı scatter, döşemeli (mobil) GPU.
- ★ Sinsi: bir malzemeye grafik ya da `tile_break` eklenirse mesh sessizce ileri yola düşer; yalnız `forward_meshes` sayısı artar.

## Sırada

1. Derinlik geçişi artık en büyük kalem (11,5 ms): Vadi'de 302 mesh'in 191'i delik testi istiyor. Uzak LOD'da delik testini atmak ve üçgen sayısını indirmek ölçülecek.
2. `MeshletVisibilityBuffer` denemesini sök (`viewport.set_vis_buffer`).
3. İlk açılışta gölgeleme boru hattı 1,4–1,8 s ek derleme ister; ileri yolun kaplı boru hattı artık çoğu sahnede kullanılmıyor, ertelenebilir.

## Neden

RayFusion raster yolu her üçgeni iki kez çiziyor: önce derinlik, sonra tam malzeme. Ölçüm (Vadi, patika kamerası, 1920×1080, 64 M üçgen, RTX 3060):

| Kalem | ms |
|---|---:|
| Derinlik geçişi | 17–18 |
| Ana geçiş, bugünkü shader'larla | 40,9 |
| Ana geçiş, bütün gölgeleme blokları kapalı | 34,6 |
| Ana geçiş, bitkisiz aynı bakış | 9,0 |

Ana geçişin büyük bölümü ışık ya da doku değil, küçük üçgenlerin ikinci kez köşe hesabı ve yarım dolu 2×2 piksel blokları. `viewport.set_vis_buffer` bu işi yapmıyor: yalnız mega tampondaki sabit opak nesneleri, malzemesiz basit bir renkle çiziyor.

## Hedef düzen

1. **Derinlik geçişi kimlik de yazar.** `R32G32_UINT`: çizim no + geçiş içi örnek no, üçgen no. Çizim numarası push constant'ın derinlik geçişinde kullanılmayan alanından gelir.
2. **Çizim tablosu (SSBO).** Çizim başına konum, normal, UV, malzeme, indeks adresi (BDA) ve sıkıştırılmış örnek tabanı.
3. **Tek tam ekran gölgeleme.** `material_preview_frag.frag` yeni bir türevle derlenir. `RT_SPHERE_IMPOSTOR` türevi kalıbı zaten kanıtlıyor: varying'ler shader içinde kuruluyor. Üç köşe okunur, rüzgâr üç köşede hesaplanır, önceki kare konumu da burada çıkar; TAA'nın köşe bedeli tümüyle kalkar.
4. Kesin kapalı olmayanlar (kesme maskeli kart, cam, su, kar) ileri yolda kalır. Android ileri yolda kalır.

## Dikkat edilecekler

- `dFdx/dFdy` üçgen sınırında bozulur. UV, dünya konumu ve normal için türevler analitik hesaplanmalı (12 kullanım yeri).
- `gl_FragCoord.w`, `gl_FrontFacing` ve GTAO derinlik eşitliği (2e-7) yeniden kurulmalı.
- Köşe hesabı derinlik geçişiyle aynı ifadeyi kullanmalı; ayrı yazılırsa hareket ve gölge kayar.
- Üçgen no birleşik dolaylı çizimlerde komut başına sıfırlanır; bantlı ve sayfalı scatter çizimlerinde ilk indeks de tabloya girmeli.

## Sıra ve kabul

1. **V1** rüzgârsız scatter + arazi; aynı karede ileri yolla görüntü farkı. Kabul: ana geçiş ≤ 15 ms (beklenti 9–13, ölçülmedi), derinlik geçişi en çok +3 ms.
2. **V2** rüzgâr, hareket vektörü, TAA. Kabul: TAA'nın ana geçişe bedeli ≤ 1 ms.
3. **V3** iskeletli ve mega tampon nesneleri; sonra `MeshletVisibilityBuffer` denemesi sökülür.

