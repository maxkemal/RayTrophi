# HIZ-3/2,3,5 — Ortak deri pozu ve kalıcı raster bind paketi

**Kaynak + bağımsız üretim fonksiyonu testleri PASS; Studio canlı kabulü henüz yok.** 21:33 aynı tam kürkte eski canlı ölçüm: render.hair.raster_gpu_pack 76,99–79,08 ms/kare, raster_gpu_dispatch 14,48–16,57 ms/kare (staging/submit dahil), hair.surface.mesh_pose 11,77–11,84 ms. Bunlar yeni bağımsız testteki scope/fence ile doğrudan eş kapsam değildir. Canlı hedefi yeni derlemede doğrula.

## Kaynak ve geçerlilik

- `HairSurfaceFrame.h`: tek immutable posed mesh snapshot, bir mapli/bir maplenmemiş CPU görünümü; aynı deriye bağlı dört groom'a tekrar tam Vertex kopyası yok. CPU görünümü paylaşırken her groom kendi statik yüz/CDF/KD/slot ve kılavuz bağını korur. Bu iki görünümün P/N değerleri aynı SkinBase sonucudur. GPU, her ikisi için **tek mapli posed deri lane'ini** kullanıp map olmayanın length/dir/color kanalını shader'da maskeler.
- HIZ-3 için `Surface.rasterBindVersion/rasterMeshVersion`: monoton, process çapında kimlik. Kanonik hızlı yol yalnız **transient** mesh, anatomy skin adı ve gerçek **cinematic_anatomy_runtime / __anat_effort_** şekil rolü birlikte mevcutsa. Geometri generation, dizilerin adres/boyut stamp'i, bind matrisi, explicit edit veya yeni geometry değişince gerçek byte verisini kontrol eder. Geçerli değişiklik yoksa karenin yüksek hacimli bind snapshot'ı karşılaştırılmaz/yeniden yazılmaz. Generic/imported authoring'de güvenli exact in-place karşılaştırma sürer; yeni key yalnız değişimde oluşturulur.
- `HairSystem_Skinning.cpp` dirty temizlenmeden tek edit bildirimi. Mevcut `forgetFrame`, generate/rebind/delete/rename/markDirty yolları korunur; bind tabanında edit yokken, hareketli guide/shape pose her kare statik CDF/KD/indisi yeniden kurmaz. Kanonik runtime derisinin kimliği değişince yeniden bağlanır. Unflagged raw write garantisi verilmez; generic authoring exact karşılaştırır. Özellikle gelecekte fur-map brush yazan yollar mevcut edit/generation bildirimini kullanmalı.
- `HairChildSurface.h`: immutable shared VertexArray (mutasyonlu fixture/fallback owned/COW), CDF/KD resident static lane üretimi. RT'nin append biçimi, 120B HairExpandPush, descriptor ABI, ray segment ve AABB biçimi değişmedi.
- `HairRasterGpu.h`: CPU dynamic prefix (tek deri P/N/posed fur direction + güncel guide points, küçük guide/material metadata), static suffix için immutable block referansları. Eski tam 24MB serileştirme ve milyonlarca bindKey float/uint yapımı yok. Küçük `layoutKey` yalnız sürüm, boyut, seed, offset ve strand sayıları. Bir gerçek bind/layout değişiminde static yeniden upload; warm pozlarda sadece dynamic prefix ve küçük renk aktarımı.
- `hair_expand_shared.glsl` ortak tel/RNG/nearest3 çözümü korunup vertex/face lane accessor raster özel split layout'a uyarlandı. RT wrapper eski layout'u kullanır. `hair_raster_expand_body.glsl` yalnız raster split define'ı. `HairRasterGpuVulkan.h`: Claude'un GPU_ONLY input + host stage düzeltmesi korunur; sıcak pozda yalnız dynamic prefix kopyalanır, statik suffix ve GPU nearest3 cache aygıtta resident. Tek fence, cihaz geneline waitIdle yok. Tel sayısı/LOD düşürülmedi.
- `MeshShapes.cpp::ShapeBase`: sparse şekil delta biriktirme sırası seri aynen; bağımsız normal normalize OpenMP. Mevcut skinVertex loop zaten bağımsız OpenMP, korundu. P/N ve her vertex'in skin matris/normal işlemleri aynı sırada.

## CPU native, gerçek horse yüzeyi

`scripts/test/test_hiz3_pack.cpp`: K1A cinematic rest/roll gerçek **95.074 vertex /190.144 face**; aynı üretim `updateGroomFrame`, `Batch::append/finalize` çağrıları. Dört groom: 25.000×39 kısa ve 1.312+224+896×45 uzun, P=4/16. Kılavuzlar test yüzeyinde deterministik üretilir; gerçek RTP'deki özel taranmış guide noktalarının okuması değildir. Ölçümde posed deri sim geçmişinde hazır; render pack scope'daki aynı frame cache lookup, gerçek append, finalize dahil.

| Ölçüm | Son |
|---|---:|
| 16 warm frame pack median | **2,4853 ms** |
| 16 warm frame P95 (en büyük) | **2,9427 ms** |
| Full static + dynamic lane | 14.067.296 B |
| Warm frame dinamik lane | 7.335.088 B |
| GPU'da kalan static lane | 6.732.208 B |
| layoutKey | 59 uint64 |
| Posed deri lane | 1 |
| Nominal raster çocuk | 1.084.440 |
| Vertex | 9.133.200 |

Kanonik flag'lı üretim cache seam'inde 16 pose boyunca `groom_bind_validate` sayacı artmadı, 3 mapless görünüm aynı immutable vektör, static sürümler sabit, tek GPU posed blok ve dört hair-face bind bloğu. Same-frame explicit guide edit versiyonu değiştirir. Eski `test_hiz2_surface_frame` 4.096 çocuk/kök/packed lane byte parity, CDF/KD sabit, pose-only/mutasyon/epoch/harita/geometry replace testi PASS (generic exact güvenliği). Eski test invariantları korunur.

Ayrı `meshVertices(*geometry,...)` gerçek 95.074 vertex fixture, kontrollü iki sparse shape ve iki-bone ağırlık/4 palette ile gerçek üretim fonksiyonunu test eder. **1 thread 21,1375 ms →16 thread 5,9071 ms, P/N/rest/dir/color/len/flags birebir.** Gerçek canlı sahnenin kendi bone-weight/delta arşivinden bağımsızdır.

## RTX3060 native Vulkan

`test_hair_raster_gpu.cpp`, üretim SPV + production Batch/partition, iki gerçek fixture pose ×4.096 çocuk; tam yük testinde kısa ve birleşik uzun (aynı nominal sayı/P=4/16). Input VE output **VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT** allocation; host stage sadece copy. Aynı pose warm/cold 0 float farkı, bare/ret testi PASS. Eski-yeni RT segment record ve AABB 0 byte fark. Raster–RT kontrol noktası max ~0,000240 mm (layout accessor kaynaklı floating round-off; aynı tel, 0,3 mm kök kapısının çok altında). CPU–raster control point max ~0,001413 mm; root max ~0,000269 mm.
Tam yük: 1.084.440 raster çocuk, 9.133.200 vertex, iki chunk; full GPU input 16.451.160 B, warm input **7.334.936 B**; device buffers 378.117.720 B (292.262.400 B VBO +69.404.160 B bind +16.451.160 B input; staging/driver/engine VRAM hariç).

| Fence | Son |
|---|---:|
| Cold compute+copy | 37,5536 ms |
| Warm compute+copy 1 | 6,1874 ms |
| Warm compute+copy 2 | 6,1749 ms |
| Warm compute+copy 3 | 6,1752 ms |

Claude'un 7,4 ms GPU-local ölçümü korunup iyileşti. Native fence, viewport draw / full engine frame / actual live FPS değil. Aynı canlı testte hem pack ≤5ms hem full FPS, physics, root, VRAM, RT first render, kapanış ayrıca kontrol edilmeli.

## Derleme ve kanıt

Ham çıktılar `.captures/hiz3_pack/{test_hiz3_pack,test_hiz2_surface_frame,native_unit}.log`. Shader testlerinin kaynak ve Release kopyaları eş SHA256, Vulkan1.2 ve 1.3 spirv-val PASS:
- hair_expand: 1129D9E062169AA81C7FD9FD57F7A8495626816186120370E3401E82042953A8
- hair_raster_expand: FE046B50A0EA6387FEBC246F42E26D4F740A517A2438F7A89A368B7D9A77F333
- hair_raster_expand_cached: 9ABDD3815D55C0E6E157DA102ACB6B478F4A6C2710CE17425223E89B78F649E1

`check_file_growth.py` PASS. Studio/Player tam motor derlemesi/commit bu alt çalışma tarafından yapılmadı.

Son Studio/Player **12/12 Release /Zs PASS**: Renderer, HairSystem, HairSystem_Skinning, BodyMane, VulkanViewportBackend, MeshShapes. Mevcut /EHsc C4530 uyarıları dışında yeni hata yok; `.captures/hiz3_pack/checks.json`. Kaynak testi ve shader dağıtımıyla alt iş tamam; canlı paket kabulü root Studio derlemesinden sonra.

Ek P16 mapless native doğrulama (Studio build sürerken, zaman ölçüsü kabulde kullanılmaz): shared mapli skin payload maskelenerek 4.096 uzun çocuk × rest/roll; eski/yeni RT segment ve AABB 0 byte farkı, raster–RT CP 0 fark, raster/CPU kök max 0,000269 mm, warm/cold aynı pose byte eşit. `native_unit.log` artık bu ek doğrulamayı da içerir; yukarıdaki boş-GPU 6,17–6,19ms ölçüleri ilk bağımsız çalıştırmanın kaydıdır. Runtime ve SPV değişmedi.
