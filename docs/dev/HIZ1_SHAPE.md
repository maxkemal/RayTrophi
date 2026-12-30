# HIZ-1/1 — GPU shape tabanı/delta önbelleği
Durum: kaynak ve mesh_shapes SPV hazır, Studio/Player /Zs PASS. Hedef
≥20 fps yalnız kullanıcı derlemesinden sonraki aynı sahne/capture ölçümünde
karar verilecek. SİN-1'e başlanmadı.

## Kök neden
Eski VulkanShapePass.cpp updateShapeBase her ağırlık değişiminde aktif
delta tail'i CPU'da yeniden kuruyordu: base P/N + corner range, shape
ağırlığı her delta satırında. Yeni SSBO/descriptor allocate, uploadBuffer
(senkron staging), ayrı shape compute submit/fence + hemen destroy/free.
Ardından mevcut raster async skinning veya RT skin/refit batch ayrıca
çalışıyordu. Bu üçlü tekrar HIZ-1 ölçümündeki yığınlarda görünüyordu.

## Yeni akış ve senkronizasyon
- VulkanShapePass.cpp + dar VulkanShapePass.h, private ShapeRecords.h:
  ShapeBinding başına kalıcı GPU static kayıt SSBO (binding 0) ve ayrı
  weight SSBO (binding 1). Mevcut 7-binding skinning pipeline layout ve
  8-byte push constants aynı; geniş VulkanBackend.h değişmedi.
  Static kayıt her vertex/corner için bind P/N + range; delta satırında
  ağırlık değil shape slotu ve aynı 6 float. Sıfır ağırlıklı şekil de
  static kayıtta yer alır, shader 0 iken atlar. Delta sıralaması,
  signed/negatif runtime ağırlıklar ve normal normalization eskiyle aynı.
- İlk bağlama veya gerçek static edit: bir kez static packed SSBO
  GPU_ONLY upload; allocation, map ve submit sonucunu denetle.
  Kararlı karede yeniden allocation, büyük upload, descriptor rewrite,
  ayrı command submit veya shape fence yok. Sadece değişen shape
  ağırlık vektörü chunk'lı vkCmdUpdateBuffer (<=65536 byte/chunk).
  Unchanged weight/generation/target olduğunda shape dispatch de yok.
- RasterSkinningBatch.h mevcut async komut; VulkanSkinningBatch.cpp
  mevcut RT skinning/BLAS komutu: prepare -> weight uploads ->
  transfer-to-compute -> shape dispatch -> compute-to-compute ->
  aynı komutta skinning. Başarılı submission sonrası weight durumu
  commit edilir. Eski per-mesh updateShapeBase çağrısı her iki backend'den
  kalktı. Raster ve RT skinning sonrası mevcut vertex/AS bariyerine
  compute shader read eklendi, GPU hair-root tüketicileri için P/N
  çıkışının adresi/ABI'si değişmedi.
- RT'nin zaten var olan trace drain, RT skin/refit batch'in mevcut
  fence beklemesi, TLAS akışı ve düşük güç aygıtlarının async fallback
  beklemesi korunuyor; kaldırılan **ek shape** submit/fence. Static
  değişiklik/teardown/recreation seyrek drain gerektirir.

## Cache doğruluğu ve yaşam döngüsü
- GeometryDetail/MeshShapes geniş başlıklarına alan eklenmedi.
  P_orig/N_orig ve raster corner index dizisi byte-exact karşılaştırılır
  (aynı pointer ve boyutta bind/LOD editini de yakalar). Shape
  name/kind/delta pointer/count/order kontrol edilir. Generic kurgu
  shape'lerde delta byte-exact snapshot: aynı sayılı in-place delta
  edit bile yeniden cache üretir. Cine/FleshSwing private immovable
  runtime kind+name için her kare milyonlarca delta taranmaz; dar
  DNA/ShapeStaticRevision.h explicit epoch (FleshSwing bind/remove
  ve RtApiMeshShapes.add). Cinematic runtime yeni GeometryDetail
  oluşturduğundan yeni binding; weight setter epoch arttırmaz.
  Scene geometry generation değiştiğinde base tekrar hesaplanır,
  static içerik aynıysa tekrar upload edilmez. Output P/N VkBuffer
  değişimi descriptor yeniden bağlama + eski async kullanıcıları drain.
- Static cache max portable 128 MiB SSBO; yanlış index/count,
  eksik pipeline/allocation, oversize için açık fallback. Geçerli
  CPU ShapeBase P/N yazımı ardından aynı skinning, bir mesh'in shape
  cache'inin başarısızlığı diğer geçerli GPU shape batch'ini zorla
  bozmaz. Aynı binding'in farklı output descriptor için alias olması
  gibi olağan dışı durumda batch temiz legacy fallback.
- ShapeGpuCache registry yalnız dar .cpp'de, device başına weak
  referanslar; raster mesh teardown'da output buffer'larından önce
  release, device shutdown/pipeline recreation'da bütün kayıtları
  retire edip owner=null; async command completion olmadan shape
  buffer/set free yok. Descriptor canlı sayaç artır/azalt mevcut pool
  kurallarıyla. Cihaz yok edildikten sonra bir snapshot/LOD grubu
  binding tutsa bile stale device pointer'a erişmez. Stable path'te
  sync/free yok. 
- Header maliyeti: ilk VulkanShapePass.h 4 TU, ek bağlantılardan
  sonra 7 TU; RasterSkinningBatch.h 1 TU. Yeni static revision header'ı
  yalnız shape/cache producer TUs'a bağlı. IBackend/GeometryDetail/
  VulkanBackend geniş başlıkları korunmuş.

## Gerçek asset boyutları (referans-size tahmini)
`python -B scripts/test/check_shape_cache_budget.py` PASS 4.15s:
80583629 B gerçek horse.rtanat, 55 joint, 5 part. C++ basis formülündeki
normal correction eşikleri float32 vektör hesabıyla (toplama sırası/
yuvarlama farkı nedeniyle sparse row sayısı yaklaşık); allocation veya
GPU transfer süresi değil.

| Part | Vertices | Corner count | Shape bases | Sparse delta ~ | Static raster MiB | Static RT MiB | New weight bytes/device |
|---|---:|---:|---:|---:|---:|---:|---:|
| skin | 95074 | 570432 | 21 | 863980 | 40.479 | 25.972 | 84 |
| fascia | 95074 | 570432 | 21 | 774457 | 38.088 | 23.582 | 84 |
| muscle | 8995 | 46338 | 21 | 81712 | 3.596 | 2.456 | 84 |
| total dynamic | | | 63 | | 82.163 | 52.010 | 252 |

Bone 399400 ve eye 444 static, shape buffer yok. Her mesh <128 MiB.
Üç dynamic parçanın yalnız effort0 aktif eski rest örneğinde bile
40.059 MiB raster / 9.906 MiB RT kayıtları her değişen kare yeniden
paketlenip yüklenecekti; diğer aktif şekiller daha büyütürdü. Yeni
yaklaşım 82.163/52.010 MiB kalıcı (iki ayrı cihaz varsa toplam yaklaşık
134.173 MiB) karşılığı her değişen kare 252 B/device; görünürlük,
aktif ağırlıklar ve gerçek allocator'a göre canlı kritik yol değişir.
Static cache'nin CPU orijinal P/N/corner snapshot maliyeti de var;
runtime delta listelerinin CPU'da ikinci tam kopyası yok.

## Denetim ve ölçüm
- `scripts/test/check_shape_records.cpp`: gerçek private pack helper;
  1000 kare indexed + 1000 kare corners, 10000 bit-eşit position/normal
  değeri eski aktif delta oracle'a karşı PASS 3.17s. Zero-to-active,
  signed weights, duplicate delta order, aynı boyutlu delta/base/index
  edit, static epoch ve invalid/oversize bounds PASS. Native standalone
  test, motor exe derlemesi değildir.
- mesh_shapes.comp yalnız bu shader ve existing compile plan
  Vulkan1.2 -O: glslc + spirv-val PASS 0.16s. İki klasör mesh_shapes.spv
  3604 B, SHA256
  4D6EF5BF9B6536026A8C3E6592BF514EBCB6BF12D1051EDDA5A0E8277BFCC7A5.
  Mevcut compile_shaders.ps1/.bat planında zaten var.
- Studio 8 TU /Zs PASS 65.13s; Player aynı 8 /Zs PASS 65.45s:
  VulkanShapePass, VulkanSkinningBatch, VulkanBackend,
  VulkanBackend_Raster, VulkanViewportBackend, VulkanDevicePipelines,
  RtApiMeshShapes, PhysicalAnimation. İlk Studio denetiminde aligned
  index allocator assignment tek hata; iterator assign ile düzeltildi.
  Git/Studio/Player full build yapılmadı.
- CPU profiller: accel.vulkan_shape.prepare, .static_upload, .record,
  .fallback. Isınmış testte static_upload/fallback sıfır çağrı; weight
  record süresi ve mevcut accel.vulkan_rt.update_geometry ile karşılaştır.
  İlk frame/mesh değiştirme/rig shape yeniden kurma static upload
  beklenir, bunu steady fps ölçümüne karıştırma.
- Canlı bekleyen: kullanıcı build, aynı boş sahne 24 fps timeline,
  Material ve viewport.capture açık; önceki 5.7 fps ile gerçek
  karşılaştırma; shape/skin P örnek/pause/save/open ve ağırlık sıfırdan
  aktif, view/LOD/shape recreate, gpu hair roots skin üzerinde. RT ve
  Material görsellerini kontrol et. Kayıt immutable GPU array testi
  GPU framebuffer veya async driver validation değildir; sürücü ve
  FPS kabulü henüz ölçülmedi.
