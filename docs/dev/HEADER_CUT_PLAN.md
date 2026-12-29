# BD1 — Başlık değişikliklerinin derleme etkisi

29 Aralık 2026 · BD1-U uygulandı. Satırlar değişiklik öncesine aittir. Bulutlarda yalnız ilk aşama onaylandı.
`python scripts/header_cost.py --top 40` çalışma ağacında tırnaklı include zincirlerinden erişilen benzersiz .cpp dosyalarını sayar. Bu sayı süre veya gerçek proje derleme kaydı değildir.
Git tabanı b438a4ad. `git log --no-merges --no-renames --format=@%h --name-only HEAD -- RayTrophiStudio/source raytrac_sdl2/source` çıktısında aynı göreli yolu commit başına bir kez saydım.
Dizin taşıması sayılabilir, diğer ad değişiklikleri izlenmez. Puan = commit × bugünkü .cpp sayısı. Satırlar source/include köküne göredir.

| İlk 40 içinde puan sırası | Commit | .cpp | Puan |
|---|---:|---:|---:|
| Texture.h | 29 | 626 | 18154 |
| World.h | 24 | 683 | 16392 |
| PrincipledBSDF.h | 24 | 602 | 14448 |
| material_gpu.h | 21 | 626 | 13146 |
| Hittable.h | 15 | 711 | 10665 |
| Triangle.h | 18 | 589 | 10602 |
| Material.h | 16 | 608 | 9728 |
| Atmosphere/AtmosphereClouds.h | 13 | 691 | 8983 |
| Matrix4x4.h | 11 | 792 | 8712 |
| sbt_data.h | 14 | 590 | 8260 |
| SimulationCompute.h | 13 | 572 | 7436 |
| MaterialManager.h | 9 | 600 | 5400 |
| Transform.h | 8 | 615 | 4920 |
| AABB.h | 6 | 720 | 4320 |
| DNA/GeometryDetail.h | 7 | 616 | 4312 |
| Vec3.h | 4 | 1015 | 4060 |
| Vec3SIMD.h | 5 | 811 | 4055 |
| json.hpp | 3 | 1080 | 3240 |
| TriangleMesh.h | 5 | 606 | 3030 |
| Vec2.h | 4 | 745 | 2980 |
| Ray.h | 4 | 720 | 2880 |
| stb_image.h | 3 | 632 | 1896 |
| tinyexr.h | 3 | 627 | 1881 |
| MaterialProgram.h | 3 | 602 | 1806 |
| Backend/UpscaleTypes.h | 3 | 590 | 1770 |
| Backend/RealtimeDenoiserTypes.h | 3 | 590 | 1770 |
| GpuInteropTypes.h | 2 | 714 | 1428 |
| Atmosphere/AtmosphereClimate.h | 2 | 685 | 1370 |
| Backend/RenderCapabilities.h | 2 | 589 | 1178 |
| Fluid/MatterConstitutive.h | 2 | 560 | 1120 |
| Math/SimdIntrin.h | 1 | 812 | 812 |
| shaders/surface_coverage.h | 1 | 696 | 696 |
| VolumeAppearance.h | 1 | 691 | 691 |
| Atmosphere/NightSky.h | 1 | 685 | 685 |
| AssetContentId.h | 1 | 626 | 626 |
| DNA/MeshShapes.h | 1 | 617 | 617 |
| DNA/AlignedAllocator.h | 1 | 616 | 616 |
| MaterialProceduralMath.h | 1 | 602 | 602 |
| MaterialCoverage.h | 1 | 602 | 602 |
| Fluid/DemBondMechanics.h | 1 | 552 | 552 |

## Dört kesme ve tahmini etkileri

Tahminler için header_cost.scan() ters grafiğinde belirtilen bağlantıları çıkarıp gerekli doğrudan kullanımları ekledim. Ortak dosyalar nedeniyle kazanımlar toplanmaz.
İlk 40 dışındaki taşıyıcılar da sık değişiyor. scene_data.h 83×440=36520, VulkanBackend.h 79×263=20777, IBackend.h 36×537=19332.

### 1. Animation/RigView.h · 2×446=892 → 48 .cpp
RigView.h:12,14–36 JointGlobals ve ViewState tanımlarını bağımlılıklarıyla RigViewState.h içine al. RigView.h ve scene_data.h:22 bu dar başlığı içersin.
scene_data.h:127,516 değer üyeleri korunur. RigView.h:13,37 ve sonrası görünüm API’sinde kalır. Renderer.cpp:852,991,1140 için RigView.h ekle (47+1).
Bu kazanç BoneView ve işlev değişiklikleri içindir. ViewState alanları hâlâ scene_data.h üzerinden en az 440 dosyaya ulaşır.

### 2. Viewport/RasterStageTimings.h · 10×538=5380 → 264 .cpp
Backend/IBackend.h:29 yerine Backend içinde struct RasterStageTimings ileri bildirimi yeterli. 971–973 yalnız referans alıyor.
Backend/VulkanBackend.h:76 kalır. 4020–4022 sayaç ile sabit boyutlu diziye, 4043 RasterAppliedState tipine bağlı. 25 aşamalı düzeni değiştirme.

### 3. RayFusion/ScreenGi.h · 1×545=545 → 279 .cpp
IBackend.h:16 tek başına kaldırılırsa 545 kalır. RasterStageTimings.h:26,50 durum nesnesini değer olarak tutuyor. Önce 2. adımı uygula.
RayFusion içinde ScreenGiStatus ve ScreenGiSettings ileri bildir. IBackend.h:901 varsayılan dönüş gövdesini ortak yeni Backend/IBackendScreenGi.cpp içine taşı.
902 referansla kalır. VulkanBackend.h:3936 için ScreenGi.h doğrudan eklensin. Mevcut grafikte 278 + yeni .cpp için 1. Tüm hedeflerde varsayılan işlevi bağla.

### 4. Atmosphere/AtmosphereClouds.h · 13×691=8983 → 537 .cpp, ikinci aşamada 270
World.h:239 ileri bildirim, 361 yerinde opak depolama, 308 erişim World.cpp içinde. CloudState boyutu veya hizası değişirse World.cpp statik denetimini ve CloudStorage alanını birlikte incele.
World kopyalanıyorsa derin kopyayı koru. World.cpp, Renderer.cpp, PlayerAtmosphere.cpp ve WeatherSurfaceField.cpp doğrudan başlık alsın. Ham 535, bu kullanımlarla 537.
KeyframeSystem.h:22,878 değer üyesi ikinci yol. 270 için derin kopyalı opak değer sarmalayıcısı ve 1085–1089,2500–2514,3059,3102 erişimlerinin uyarlanması gerekir.
VulkanBackend.h:40,2800 tam tipi tutar. İkinci aşamayı ancak anahtar kare kopyası, ara değer ve JSON dönüşü doğrulanabiliyorsa kapsama al.

## Kabul
BD1-U ölçümü RigView 48, RasterStageTimings 264, ScreenGi 279, AtmosphereClouds 537. Studio ve Player /Zs 16/16 geçti. World 1488 B, CloudState 744 B, hizalar 8 B.
Android üretici çıktısı önceden farklıydı. Yalnız yeni kaynak kaydı ve sayaç uygulandı. Tek geniş x64 Release derlemesinde Studio ve Player bağlantısını kontrol et.
Rig seçimi ve poz kaydı, GI desteklemeyen arka uçta varsayılan dönüş, 25 aşama zamanlaması, bulut sıfırlama ve bağımsız kopya davranışını sına.
