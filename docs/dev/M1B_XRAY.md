# M-1B / madde 2 — Saydam sinematik anatomi

**Kaynak, C++ sözdizimi ve shader doğrulaması tamam; canlı görsel kabul kullanıcı derlemesi sonrası.** RT hedefi doğru malzeme kanalı, Material/RayFusion için mevcut raster algoritmasının çok katmanlı sınırına özel teşhis görünümü.

## Kök neden

CinematicAnatomyRuntime::view eski opacityAlpha alanını yazıyordu; PBRMaterialSnapshot ve CPU malzeme opacityProperty.alpha'yı okuyor. Ayrıca önceki view() alfanın tamamlayıcısını optical transmission'a çeviriyor, her görünümden çıkışta opacity/transmission'u 1/0'a sıfırlıyordu. Bu önceki kullanıcı malzeme değerlerini de kaybedebiliyordu.

Raster yolu material_preview_frag içindeki legacy fractional opacity -> transmission dönüşümünü ve MaterialPreviewTransmission tek opak renk/derinlik snapshot'ıyla replay'i kullanıyor. Bu tek snapshot, iç içe iki geçirgen katmanı arka arkaya birleştirmiyor; yalnız dışarı çıkan kas parçaları farklı görünüyordu. Bu paket genel optik cam/transmission yolunu veya RT shader davranışını değiştirmedi.

## Ayrı görünüm malzemesi ve SoA

CinematicAnatomyRuntime.h:
- Normal skin/muscle malzemelerini hiç değiştirme. Yalnız bu iki part için deterministik isimli, ayrı ID'li clone (<character>__Anatomy_skin_material__Xray, <character>__Anatomy_muscle_material__Xray). Normal, fascia, eye ve bone malzemeleri kendi ID'lerinde.
- Clone girişte gerçek önceki material slot'tan kopyalanır; kendi GPU materyal nesnesini kullanır, orijinalle alias etmez. Yalnız teşhis clone'unda gerçek opacityProperty.alpha skin .12, muscle .40, transmission 0; opacity/transmission texture ve graph override kapalı, alpha cutout false. IOR'u gereksiz değiştirme.
- View toggle sırasında mevcut bütün flat vertex materialID satırlarını sakla; yalnız clone ID'yi bağla. Çıkışta satırların tamamını aynen geri kopyala; mesh/indices/skin weight topolojisine dokunma. Materyal API object_name ile aktif SoA ID'yi çözüyor, aynı nesne adı değişmez. CPU skin ve shape yolunun P/N yazımı materialID'yi değiştirmiyor.
- View xray görünür seti aynen skin,muscle,bone,eye, fascia gizli. Diğer view'ların görünür seti değişmedi. Game'e dönüş/detach clone ID'lerini geri verir. Save/reopen: orijinal bağlı malzemeler değişmeden kalır; ayrı clone isimleri deterministik, sonraki yüklemede yeniden kullanılır. Aktif runtime flat mesh zaten transient olarak serializer dışı. Eski paket öncesi yanlış kaydedilmiş kullanıcı materyalinin geçmiş değerini tahmin etmez.

## Material/RayFusion raster teşhis kapsamı

Yeni dar özel src/Animation/AnatomyXrayRaster.h: mevcut material flags word bit27, yalnız tam rezerve edilmiş clone ad sonları için. Renderer.cpp full/single material packing iki küçük hook bu işareti koyar. Vulkan preview bazı kiplerde RT'nin material buffer'ını ödünç aldığından word aynı kalır; flag yalnız raster fragment'lerde yorumlanır. RT / OptiX / CPU opacity ve optical lobe semantiği değişmez; yeni SSBO/struct/descriptor veya geniş header yok. Diğer material flags ve RT/shader kullanımlarında bit27 çakışması bulunmadı.

- material_preview_opacity.glsl: özel clone için deterministik tam sayı piksel hash, alpha .12/.40'a göre 0/1 coverage; iki katman farklı sabit salt, aynı piksel aynı kare/aynı pass sonucu. Böylece ön tarafın yalnız bir kısmı depth'ye yazılır, kas ve kemik normal derinlikle arkadan görülebilir. Cam/refraction değil.
- material_preview_frag.frag: clone transmission replay'de reddedilir; normal coverage yolu kalan pikselleri opak çizer, arkada bone/muscle görünür. Tam opak olmayan materyal zaten covered early-test optimizasyonuna uygun sayılmıyor. Diğer materyallerin glass ve alpha-cutout davranışı aynı.
- material_preview_shadow_frag.frag: kamera depth prepass/visibility ID varsa aynı coverage; eski scalar alpha erken reddetme yalnız bu clone için bypass. Raster gölge atlasında da aynı kapsam fonksiyonu; RT gölge shader'ı değişmedi.
- Bu uzamsal screen-door teşhis yaklaşımı, matematiksel order-independent alpha blending/refractive compositing değil. TAA/çözünürlük ve hareketle tane algılanabilir. Düşük alfa dolayısıyla deriyi bütünüyle silmez; bağımsız kas katmanı bone görünürlüğünü açık bırakır. Gerçek görüntüde kas lekesi / tane / temporal görünüm canlı kullanıcı kontrolü gerekir. Derinin kasla gerçek geometrik kesişimini bu pakette yeniden çözmedik; bilinen KAS-2 kusuru ayrı.

## Ölçü ve testler

1024×1024 uint32 shader hash'inin aynı matematikle doğrudan ölçümü:
- Skin hedef %12: %12.01725
- Muscle hedef %40: %40.04879
- Bağımsız maske overlap %4.81024 (teori %4.8)
- Her iki katmanda açık (bone görünür) %52.74420 (teori .88*.60 = %52.8)
- Tekrar aynı maskeler bit eşit; materyal adı/flag çakışma kontrolü ve SoA eski ID geri dönüş kaynağı PASS. Bunlar gerçek GPU görüntüsü veya canlı poz ölçümü değil.

C++ Studio Release ve Player RT_PLAYER/RT_NO_CUDA: son ortak PhysicalAnimation.cpp, RigPoseAuthoring.cpp, Renderer.cpp cl /Zs /std:c++20 PASS (Studio 41.43s, Player 40.37s; M-1B saat agentı son kaynakları beraber doğruladı, docs/dev/M1B_CLOCK.md). Full Windows build/link/Studio launch yok.

Shader compile: mevcut compile_shaders.bat -> compile_shaders.ps1 zaten aşağıdaki variant'ları kapsar; yeni module/entry gerekmiyor. Yalnız bu 12 SPV, mevcut planın vulkan1.2 -O ve aynı makrolarıyla, 22.75 saniye; hepsi spirv-val --target-env vulkan1.2 PASS. Her biri source/shaders ve x64/Release/shaders kopyalarının SHA256 eşitliği kontrol edildi:

| Fragment | Variant |
|---|---|
| material_preview_frag.frag | material_preview_frag, material_preview_covered (PREVIEW_COVERED_SHADING), material_preview_sphere_frag (RT_SPHERE_IMPOSTOR), visibility_resolve_frag (RT_VISIBILITY_RESOLVE) |
| material_preview_shadow_frag.frag | material_preview_shadow_frag, visibility_id_cutout_frag (RT_VISIBILITY_ID) |

Her isim ayrıca mevcut RT_MATERIAL_PAGES_64=1 ile _pages64 variant'ı. Diğer shader'lar derlenmedi. Geçici derleme dosyaları silindi.

Live kabul (ortak rt_cinematic_character_ipc.py): RT xray material.get(object_name) opacity .12/.40 tx0, normal view'a dönüş eski değerler; bütün dört görünüm backend/scene görünürlük listesi; Material/RayFusion bone ve translucent deri/kas örnek görüntüsü; xray kaydet-aç ve game dönüşü. Kaynak doğrulaması bunların gerçek çıktısı yerine yazılmadı.
