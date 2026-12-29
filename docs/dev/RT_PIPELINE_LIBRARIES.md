# C8 · RT hattı ve kabul ölçümü

> **Durum:** AKTİF — parçalı hat canlı (yalnız raygen 4,9 sn; soğuk 338 sn; RT +%12). Eski sürücü çökmesinin nedeni ertelenmiş son bağlamaydı, düzeltildi. C8-2 (arka planda tek parça) canlı kabul bekliyor

## Çalışma biçimi

Donanımsal RT ve `VK_KHR_pipeline_library` varsa kamera, miss, yüzey, hacim, saç ve yardımcı aşamalar ayrı derlenir. Üçgen ve küre aynı yüzey shader’ını paylaşır. Saçın any-hit aşaması yoksa o grup diğer prosedürel gruplarla derlenir. Foton ve bulut çağrısı yardımcı gruptadır. Any-hit, kullandığı hit grubunun içinde kalır.

Her kütüphane kendi yerel aşama indekslerini kullanır. Son bağlamadan alınan grup tanıtıcıları eski SBT kayıt sırasına geri eşlenir. Bütün parçalar aynı pipeline layout, iki seviyeli çağrı derinliği, 128 bayt payload bütçesi ve 16 bayt hit attribute bütçesi kullanır. Statik yığın boyutunu sürücü seçer. Payload veya hit attribute değişirse bu bütçeleri ve bağımsız testi birlikte gözden geçirin. [Vulkan bağlama kuralları](https://docs.vulkan.org/refpages/latest/refpages/source/VkRayTracingPipelineCreateInfoKHR.html) ve [arayüz boyutları](https://docs.vulkan.org/refpages/latest/refpages/source/VkRayTracingPipelineInterfaceCreateInfoKHR.html) esas alınır.

Aynı mantıksal cihazda shader özeti değişmeyen parçaların VkPipeline nesneleri yeniden kullanılır. Yeni süreçte her parça sürücünün önbelleğinden yararlanabilir. Diskteki kaydı kullanmak sürücünün tekrar derleme yapmayacağını garanti etmez. Dosya adları mevcut `cache_path` değerine eklenen `.raygen`, `.miss`, `.surface`, `.volume`, `.hair`, `.auxiliary` ve `.link` son eklerini taşır. `RT_VK_PIPELINE_CACHE=0` disk erişimini kapatır.

## C8-2 otomatik geçiş

Windows Studio açılışında `RT_VK_PIPELINE_LIBRARIES` tanımsızsa aynı shader özeti, GPU ve sürücüyle kaydedilmiş tek parça hat önceliklidir. İsabet yoksa Studio önce parçalı hattı gösterir. Kütüphane desteği yoksa veya bağlama başarısızsa tek parça oluşturur. Cihaz kaybında tekrar denemez. Son bağlama NVIDIA 621.24 üzerinde ertelenmiş çağrıyla hatalı sonuç verdiğinden eşzamanlı kalır.

- `0` Studio'yu tek parçaya zorlar. `1` Studio'da yalnız parçalı yolu kullanır, destek yoksa hata bildirir. Player her zaman tek parça kullanır. Donanımsal RT olmayan cihazlarda compute yolu değişmez.
- Windows Studio, shader dizilerini salt okunur paylaşımlı bellekle düşük öncelikli, penceresiz bir alt sürece aktarır. Alt süreç kendi Vulkan cihazında derler. Süreçler yalnız sürücü önbelleği paylaşır. Yeni shader isteği ve kapanış özel Windows Job nesnesini kapatarak alt süreci durdurur. İlk görüntüyü üreten normal derleme hâlâ cihazı kullanır ve kapanışta tamamlanması beklenir.
- Yeni önbelleği ana cihaza aktarırken `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` kullanılır. Vulkan 1.3 önbellek kontrolü yoksa veya sürücü yeni derleme isterse parçalı hat korunur. Geçerli önbellek bir sonraki açılışta denenir. SBT hazır olmadan eski hat bırakılmaz. Disk önbelleği kapalıysa, yardımcı süreç başlatılamazsa veya platform Windows dışında kalırsa arka plan geçişi yapılmaz.
- IPC ve Python `render.rt_pipeline_status` içinde seçimden önce `variant` boştur. İlk kurulumda `linked`, başarılı geçişten sonra `monolithic` olur. Arka planda çalışırken `optimizing=true`, `rt_pipeline_state=ready` kalır. Geçişin bitmesi için Rendered görünümünde kurulum yapılmalıdır.

Kabul için soğuk başlangıçta ilk görüntü ile son geçişi ayrı zamanlayın. Hedef örnek sayısı dolduktan sonra da geçişi doğrulayın. Aynı shader kümesiyle tekrar başlatıp doğrudan tek parça isabetini denetleyin. Arka planda derlenirken farklı shader isteyin, ardından ayrı denemede Studio'yu kapatın. Eski sonuç kurulmamalı, alt süreç açık kalmamalı ve kapanış derleme süresi kadar uzamamalı. İki zorlanmış kipi ve Player'ı da sınayın.

## Ölçüm

Önce aynı sahne ve kamera ile eski raygen'i iki kipte de çalıştırıp önbellekleri hazırlayın. Sonra yalnızca C1 raygen.spv değişikliğiyle iki kipi karşılaştırın. RT_VK_SPLIT_VOLUME kapalı olsun. Bu ayrı deney açılırsa raygen, iki hacim shader'ı ve volume_split_stage_set.txt birlikte üretilmelidir.

1. RoadValley'de aynı çözünürlük, sabit kare, aynı örnek sayısı ve aynı seed ile çalışın. İlk çalıştırmada `RT_VK_PIPELINE_LIBRARIES=0`, diğerinde `1` kullanın. Her değişken uygulama açılmadan önce ayarlanır.
2. Ayrı terminalden `scripts/test/rt_ipc.py` ile `render.rt_pipeline_status` okuyun. `rt_pipeline_state=ready` ve `awaiting_install=false` olana kadar geçen süreyi ve ilk görünen kareyi ayrıca kaydedin. `compile_seconds` kurulum süresini içermez.
3. `stage_seconds` içinde shader adları sürücü ölçümüdür. Sürücü bildirmezse değer null kalır. `module.*` yalnızca shader modülü oluşturma süresidir. `library.*` parça oluşturmayı, `.reused` sıfır maliyetli bellek isabetini, `link` son bağlamayı, `monolithic` tek parça oluşturmayı gösterir. Süreler iç içedir, toplanmaz. `cache_hit` son Vulkan oluşturma çağrısına aittir.
4. Kabul için yalnız raygen değişikliğinde ilk görüntüye kadar geçen süre referansın en çok dörtte biri olmalı. Aynı raygen ile ham çıktı birebir eşleşmeli ve aynı karede ışın/saniye kaybı %3'ü aşmamalı. Parçalı hatta 22,2 → 24,9 ms ölçüldüğünden C8-2 geçişinden sonraki süreyi tek parça referansıyla karşılaştırın.
5. Üçgen, küre, saç, hacim, gölge, foton ve bulut içeren durumları da sınayın. Vulkan doğrulama katmanında SBT, yaşam süresi ve arayüz hatası olmamalı.

## Bağımsız sürücü testi

`tests/rt_pipeline_libraries_test.cpp` ve `source/src/Backend/VulkanRTPipelineLibraries.cpp` C++20, Vulkan SDK, `source/include` ve vulkan-1 ile bağımsız test oluşturur. Uygulama açılmaz. Testi yalnız boş geçici dizinde çalıştırın. Test `smoke.bin.*` önbellekleri yazar.

Girdiler `a.rgen.spv`, `a.rmiss.spv`, `a.rchit.spv`, `a.rahit.spv`, `a.rint.spv`, `a.rcall.spv` ve `b.rgen.spv`. Her birini kendi aşama uzantılı GLSL kaynağından `glslc --target-env=vulkan1.2 --target-spv=spv1.4` ile optimizasyonsuz üretin. İlk altısı şu minimal kaynağı kullanır.

```glsl
#version 460
#extension GL_EXT_ray_tracing : require
void main() {}
```

İkinci raygen girişinde yalnızca fonksiyon gövdesini `{ uint x = gl_LaunchIDEXT.x; }` yapın. Test iki özetin farklı olduğunu denetler. Beklenen oluşturma sayıları sırasıyla 6, 0, 1 ve yeni sahipte 6'dır. Son koşuda disk verisinin okunması ve yedi grup tanıtıcısının alınması beklenir. Çıkış kodu 77 cihaz desteği bulunmadığını gösterir. Bu küçük test sahne kabul ölçümünü kapsamaz.
