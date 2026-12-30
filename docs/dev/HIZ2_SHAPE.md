# HIZ-2/6 · Kayıttan açılan atın RT şekil yedeği

> **Durum:** AKTİF — 20:58 motorunda neden canlı doğrulandı; kaynak ve dört sözdizimi denetimi hazır. Yeni motorun soğuk açılış kabulü bekler.

**Tanı.** Bağ kaybolmuyor. At ilk kez Material görünümünde açılırsa raster aygıtının hesap hattı hazır, ayrı RT aygıtınınki değil. RT tarafı en son paleti yeniden uygularken bütün iskelet grubunu düşürüyor; her canlı şekil için CPU tabanını yeniden hesaplayıp iki kez GPU'ya yüklüyor. Eski kod RT skinning hattını ancak ilk RT görüntüsünü başlatırken kuruyordu. Sayacı erkene/geçe taşımadık.

**Tek değişkenli kontrol, aynı süreç ve sahne.** 20:58 Studio SHA-256 `ca6170ddbe13618e2afc8dee4b6d70f62ef1bf147cf6b71919b4e10f86d43d69`; SAÇ-1 C dörtnal dosyası `dc2fb8605d72be0b31e4915ba2b900b7eb50705fc4d50fc4e2b0717c68baecdc`, ayrı kopya, 1M kısa + 111.872 uzun tel. Aynı dörtnal, Material + fast_raster. Profil, hata ayıklayıcı bağlanmadan alındı.

| 20:58 motoru, aynı proje açılışı | Profil kareleri | Şekil prepare / record | Gerçek CPU fallback |
|---|---:|---:|---:|
| RT render yapılmadan | 5 | 15 / 5 | **10**, 84,63 ms toplam |
| Bir gerçek 1-spp RT render sonrası tekrar Material | 9 | 45 / 27 | **0** |

Özel Studio üzerinde yerel PDB ile ilk gerçek çağrı: `updateGeometry → restoreCurrentSkinning → updateSceneGeometry → updateShapeBaseFallback`; RT (corners=false), bağlı derinin tepe sayısı **116.529**. Aynı çağrıda incelenen RT aygıtında `m_skinningPipeline == VK_NULL_HANDLE`, gerçek skin ve göz BLAS'ları var. Dolayısıyla eksik olan RTP alanı değil aygıta ait compute hattı; şekil bağını veya şekil ağırlıklarını yeniden yazmak gereksiz. İlk RT render saç yolu gibi başka kaynakları da hazırladığı için kontrolün FPS farkı bu düzeltmeye MAL EDİLEMEZ. Profil/stack: `docs/dev/.captures/hiz2_shape/{baseline,control}.json`, `baseline_debug.log`, `blas_table.log`.

**Kaynak.** `VulkanSkinningBatch.cpp` gerçek RT iskelet işi varsa kendi aygıtına yalnız `skinning.spv` hesabını ilk kullanımda kurar. Yeni dar `RtSkinningWarmup.h` paketlenmiş SPIR-V'yi uzunluk/sihirli sayı ile doğrular, eski RT shader arama sırasını ve `mesh_shapes.spv` yolunu kullanır. Hazır hattı ve descriptor setlerini yeniden kurmaz, yeni bir çizim/RT pipeline/saç veya ekran görüntüsü başlatmaz. Statik BLAS'lar soğuk başlangıçta disk okumaz, eksik shader/hata gerçek eski yedeğe gider. `VulkanBackend.cpp` ilk gerçek render için aynı yardımcıyı çağırır; yalnız bu çağrı hattı yeni kurmuşsa önceki paleti tekrar yükler. Şekil shader'ı, dosya biçimi, sayaç ve ABI değişmedi.

**Kontrol.** Release Studio/Player × VulkanBackend/VulkanSkinningBatch, MSVC gerçek /Zs /Y-: **4/4** (3,35–10,44 sn). Yerel C++ sözleşme testi: statik/geçersiz değil gerçek dağıtım SPV'si, ilk kurulum, 100 sıcak poz, ilk renderda ikinci kurulum yok, ayrı aygıt/hata/yeniden deneme ve eksik dosya; 0,05 s. Bu native testteki aygıt bir sayaç taklididir; yukarıdaki canlı sürücü kontrolü bundan ayrıdır. Kanıt: `docs/dev/.captures/hiz2_shape/checks.json`.

**Yeni derlemede kabul:** Yeni, özel adla başlatılmış boş Studio'da **önceden render almadan** `python -B scripts/test/rt_hiz2_saved_shape_ipc.py docs/dev/.captures/sac1/horse_sac1_c_gallop.rtp --fresh-disposable-instance`. Gerçek oynatma ve en az 6 sunulmuş kare, şekil prepare/record > 0, sıcak static_upload=0, fallback=0. Test sahneyi kaydetmez; sonunda boşaltır. Bu kaynakla yeni Studio çalıştırılmadı. Tam kürk ≥30 FPS ayrıca ölçülür.
