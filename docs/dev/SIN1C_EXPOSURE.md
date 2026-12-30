# SİN-1C / 2 — Kamera EV ve post pozlaması

**Karar:** Pozlama kipinin sahibi post zinciridir. Fiziksel kipte kamera EV’sine +1 eklemek kamera çarpanını ikiye katlar. Manual ve Auto Histogram kiplerinde kamera terimi 1 olarak kalır. Kamera değeri kaydedilir, kip kendiliğinden değişmez. Her kipte görüntüyü aydınlatmak için `post.set_exposure {"exposure":…}` **lineer kazanç** alır; örneğin 1 → 2 bir duraktır. Kameranın eski auto/physical bayrakları bu post kapısını sürmez.

**Neden:** `src/PostProcess/PostService.cpp:135–142` fiziksel kip dışında kamera terimini 1 bırakır. Vulkan RT tonemap geçişleri bu terimi kullanır (`src/Backend/VulkanBackend.cpp:7490,8169`); CPU post yolu da aynı servisle eşlenir. 18:13 motorunda +1,5 / +2,5 kamera EV ile eşit PNG gözlemi bu kiplerde beklenir. Diğer kiplerde kamerayı açmak, kayıtlı sahnelerin parlaklığını değiştirirdi. Renderer, shader, RTP ve API imzası değişmedi.

**Değişiklik:** `scripts/ipc_descriptor_overlay.json` ve ondan üretilen `RtIpcMethodDescriptors.cpp`: yalnız `camera.set_ev_compensation` özet/notu. `src/UI/scene_ui_hierarchy.cpp` etkin kamera paneli artık bağlı olduğu kipi ve diğer kiplerde kullanılacak post kazancını gösterir; kapalı kadranın üzerine gelince de açıklaması okunur. Fiziksel kip dışındaki devre dışı olma ve kaydedilmiş kamera değerleri korunur. Kullanılmayan yorumlu kamera ekranı değiştirilmedi.

| Denetim | Sonuç |
|---|---|
| MSVC x64 Release /Zs, Studio IPC tarifi / Player IPC tarifi / Studio hiyerarşi paneli | cl.exe gerçek çıkış kodu 0 / 0 / 0; 0,948 / 0,938 / 19,210 sn. C4530 uyarısı. Player projede paneli derlemiyor: beklenen 3/3; 4/4 değil. |
| `python -B scripts/gen_ipc_descriptors.py --check` | PASS: 1.101 yöntem, 1.036 belgeli, 791 parametreli. Üretilen C++ tam olarak taze üretime eşit, yalnız iki kamera metin satırı değişti. |
| `scripts/test/test_camera_post_ev_contract.cpp` | PASS 36/36: 3 kip × kamera EV −1/0/+1 × post gain 1/2 × sayaç dondurulmuş/açık. Her durumda kamera, post ve bileşik çarpan ayrı ölçüldü. MSVC derleme 27,984 sn, bağlama 0,107 sn, çalıştırma 0,056 sn. |

Bağımsız test üretimdeki `PostService.cpp`, `Exposure.cpp`, `Camera.cpp`, `Vec3.cpp`, `LensWeatherState.cpp` ile bağlandı; Studio/Player işlemi başlatmaz. Yanıt dosyası, cl günlükleri ve çalıştırma sonucu `docs/dev/.captures/sin1c/exposure_native/`. Tekrar için bu dizinde VS x64 Native Tools: `cl @build.rsp`, ardından `link /nologo /OUT:ev_contract.exe /OPT:REF /INCREMENTAL:NO test_camera_post_ev_contract.obj PostService.obj Exposure.obj Camera.obj Vec3.obj LensWeatherState.obj`, sonra `ev_contract.exe`. Bu test GPU PNG veya tam motor link kabulü değildir.

**Tek kullanıcı derlemesi sonrası:** `agent.describe(camera.set_ev_compensation)` yeni tarif; Manual kipte kamera EV 0→+1 için `camera.get.exposure_factor=1` ve aynı sahnede sabit örnekli render değişmemeli; Physical kipte aynı geçiş kamera çarpanını 2× yapmalı (tonemap sonrası PNG sayısının 2× olması beklenmez). Gri, doyguna ulaşmamış yüzey kullan. Her kipte doğrusal post gain 1→2 orta tonları aydınlatmalı. Kabul yeni çekirdek render kodu değil, açıklama ve panel ile mevcut sözleşmenin uyumudur.
