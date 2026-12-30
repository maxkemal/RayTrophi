# M-1 / madde 4 — Sinematik anatomi API, UI ve kaydet-aç

**Kaynak ve sözdizimi tamam; live Studio/Player derlemesi kullanıcıda.** M-1 motor tarafındaki tek karakter durumu CinematicAnatomy çekirdeğidir. Panel, IPC ve Python yalnız aynı servisi çağırır. Mevcut rig.get_anatomy / rig.set_anatomy iskelet rol/eklem authoring profiliyle karıştırılmamalıdır.

## Kontrol sözleşmesi

- Varsayılan her karakter: quality=game, view=skin, effort_multiplier=0.8, swing={enabled:true,amount:1}; game modunda sinematik efor/salınım çalışmaz ve eski game gövdesi değişmez.
- Quality game|cinematic; View skin|muscle|bone|xray. Deri/kas/iskelet/saydam görüntüsü aynı karakterin aynı pose authority'sinde, ayrı runtime düz ağlar. Efor elle çarpan [0,2], mevcut basış yüküyle birlikte hesaplanır. Swing enabled boolean ve amount [0,2]. Setter kısmî patch, bırakılan alanlar korunur; hatalı alan, tür veya aralık kabul edilmez.
- rig.anatomy.get **Read**; rig.anatomy.set **SceneWrite**, proje değişikliği. Her iki yöntem Player IPC allow-list'te. Dışarıdan asset yolu veya dosya yazma parametresi yok; çekirdek kendi tür/rig eşli dosyasını açar. Hatalı/missing asset veya rig kimlik/ebeveyn/rest uyuşmazlığı (cinematic_anatomy_file_missing, cinematic_anatomy_rig_identity_mismatch, ..._rig_rest_mismatch vb.) yöntemin açık hata kodudur, mevcut kalite değiştirilmez. Bilinmeyen karakter ve aktif render kilidi de açık hatadır.

IPC örnek parametreleri:

    {"method":"rig.anatomy.get","params":{"character":"Horse_1"}}
    {"method":"rig.anatomy.set","params":{"character":"Horse_1","quality":"cinematic","view":"muscle"}}
    {"method":"rig.anatomy.set","params":{"character":"Horse_1","effort_multiplier":1.2,"swing":{"enabled":true,"amount":0.6}}}
    {"method":"rig.anatomy.get","params":{"character":"Horse_1","samples":true}}
    {"method":"rig.anatomy.set","params":{"character":"Horse_1","quality":"game"}}

Embedded Python:

    state = rt.rig.anatomy_get("Horse_1")
    state = rt.rig.anatomy_set("Horse_1", {"quality": "cinematic", "view": "bone"})
    state = rt.rig.anatomy_set("Horse_1", {"swing": {"amount": 0.5}})
    samples = rt.rig.anatomy_get("Horse_1", samples=True)

Get/set report: kalite/görünüm/ayarlar, loaded, species, asset_bytes ve shape_delta_bytes, body_scale, gerçek runtime meshes/vertex/triangle counts, efor yük/katsayıları, swing_bind_weights ve abdominal_channels. Samples true isteğe bağlı skin_matrices ve parça başına bind/world sample pozisyonları; kaynak işareti CPU GeometryDetail (GPU skinning karelerinde stale olabilir). Bu GPU readback değildir; gerçek kıyas/bellek/zaman canlı test ayrı doğrulanacaktır.

Character Studio'da seçili karakterin mevcut inspector'ında “Anatomy / Quality” kartı: Quality, dört View, effort, swing toggle ve amount. Game'de cinematic view/effort devre dışı; kalite seçince aynı çekirdek ayarlar okunur. Profil yoksa hata metni, yükleme fallback'inde “Anatomy asset unavailable” ve last_error. rig.studio panel state'i ayrıca cinematic_anatomy raporu taşır; ayrı kopya UI ayarı yok. Dar ekran full-width combo/slider, viewport'a özel render hilesi yok.

## Kaydet-aç

importedModelContexts[].cinematicAnatomy sürümlü metadata (version 1): quality, view, effort_multiplier, swing ve varsa orijinal game mesh görünürlük snapshot'ı. Legacy / default game karakterinde yeni alan yazılmaz. TriangleMesh::transient var olan serializer dışlamasını kullanır; runtime character__Anatomy_* flat mesh'ler kalıcı geometriye girmez. Save hook aynı modelin transient runtime mesh isimlerini rigBoundMeshes çıktısından çıkarır. members zaten yüklemede gerçek model mesh adlarından yeniden kurulur.

Open: mevcut import model context, kemik ağırlıkları, materyaller, rig members ve animator initialize sonrası, ilk normal animation update öncesi kaydedilmiş kalite/ayar çekirdekten tekrar kurulur. Game mesh'lerin kayıtlı orijinal görünürlük durumları önce yalnız kendi model üyelerine uygulanır. Dataset dosyası yok/rig uyuşmazsa proje diğer içerikleriyle açılır; orijinal game gövdesi görünürlüğü geri yüklenir, requested_quality ve last_error getter/panelde, ProjectManager logda açık fallback. Sonraki başarılı değişiklik hatayı siler. Runtime mesh'ler yeniden üretilir, ikilenmez. Global material manager tarafından kaydedilebilecek deterministik anatomi materyal tanımları core tarafından aynı isimlerle yeniden kullanılır; mesh geometry veya transient per-frame data persist edilmez.

## Dar dosyalar

- include/Api/RtApiCinematicAnatomy.h, src/Api/RtApiRigBody.cpp: tek facade, render kilidi, markModified, ortak scene rebuild ve material dirty yalnız kalite/görünüm değiştiğinde; her başarılı patch mevcut animation geometry cache'i invalidate eder (duraklatılmış efor/salınım için). Shape/vertex ABI değişmedi.
- src/Api/RtIpcRig.cpp, src/Api/RtPythonRig.cpp, src/UI/CharacterStudioPanel.cpp: 2 IPC, 2 Python fonksiyonu ve dar kontrol kartı.
- src/Core/CinematicAnatomyPersistence.h, src/Core/ProjectManager.cpp: 3 küçük hook (include, save context, post-init restore), PM R2 dışı 23 satır ek/5 eski satır değiştirilmiş.
- src/Api/RtIpcSecurity.cpp, src/Api/RtPlayerIpcPolicy.h, src/Api/RtIpcMethodDescriptors.cpp, scripts/ipc_descriptor_overlay.json, scripts/audit_ipc_capabilities.py: 2 yeni yönteme explicit capability/Player policy ve üretici schema. Üretici kontrollerindeki KAVAL-1 eski anim.physical.secondary swing eksikliği de gerçek şemasıyla eklendi; physical.status/reset yanlış swing extraction filtrelendi (scripts/gen_ipc_descriptors.py). Diğer R2 yöntemleri/descriptor kayıtları dokunulmadı.

## Denetimler

- Studio Release project defines/include paths, cl /nologo /std:c++20 /EHsc /Zs /FI RtPch.h /DNDEBUG /D_CONSOLE /D_CRT_SECURE_NO_WARNINGS /DRAYTROPHI_ENABLE_OZZ=1 ...: **PASS**, RtApiRigBody.cpp, RtIpcRig.cpp, RtPythonRig.cpp, CharacterStudioPanel.cpp, ProjectManager.cpp, RtIpcSecurity.cpp, RtIpcMethodDescriptors.cpp. Son scalar cache invalidation ve descriptor regenerasyonu sonrası RtApiRigBody.cpp + RtIpcMethodDescriptors.cpp tekrar PASS.
- Player Release aynı flags + /DRT_PLAYER /DRT_NO_CUDA: **PASS**, RtApiRigBody.cpp, RtIpcRig.cpp, ProjectManager.cpp, RtIpcSecurity.cpp, RtIpcMethodDescriptors.cpp; son descriptor regenerasyonu sonrası descriptor tekrar PASS. Derleme/link/Studio/Player açılması yapılmadı.
- python -B scripts/gen_ipc_descriptors.py --check: PASS, 1101 method / 1036 documented / 791 parameter records. Yeni M-1 iki blok generator exact match. KAVAL correction sonrası yalnız anim.physical.secondary eski descriptorı eklendi.
- python -B scripts/audit_ipc_capabilities.py: PASS, 1115 dispatched methods / 49 namespaces, security mirror eş, dead prefix yok, workflow recipes valid ve descriptors current.
- Kullanıcı derlemesinden sonra M-1 ortak tek live IPC testinin (kas ajanının script'i) kalite/view/per-character settings, izin, save/reopen, game dönüşü, CPU/GPU örnekleri ve ölçüm sonuçları beklenir. Bu kaynak tesliminde GPU farkı ≤0.5 mm / zaman/bellek veya başarılı canlı save-aç iddia edilmez.
