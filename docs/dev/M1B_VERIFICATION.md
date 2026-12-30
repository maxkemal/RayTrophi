# M-1B — Seçili klip ve gerçek rig uyumsuzluğu kabul testi (2026-12-30)

**Çevrimdışı PASS, yeni canlı motor yürütümü henüz ölçülmedi.** Kullanıcı Release build sonrasında aynı tek test çalıştırılmalıdır. Studio başlatılmadı ve Windows proje build yapılmadı.

## Test

    python -B scripts/test/rt_cinematic_character_ipc.py --offline --report docs/dev/.captures/m1b_review/offline_verification.json

Derleme ve yalnızca bu test için ayrılmış boş Studio oturumu/Vulkan RT sonrasında:

    python -B scripts/test/rt_cinematic_character_ipc.py --live --confirm-empty-scene --report docs/dev/.captures/m1b_review/live_verification.json

Live test kullanıcı projesine dokunmaz; boş olmayan sahneyi reddeder. Önceki Claude düzeltmeleri korunmuştur: RayFusion'ın raster instance sayacı, görünür parçalarda CPU geometri kapısı (gizli parça yeniden skinlenmeyebilir), pose-view için önce Scene sırası ve 12 stride'lık seçili native yürüyüş klibi. M-1B'de Ozz fallback denenmiyor; gerçekte authored_clip pose_source koşulu okunur.

## Yeni gerçek kabul kapıları (build sonrası)

1. Selected native walk klibi 12 stride, 3+ farklı gerçek timeline karesi, yalnız authored_clip. Ayak yükünün bir kanalda değişim aralığı >1e-3, efor >0. Aynı gerçek anlık motor snapshot'ında efor/yük, bağ-local swing vektörleri, dört karın/nefes/göğüs katsayısı, palette ve actual CPU P. Swing ve karın pik hareketi ayrı ayrı >0,01 mm. Her görünür parça için gerçek aynı-frame sample-world ve bağımsız Python farkı ≤0,5 mm; şekil ağırlıkları skin sonrası veya bir kare geriden uygulandığında gerçek CPU farkı saklanmaz. GPU cihaz pozisyon doğrudan geri okunmuyor; CPU may be stale için dürüst FAIL/BLOCKED.
2. Timeline pause sonrası üç ayrı frame-loop gözlemi aynı timeline kare ve bit eşit efor/yük/swing/abdomen; iki dinamik tepkinin sıfırlanmaması. Aynı karede gerçek geçici Pose mode head-local 2° önizleme, iptal; pose source=pose, preview flag, swing ve karın bit eşit, geri dönen klip birikimi korunur. Commit/key yapılmaz.
3. Aynı seçili klipte game quality: mevcut anim.physical.secondary üzerinden gerçek FleshSwing etkin. Kanonik Body mesh.shapes.list içinde gerçek flesh_swing_runtime delta ağırlıklarının bacak ve karın/göğüste >1e-5 olması; pause sonrası bit eşit ve sıfırlanmaması. Yüz gerçek jaw-relative-to-head dünyada 0→30° komutuna >15° rotasyon; ikincil motion etkin iken gerçek tail local rotation ile authored local rotation farkı >0,05° ve profile link sayısı >0. Bunlar yalnız ayar readback'i değil; deforme kanonik veriden ölçülür.
4. Saydam görünüm: RT deri opacity .12, kas .40, transmission 0; diğer görünümlerde opacity 1 ve transmission 0'a dönüş. Material/RayFusion gerçek backend visibility ve canonical material okumaları korunur; xray mesh visibility maskeleri tüm backend'lerde aynı (skin/muscle/bone/eye). Ek gerçek material restore testi: disposable skin/muscle asıl materyallerine varsayılandan farklı opacity/transmission/roughness yazılır; xray'de farklı view-only clone bağlandığı, asıl materyal parametrelerinin değişmediği, skin'e dönünce özgün material name/parametrelerinin geri geldiği okunur. Değerler test sonunda eskiye döner. RTP xray kaydet/aç sonrası aktif klon ve skin'e dönünce özgün materyal binding tekrar kontrol edilir. Raster saydamlığının görsel kalitesi kullanıcı build sonrası ayrıca bakılacak; görüntü üretmeden kabul iddia edilmez.
5. Doğru role-preserving head rename: core Swing::role rigAnatomy.roles listesindeki role -> bone eşleşmesini kullanıyor; renamed bone canonical role ve parent/rest varsa geometrik rig doğrulanır. Bu yüzden meshless geçerli atın body_missing vermesi doğrudur. Aynı disposable meshless rig üzerinde head local-rest x +0,05 m (gerçek nonuniform rest farkı; scale değil), cinematic_anatomy_rig_rest_mismatch beklenecek. Test kullanıcı asset'ini veya gerçek rig'ini bozmaz.
6. M-1 önceki dört görünüm/12 backend mask, Python binding, RTP roundtrip, original game restore, gerçek GPU timestamp/VRAM ve olumsuz parametre kapıları korunur.

## Ölçülen offline

Değişmeyen RTANAT01 file 80.583.629 B, 55 joint. Tüm 5 part'nin gerçek source topolojileri, weight ve endpoint doğrulaması yeniden PASS; bit eşit 4 Python motion matrix, en büyük float32 vs double transport farkı 0,000419 mm. Çıkış kodu 0. Ayrıntı docs/dev/.captures/m1b_review/offline_verification.json. Yeni test kaynağı AST parse PASS.

Seçili klip, oyun/yüz/ikincil hareket, saydam görüntü, yeni GPU zaman ve bellek, gerçek IPC rest mismatch sonuçları **NOT_RUN**; kullanıcı derlemesi sonrası bu kapılar yeniden ölçülmelidir.
