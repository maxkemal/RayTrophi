# M-1 — Tek kabul testi ve çevrimdışı sonuç (2026-12-30)

**Çevrimdışı veri/doğrulama PASS; M-1 canlı motor kabulü henüz yapılmadı.** Windows C++ build ve Studio açma çalıştırılmadı. Kullanıcı derledikten sonra gerçek IPC ölçümü gerekir.

## Tek test komutu

    python -B scripts/test/rt_cinematic_character_ipc.py --offline --report docs/dev/.captures/m1_review/offline_verification.json

Kullanıcı Release build yaptı, ayrı boş Studio oturumunu açtı, Vulkan RT seçti:

    python -B scripts/test/rt_cinematic_character_ipc.py --live --confirm-empty-scene --report docs/dev/.captures/m1_review/live_verification.json

Aynı betik iki çalışma biçimini sunar. Live test Studio başlatmaz; gerçek named pipe üzerinden çalışır, boş olmayan sahneyi reddeder; kendi geçici RTP/Python dosyalarını oluşturarak kaydet/aç test eder, sonra kendi sahnesini temizler. Önceki projeye dokunmaz. --confirm-empty-scene yalnız test için açılmış, boş oturumda kullanılmalı. Vulkan RT yoksa GPU zaman ölçümünü başarılı göstermez.

## Gerçek offline ölçüm

RayTrophiStudio/assets/characters/cinematic/horse.rtanat, RTANAT01 son v1, 80.583.629 B; statik bone/eye alanları tekrar yazılmıyor, geometrileri değişmedi. Bağımsız parser (exporter'ı çağırmaz) 55 kemik kimliği/sırası/ebeveyn/rest pozisyonu doğruladı; kötü magic, yanlış versiyon, kesik ve sonuna fazladan byte eklenen 4 dosya biçimini reddetti. NPZ'deki gerçek son ÖNB-1B/KAS-2 endpoint'ler, önceki fiziksel KAT-2 görünür kas yüzeyi, gerçek kemik ve göz kaynakları ile aynı topoloji; altta kaynak poz verisi ve dinamik alanlar karşılaştırıldı.

| Parça | Köşe | Üçgen | Kaynak uç farkı max mm | Bağımsız 4 poz efor 0/.25/1 float32-double transport max mm |
|---|---:|---:|---:|---:|
| Skin | 95.074 | 190.144 | 0 | 0,000416 |
| Fascia | 95.074 | 190.144 | 0 | 0,000419 |
| Muscle (dış) | 8.995 | 15.446 | 0 | 0,000338 |
| Bone | 399.400 | 799.044 | 0,000084 | 0,000269 |
| Eye | 444 | 880 | 0,000077 | 0,000226 |

Dinamik top-four ağırlık hatası ≤2,981e-8. Et payı/gradient, bölge eforu ve karın/chest basis alanları gerçek Python hesaplarından float32 hassasiyette eşit; maksimum mutlak farklar ayrı birimlerinde sırasıyla 5,933e-6, 2,981e-8 ve 2,966e-8. Kas normal boyunda kaynak eps kaynaklı en büyük sapma 0,001044, bu normal alanı aynen korunuyor. Arşivdeki rest, walk kare12, gallop kare22, graze kare163 matrisleri bugünkü Python referansıyla bit eşit. Offline transport, hassasiyet ve kaynak doğrulamasıdır; henüz C++ veya GPU parity sayılmaz. Ayrıntı docs/dev/.captures/m1_review/offline_verification.json, komut çıkışı 0.

## Build sonrası testin gerçek kapıları

- Default game/skin, effort .8, swing 1 dormant; normal game mesh envanteri sabit, sinematikten game'e dönüşte özgün görünürlük; geçersiz kalite/görünüm/efor/salınım değişimleri atomik RED.
- Salt pose/contact/step karşılaştırması walk/gallop/graze, kalite ve salınım/efor ayarlarında paused bone world transforms bit eşit.
- 4 görünüm × 3 render yolu Material Preview, RayFusion, Vulkan RT: gerçek scene visibility ve backend instance masks; xray opacity/transmission gerçek materyal parametreleri. GPU yolu eksikse ölçüm olarak sıfır yazılmaz.
- Aktif sahnede her parçadan motorun seçtiği 257 kaynak köşe indeksi; bağımsız Python exact baked endpoint + gerçek aynı an efor/yük, bağ-local swing, karın basis, 3x4 bone palette ve actor transform ile yeniden hesaplar. Dünya uzayında max fark ≤0,5 mm. Motorun sample_source=cpu_geometry_may_be_stale_on_gpu olduğu için bu CPU GeometryDetail örneklerinin ölçümüdür. GPU cihazı geometrisi doğrudan geri okunmuyor. GPU skinning sırasında CPU aynası güncel değilse test FAIL/BLOCKED, sahte PASS değil. Doğrudan GPU geometri parity bu API ile kanıtlanamaz.
- Aktif yürüyüş timeline'da gerçek limb swing ve karın katsayıları örneklenir; duraklatılmış pozda fizik integratörü ilerlemez. Aynı kanonik API'ye IPC ve embedded Python kısa çağrıları; RTP gidiş-dönüş ayarları. Eksik wolf binary ve hatalı kendi disposable meshless horse rig doğrulamasında açık hata (ayrıca bağımsız bozuk dosya parser testleri).
- render.gpu_timing_stats cihaz timestamp'lerinden aynı kamera, çözünürlük ve bekleyen örnek penceresiyle 8 dispatch game/cinematic farkı; perf.get_gpu_memory driver process usage ve tracked device-local delta. Bu GPU dispatch maliyetidir, CPU host telemetry farklı kalemdir ve raporda ayrı. Gerçek GPU sayıları şu an **NOT_RUN**.

Kabul bağımsız canlı ölçümden sonra; bu teslim yalnız offline PASS ve hazır test altyapısı. Önceki anatomik paketlerin KISMİ/FAIL bulguları bu aktarımda düzeltilmedi/saklanmadı.
