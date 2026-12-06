# RayTrophi Algılama (Perception) Mimarisi — Çoklu Kamera (RGB / RGB-D), Çoklu PC ve Modüler Temsil

> **Durum:** TASARIM BELGESİ — 2026-12-05. Bu belge, tek/çoklu normal RGB veya RGB-D kameraları, aynı PC veya ayrı algılama PC'sini, 3B iskelet füzyonunu ve isteğe bağlı oyuncu kartı (`PlayerDepthCard`) akışını oyun-bağımsız genel motor altyapısı olarak tanımlar.

---

## 1. Amaç ve Tasarım İlkeleri

RayTrophi algılama altyapısı tek bir demo (ör. Balon Boyama) için değil, **herhangi bir oyun, etkileşimli sergi veya AVM kiosk uygulamasında** yeniden kullanılabilecek genel bir motor alt sistemi olarak tasarlanır ([GAME_MODULE_BOUNDARY.md](GAME_MODULE_BOUNDARY.md) sınırlarıyla uyumlu).

1. **Oyun-bağımsız çekirdek:** Algılama hattı ve motor çekirdeği oyuna özgü kuralları, nesneleri veya olay adlarını bilmez; yalnızca standart 15 eklemli 3B insan iskeleti (`schema.py` / `Input/BodyPoseRuntime.h`) ve istenirse kırpılmış oyuncu kartı (`PlayerDepthCard`) üretir.
2. **Sensör-bağımsız giriş (1–4 kamera, RGB / RGB-D / Karma):**
   - **1 RGB:** Geliştirme ve düşük maliyetli temel kurulum (mevcut MediaPipe + homografi yolu).
   - **1 RGB-D:** Tek kamerada metrik derinlik ($Z$); el/ayak ileri-geri hareketi ve uzanma (`reach`) doğruluğu belirgin biçimde artar.
   - **2–4 RGB:** Birden fazla açıdan alınan 2B eklemlerin 3B üçgenlemesi (*triangulation*) ile normal RGB kameralardan da gerçek 3B derinlik elde edilir.
   - **2–4 RGB-D (veya Karma RGB-D + RGB):** Kalabalık (4–10 kişi) AVM sahalarında kapanmayı (*occlusion*) çözer ve en kararlı 3B poz + derinlik verisini üretir.
   - **Üst sınır (4 kamera):** 4×3 m tipi kiosk alanlarında 2 kamera kapanmaların büyük bölümünü çözer; 3–4 kamera geniş alanları kapsar. 4 kameranın ötesinde bant genişliği, zaman eşitleme ve kalibrasyon maliyeti getiriyi aşar.
3. **Topoloji-bağımsız dağıtım (Aynı PC veya Ayrı PC):** Algılama hattı ister Player ile aynı bilgisayarda (`127.0.0.1` + Windows Shared Memory), ister kameraların bağlı olduğu ayrı bir algılama/mini-PC'de (LAN üzerinden UDP + isteğe bağlı sıkıştırılmış kart) çalışır. Render tarafı kaynak ayrımını görmez.
4. **Açık akış ve temsil farkındalığı:** Player/Studio sahneye göre hangi veri akışlarının gerektiğini (`skeleton_only` veya `skeleton_and_card`) algılama tarafına bildirir; kullanılmayan kart verisi üretilmez ve ağa basılmaz. Sahne içinde oyuncunun nasıl temsil edileceği (`card`, `avatar`, `proxy_only`, `hybrid`) sahne/modül kararıdır.
5. **Donanım olmadan geliştirilebilirlik:** Sentetik çoklu-kamera üreteci (`replay_synthetic`) ile gerçek fiziksel kamera bağlamadan 2–4 sanal RGB/RGB-D kamera, gürültü ve kapanma senaryoları test edilebilir.

### Platform Bağımsızlık ve ARM Linux Desteği

Algılama katmanı için **Python + NumPy + takılabilir C++/GPU/NPU çıkarım motorları** (`ONNX Runtime`, `TensorRT`, `OpenVINO`, `RKNN`, `MediaPipe`) doğru mimari katmandır:

- **Ağır iş yerel C++/GPU/NPU'da çalışır:** Görüntü yakalama, poz çıkarımı ve kart maskelemesi C++/CUDA/NPU tarafında yürür; Python yalnızca orkestrasyon ve ağ aktarımını yönetir.
- **Füzyon maliyeti ihmal edilebilir (~1–2 ms):** Zaman eşleme, Macar eşleştirmesi, DLT/SVD üçgenleme ve One-Euro filtrelemesi NumPy vektör işlemleriyle 4 kamera × 10 kişi için ~1–2 ms sürer; C++ yeniden yazımı gerektirmez.
- **Ağ protokolü dilden ve işletim sisteminden bağımsızdır:** Ayrı algılama kutusu ARM Linux üzerinde çalışırken, Windows üzerindeki RayTrophi Player/Studio aynı JSON/TCP + UDP + sıkıştırılmış kart sözleşmesini tüketir.

| Hedef Donanım | Kapasite ve Notlar |
|---|---|
| **Jetson Orin Nano (ARM + CUDA GPU)** | 2–4 kamera + kart @ 30–60 FPS |
| **Orange Pi 5 / RK3588 NPU** | 1–2 kamera (`RKNN` ile YOLO-Pose) @ 30 FPS |
| **Raspberry Pi 5 (yalnız CPU)** | 1 kamera hafif model (Hailo-8L AI HAT ile 2 kamera rahatlar) |
| **Intel N100 Mini-PC** | `OpenVINO` iGPU ile 2 kamera, yüksek sürücü uyumu |

**Çapraz platform kuralları:**
1. **Windows'a özgü aktarım yalıtımı:** Windows Named Pipe (`transport.py`) ve Windows Shared Memory (`video_card.py`) yalnızca yerel Windows aktarım adaptöründe izole tutulur; algılama, füzyon ve LAN UDP/TCP katmanı %100 işletim sisteminden bağımsız kalır.
2. **Donanıma göre takılabilir `PoseEstimator`:** Poz çıkarım arayüzü hedef donanıma göre değiştirilebilir (`TensorRT` / `OpenVINO` / `RKNN` / `ONNX` / `MediaPipe`).
3. **Saf çekirdek bağımlılıkları:** Çekirdek füzyon ve şema modülleri yalnızca Python standart kütüphanesi + `NumPy` üzerinde tutulur; x86'ya veya Windows'a özgü bağımlılık içermez.

---

## 2. 4 Katmanlı Modüler Mimari

```mermaid
flowchart LR
    subgraph L1["1. Sensör ve Çıkarım Katmanı"]
        S1["SensorAdapter (RGB / RGB-D / Sentetik)"]
        P1["PoseEstimator ve MaskExtractor"]
        S1 --> P1
    end

    subgraph L2["2A. Fiziksel Oda Kalibrasyonu"]
        C1["Intrinsics + Extrinsics (room_rig.v1.json)"]
    end

    subgraph L3["3. Füzyon ve Kart Katmanı"]
        F1["Zaman Eşleme + Kişi Eşleştirme"]
        F2["3B Füzyon (DLT / Ağırlıklı RGB-D) + One-Euro"]
        K1["Hero Kamera Kart Hattı (want_card açıksa)"]
        F1 --> F2
    end

    subgraph L4["4. Aktarım ve Player/Studio"]
        T1["Aynı PC (IPC + SharedMem) / Ayrı PC (LAN TCP+UDP)"]
        PL["Player/Studio (Yerleşim 2B + Kart / 3B Avatar / Proxy)"]
        T1 --> PL
    end

    P1 --> F1
    C1 --> F1
    S1 --> K1
    C1 --> K1
    F2 --> T1
    K1 --> T1
    PL -. "want_card ve akış kontrolü" .-> T1
```

---

### Katman 1: Sensör & Çıkarım Katmanı (`SensorAdapter` + `PoseEstimator` / `MaskExtractor`)

Her kamera kaynağı, sürücü ve SDK ayrıntılarını gizleyen tek bir ortak kare sözleşmesi (`SensorFrame`) üretir:

| Alan | Açıklama |
|---|---|
| `camera_id` | Benzersiz kamera kimliği (ör. `"cam_front"`, `"cam_left"`) |
| `timestamp_ns` | Monotonik saat damgası (nanosaniye; çoklu kamera eşlemesi için) |
| `rgb` | Doğru yöne çevrilmiş (`upright`) BGR/RGB görüntü |
| `depth_m` *(opsiyonel)* | `rgb` ile hizalanmış (*aligned*) metre cinsinden `float32` derinlik haritası (yalnızca RGB-D) |
| `intrinsics` | `Pinhole` parametreleri (`width, height, fx, fy, cx, cy` ve distorsiyon) |
| `extrinsics_room` | Kalibrasyon modülünden gelen 4×4 `camera -> room` dönüşüm matrisi |

**Tak-çalıştır sürücü adaptörleri (`SensorAdapter`):**
- `rgb_opencv`: Standart USB/RTSP RGB kameralar (mevcut `video_card.py` döndürme ve boyut kurallarıyla uyumlu).
- `rgbd_orbbec`: Orbbec SDK (ör. Femto / Astra serisi; hizalanmış renk + derinlik + varsa gömülü iskelet).
- `rgbd_realsense`: Intel RealSense SDK (ör. D435/D455; hizalanmış `color` + `depth`).
- `replay_synthetic`: Kayıtlı video/derinlik veya matematiksel sanal çoklu kamera üreticisi (kamera olmadan test için).

**Çıkarım motorları (`PoseEstimator` / `MaskExtractor`):**
- İskelet çıkarımı için tekil kamera akışından bağımsız arayüz: MediaPipe Pose, YOLO-Pose, RTMPose veya sensör SDK'nın kendi iskelet motoru (ör. Orbbec Body Tracking) aynı `RawCameraObservation` (2B eklemler + güven, varsa sensör-uzayı 3B eklemler) yapısını üretir.
- `MaskExtractor` yalnızca `want_card=true` iken ve **yalnızca seçili `hero_camera_id` için** çalıştırılır; böylece yan kameralar segmentasyon maliyetine girmez.

---

### Katman 2: İki Aşamalı Kalibrasyon Modülü

Kalibrasyon sorumlulukları donanım kurulumunu oyun sahnesinden ayırmak için iki bağımsız modüle bölünür (mevcut `PLAYER_BODY_ROOM_MAPPING.md` ve `calibration.py` yaklaşımının genelleştirilmiş hali):

#### 2A. Sensör & Fiziksel Oda Kalibrasyonu (Algılama Modülü — Oyundan Bağımsız)
- **Nerede çalışır?** Algılama PC'sinde (veya tek PC'de algılama modülünde).
- **Neyi kalibre eder?**
  1. Her kameranın iç parametreleri (*intrinsics*: odak uzaklığı, merkez, lens distorsiyonu).
  2. Çoklu kameraların birbirine ve fiziksel zemine göre konum/yönelimleri (*extrinsics*): ChArUco/ArUco tahtası veya mevcut 4 köşe (`front_left`, `front_right`, `back_right`, `back_left`) zemin referansı ile çözülür.
  3. **Ortak sağ-elli oda koordinat sistemi:** `X` soldan sağa, `Y` yukarı, `Z` arkadan öne (kameraya doğru), birimi **metre**.
  4. `hero_camera_id` (kart üretimi için birincil ön kamera) ve fiziksel oyun alanı sınırları (`room_bounds_m`).
- **Çıktı dosyası:** `room_rig.v1.json` (versiyonlu, tüm kamera intrinsics/extrinsics matrislerini ve oda boyutunu içerir). Oyun/sahne değiştiğinde **bozulmaz**.

#### 2B. Oda → Sahne Yerleşimi (Player / Studio — Sahneye Bağımlı)
- **Nerede çalışır?** RayTrophi Player / Studio içinde (mevcut `player.operator calibration.placement` ve `Input::BodyPlayArea` yapısı).
- **Neyi ayarlar?** Fiziksel oda dikdörtgeninin sanal sahnedeki yeri (`center_x`, `center_z`, `yaw_degrees`, adım ölçeği) ve o sahnede oyuncunun **temsil modu** (`card`, `avatar`, `proxy_only`, `hybrid`).
- **Neden ayrı?** Aynı AVM kioskunda farklı bir sahne veya oyun açıldığında kameraları yeniden kalibre etmek gerekmez; yalnızca sahneye özgü yerleşim ve temsil modu yüklenir.

---

### Katman 3: Çoklu Kamera Füzyon & İsteğe Bağlı Kart Katmanı (`FusionPipeline`)

#### A. İskelet Füzyonu (1–4 Kamera, Gerçek Birleştirme)
1. **Zaman penceresi eşleme (*Time Sync Window*):** Farklı kameralardan gelen kareler donanım senkronu olmasa bile `timestamp_ns` üzerinden ~30–40 ms pencerede gruplanır. Bir kamera geçici gecikirse veya koparsa sistem mevcut kameralarla kesintisiz devam eder (*graceful degradation*).
2. **Çoklu kamerada kişi eşleştirme (*Cross-View Association*):**
   - RGB-D kameralarda her kişinin oda uzayındaki gövde merkezi/pelvis konumu doğrudan 3B Öklid mesafesiyle eşleştirilir.
   - Normal RGB kameralarda eklem ışınları arasındaki epipolar/3B ray-mesafesi maliyet matrisi oluşturulur ve Macar (*Hungarian*) eşleştirmesiyle aynı kişiye ait görünümler gruplanır.
   - Zamansal takip (*Temporal ID Tracking*) ile oyunculara kararlı `person_id` atanır (4–10 kişi için ID sıçramaları önlenir).
3. **15 Kanonik Eklem İçin 3B Füzyon (`JOINTS`):**
   - **Tek RGB:** Mevcut zemin homografisi + gövde uzuv ofseti fallback'i.
   - **2–4 RGB:** Kalibre edilmiş projeksiyon matrisleriyle güven-ağırlıklı **DLT / SVD 3B üçgenleme** (*triangulation*) ve yüksek yeniden-projeksiyon hatasına (*reprojection error*) sahip aykırı kamera gözlemlerinin elenmesi.
   - **1–4 RGB-D:** Her kameranın 2B eklem pikselinden (komşu geçerli piksellerin medyanıyla gürültüye dayanıklı) derinlik okunarak `extrinsics_room` ile oda uzayına taşınır; çoklu kamerada güven-ağırlıklı 3B birleştirme ve medyan/RANSAC aykırı değer reddi uygulanır.
   - **Karma (RGB-D + RGB):** RGB-D'den gelen 3B nokta ile normal RGB'nin epipolar ışın kısıtı birlikte en küçük karelerle çözülür; RGB-D kapanmada kaldığında normal RGB üçgenlemeyi ayakta tutar.
4. **Düşük Gecikmeli Yumuşatma & Anatomik Kısıt:**
   - Her eklem ekseni için **One-Euro Filter**: Oyuncu sabit dururken kamera titremesini (jitter) bastırır; hızlı el/ayak vuruşunda gecikmeyi minimumda tutar.
   - Anlık sıçramalara karşı kemik uzunluğu tutarlılığı ve fiziksel hız üst sınırı denetimi.

#### B. Kart Hattı (`PlayerDepthCard`) — Birleştirme Değil, Hero Seçimi
- Birden fazla kamera görüntüsünü tek bir 2B kartta piksel düzeyinde birleştirmeye (*volumetric stitching*) çalışmak yüksek CPU/GPU yükü ve kenar hayaletleri üretir.
- **Doğru yöntem:** Kart görüntüsü (RGBA cutout) yalnızca kalibrasyonda belirlenen **tek bir `hero_camera_id`** kamerasından üretilir (`video_card.py` mantığı: maks. 640 px kırpılmış kare).
- **Derinlik ve zemin ankrajı:** Eğer `hero` kamera RGB-D ise gerçek hizalanmış derinlik (`rgbd_reference.py` çizgisi); normal RGB ise **çoklu kamera iskelet füzyonundan gelen kesin 3B pelvis/ayak derinliği** kart ankrajına yazılır. Böylece normal RGB çoklu kamera kurulumunda bile kart sahnede doğru derinlikte durur.
- **`want_card = false` iken sıfır maliyet:** Kart maskeleme, kırpma ve paketleme tamamen atlanır.

---

### Katman 4: Aktarım Katmanı & Player/Studio Sözleşmesi

Algılama sürecini hem aynı PC'de hem ayrı PC'de birebir aynı mantıkla çalıştırmak için çift modlu ince bir aktarım katmanı kullanılır:

#### 1. Kontrol Kanalı (TCP / JSON — Düşük Frekans)
- El sıkışma ve yetenek bildirimi: Algılama sunucusu bağlandığında kapasitesini bildirir (`cameras`, `has_depth`, `supports_card`, `room_bounds_m`).
- **Abone akış kontrolü:** Player/Studio o anki sahneye göre `perception.set_streams` mesajını gönderir:
  - `want_skeleton`: `true | false`
  - `want_card`: `true | false`
  - `card_max_side`: ör. `640` / `384`, `card_fps`: ör. `30`
- Sağlık ve telemetri (*heartbeat*): Algılama PC FPS'i, aktif kamera sayısı, düşen kamera uyarıları.

#### 2. İskelet Veri Kanalı (Aynı PC: Loopback UDP / IPC — Ayrı PC: LAN UDP)
- **Neden UDP?** 10 kişinin 15 eklemli 3B pozu paket başına yalnızca birkaç kilobayttır; 30–60 Hz akışta LAN gecikmesi <1 ms olur. Eski sıra numaralı (*sequence*) paket geldiğinde bekletilmeden atılır (*head-of-line blocking* olmaz).
- Mevcut `schema.py` sözleşmesi (`t`, `persons` -> `id`, `confidence`, `joints[15] = [x, y, z, conf]`) korunur; Player içinde mevcut `Input::BodyPoseRuntime::set` yoluna doğrudan beslenir.

#### 3. Kart Veri Kanalı (`want_card = true` iken)
- **Aynı PC:** Mevcut sıfır-kopya **Windows Shared Memory** (`Local\RayTrophiVideoCard.v1`) aynen kullanılır.
- **Ayrı PC (LAN):** Kırpılmış RGBA kart karesi + başlık metadata'sı (zemin ankrajı, kart yüksekliği, sıra numarası) hafif/hızlı sıkıştırma (ör. renk için JPEG/WebP + alfa/derinlik için LZ4/Zstd veya PNG-alfa) ile ağdan gönderilir; Player tarafındaki hafif alıcı modülü bunu çözüp mevcut `Local\RayTrophiVideoCard.v1` / `Backend::PlayerDepthCard` girişine yazar.
- **Sonuç:** Vulkan render boru hattı (`PlayerDepthCard.h`) ve fizik/rig katmanı (`ExternalBodyRig.h`, `BodyProxy.h`) verinin aynı PC'den mi yoksa ayrı bir algılama PC'sinden mi geldiğini bilmez.

#### 4. Player / Studio Tarafı Sorumlulukları (IPC + Python Ortak Yüzeyi)
Workspace kuralı gereği yeni kullanıcı/operatör özellikleri aynı çekirdek servisi üzerinden hem IPC hem Python API ile sunulur:
- **`perception.status`:** Aktif topoloji (`local` / `remote`), bağlı kamera sayısı ve türleri (`rgb` / `rgbd`), güncel iskelet/kart FPS ve gecikmesi, `want_skeleton` / `want_card` durumu.
- **`perception.set_streams`:** İhtiyaç duyulan akışların açılıp kapatılması (`skeleton_only` vs `skeleton_and_card`).
- **Sahne temsil modu (`player.representation` / oyun tasarımı):**
  - `card`: Yalnızca `PlayerDepthCard` çizilir + iskelet etkileşimi çalışır (`want_card=true, want_skeleton=true`).
  - `avatar`: Yalnızca `ExternalBodyRig` 3B karakter sürülür (`want_card=false, want_skeleton=true`).
  - `proxy_only`: Görsel oyuncu/avatar olmadan yalnızca görünmez fizik/kapsül/jest etkileşimi (`want_card=false, want_skeleton=true`).
  - `hybrid`: Hem kart hem 3B avatar/proxy aktif.

---

## 3. Kamera Olmadan Geliştirme ve Doğrulama (`replay_synthetic`)

Fiziksel kameralar elimizde yokken bile tüm çoklu-kamera füzyon ve ağ katmanını doğrulamak için sentetik test düzeneği kullanılır:

1. **Sanal Sahne & Kamera Üreteci:** Bilinen gerçek (*ground-truth*) 3B iskelet hareketleri (ör. 4–10 kişinin yürüme, el uzatma, zıplama animasyonları) 2–4 sanal kameranın `intrinsics` + `extrinsics` matrisleriyle 2B piksel ve isteğe bağlı gürültülü derinlik haritalarına projekte edilir.
2. **Kapanma ve Gürültü Enjeksiyonu:** Rastgele bir kamerada bir oyuncunun kolunun kapanması, piksel/derinlik gürültüsü veya tek kameranın geçici kopması simüle edilir.
3. **Nicel Kabul Ölçütleri:**
   - 3B eklem yeniden yapılandırma hatası (*RMSE*, mm cinsinden; hedef 2+ kamera için `< 25–35 mm`).
   - ID tutarlılığı (kesişen oyuncularda ID değişimi / kaybı olmaması).
   - Ayrı PC simülasyonunda (`127.0.0.1` loopback ve LAN) iskelet paket gecikmesi, paket kaybı altında kararlılık ve `want_card=false` iken kart bant genişliğinin sıfıra düşmesi.

---

## 4. Aşamalı Uygulama Yol Haritası

| Faz | Kapsam | Çıktı / Doğrulama |
|---|---|---|
| **Faz 1: Soyutlama & Sözleşme** | `SensorAdapter`, `SensorFrame`, `room_rig.v1.json` şeması ve `replay_synthetic` üreticisi (`tools/perception_bridge`) | Mevcut tek-kamera `bridge.py` davranışını bozmadan sanal 2–4 kamera verisi üretimi |
| **Faz 2: Çoklu Kamera Füzyon Çekirdeği** | Zaman eşleme, Macar/3B kişi eşleştirme, RGB DLT/SVD üçgenleme + RGB-D ağırlıklı füzyon, One-Euro filtresi | Kamera olmadan sentetik doğrulama testi (RMSE, kapanma ve tek kamera düşüş testleri) |
| **Faz 3: Ayrı PC Aktarım Katmanı** | TCP kontrol el sıkışması + UDP 3B iskelet akışı + `want_card` kontrollü sıkıştırılmış kart alıcısı → `BodyPoseRuntime` / `PlayerDepthCard` beslemesi | Loopback ve iki PC arasında gecikme, jitter ve `want_card` aç/kapa testi |
| **Faz 4: Kalibrasyon Aracı & Player/Studio Kontrolü** | Çoklu kamera ChArUco / 4-köşe kalibrasyon yardımcısı + `perception.status` / `perception.set_streams` IPC & Python bağlamaları + temsil modu seçimi | Studio ve Player canlı kabul (kart modu + 3B avatar modu + ayrı PC geçişi) |

---

## 5. Mevcut Altyapıyla Uyum

Bu tasarım sıfırdan bir motor yazmaz; depodaki mevcut yapı taşlarını doğrudan korur ve genişletir:
- **3B İskelet Tüketimi:** [BodyPoseRuntime.h](../../RayTrophiStudio/source/include/Input/BodyPoseRuntime.h) ve [RtApiBodyPose.h](../../RayTrophiStudio/source/include/Api/RtApiBodyPose.h)
- **3B Avatar Sürüşü:** [ExternalBodyRig.h](../../RayTrophiStudio/source/include/Input/ExternalBodyRig.h)
- **Oyuncu Kartı Çizimi:** [PlayerDepthCard.h](../../RayTrophiStudio/source/include/Viewport/PlayerDepthCard.h) ve [video_card.py](../../tools/perception_bridge/video_card.py)
- **RGB-D Projeksiyon ve Oda Eşleme Temeli:** [rgbd_reference.py](../../tools/perception_bridge/rgbd_reference.py), [calibration.py](../../tools/perception_bridge/calibration.py) ve [PLAYER_BODY_ROOM_MAPPING.md](PLAYER_BODY_ROOM_MAPPING.md)
