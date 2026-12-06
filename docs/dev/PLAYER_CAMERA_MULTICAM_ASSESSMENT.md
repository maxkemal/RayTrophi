# Player kamera desteği ve çoklu kamera değerlendirmesi

> **Durum:** AKTİF — 2026-12-04: değerlendirme bitti (donanım yok, önce ölç). Saha paketi için görüntüsüz oturum raporu yazıldı (yalnız Python, C++ derlemesi gerekmez); test eden kişilerin dönüşü bekleniyor.

İlgili: [PLAYER_PERCEPTION_BRIDGE.md](PLAYER_PERCEPTION_BRIDGE.md), [PLAYER_BODY_ROOM_MAPPING.md](PLAYER_BODY_ROOM_MAPPING.md), [PLAYER_BODY_PROXY.md](PLAYER_BODY_PROXY.md), [PLAYER_ANDROID_PORT.md](PLAYER_ANDROID_PORT.md).

## 1. Bugünkü yığın (kod okumasıyla doğrulandı)

- **Yakalama:** Ayrı bir Python sürecinde OpenCV `cv2.VideoCapture` kullanılıyor (`tools/perception_bridge/bridge.py:232-248`). Operatör işçisi Media Foundation altyapısını (`CAP_MSMF`) zorluyor (`operator_camera.py:235,256`).
- **Poz:** MediaPipe Tasks Pose Landmarker kullanılıyor: VIDEO modu, `num_poses` 1–10 (`bridge.py:250-254`).
- **Sabit sürümler:** `requirements.txt` içinde mediapipe 0.10.35, opencv-contrib 4.14.0.94, numpy 2.2.6 ve Python 3.10 sabit. Lisanslar Apache-2.0 / BSD, yani ticari kullanıma uygun.
- **Süreç:** Player sidecar'ı `CreateProcessW` ile başlatıyor (`src/Core/PlayerCamera.cpp:310-359`). Kameralar Media Foundation ile listeleniyor (`PlayerCamera.cpp:77-140`).
- **Veri yolu:**
  - Pozlar `\\.\pipe\RayTrophiPlayer` pipe'ından `input.set_body_poses` / `input.clear_body_poses` çağrılarıyla gidiyor.
  - Video ve sentetik derinlik kartı paylaşılan bellekten gidiyor: `Local\RayTrophiVideoCard.v1` ve `Local\RayTrophiDepthCard.v1`.
- **Tüketiciler:** `BodyProxy`, `BodyProxyJoltMirror` ve `RtIpcBodyPose`.
- **Takip:**
  - Eklem başına 3B One-Euro süzgeci var.
  - `PersonTracker` kimlikleri hız tahminli global eşleştirmeyle buluyor: azami hız 2,5 m/s, azami boşluk 0,5 s.
- **Derinlik:** Gerçek bir ölçüm yok.
  - Zemindeki X/Z konumu, ayak bileği pikseline 4 köşeli zemin homografisi uygulanarak bulunuyor.
  - Ayak bileği görünmezse sırayla diz, sonra kalça kullanılıyor; boy sezgisine dayalı.
  - Kollar MediaPipe'ın metrik world landmark'larından, kalçaya göre yerleştiriliyor.
  - `--synthetic-depth` sabit bir ofset; ölçüm değil.
- **Çoklu kamera:** Hiç yok.
  - Aynı anda tek kamera çalışıyor: `--camera N` ya da `device_id`.
  - Tracker, kalibrasyon ve IPC tek görüşe göre yazılmış.
- **Android:** Kamera yolu yok.
  - `PlayerCamera` derlemeden hariç tutulmuş, yerine boş bir stub var.
  - Alt süreç başlatılamıyor; giriş yalnız dokunmatik.

## 2. Zayıf noktalar

1. **El derinliği:** Çocuk dururken bile bilek σ değeri yanlara ~30 cm, derinlikte ~58 cm (`PLAYER_BODY_PROXY.md`, tur 2). Balon ıskalama ya da yanlış patlatmanın ilk adayı bu.
2. **Zıplama:** Ayak yerden kesilince homografi yanlış X/Z verir.
3. **Kapanma ve kimlik:** Yakın duran ya da birbirinin önünden geçen çocuklarda kimlik sessizce yer değiştirebilir. ★ Bu **sessizce makul görünen** bir arıza; kimse bug diye raporlamaz. Monoküler zemin konumu karede 0,5–1 m sıçrayabiliyor.
4. **Kalibrasyon:**
   - Seçilen alan görüntünün yalnız %15'ini kaplıyor (uyarı eşiği %25).
   - Lens bozulması düzeltilmiyor.
   - Eğim (pitch/roll) elle giriliyor.
   - Kamera kayarsa ya da zoom değişirse kalibrasyon yeniden yapılmalı.
5. **Ölçülmeyenler:**
   - Kameradan ekrana gecikme ölçülmedi.
   - 10 kişide 30 Hz doğrulanmadı.
   - Ayna, adım ölçeği, 90° döndürme ve çözünürlük ölçekleme doğrulanmadı.
   - Arkadaşa giden paketin saha sonucu bekleniyor.

## 3. Çoklu kamera seçenekleri

Fiyatlar ve lisanslar araştırma ajanının kendi bilgisinden geliyor, web'de **doğrulanmadı**. Satın almadan önce kontrol et.

| Seçenek | Donanım (kaba) | Kazanç | Bedel |
|---|---|---|---|
| a) Tek RGB (bugün) | 0 | — | Derinlik belirsizliği ve kapanma sorunu sürer |
| **b0) Tepeden ikinci webcam + öndeki** | ~2–5 bin TL | Zemin konumu ve kimlik sağlamlaşır, kapanma sorunu azalır | Üçgenleme ve sıkı senkron gerekmez; rol ayrımı yeterli (tepe: konum ve kimlik, ön: kollar). **En iyi fiyat/fayda** |
| b) 2–3 RGB + üçgenleme | ~8–25 bin TL | Derinlik ve kapanma ciddi iyileşir | ChArUco kalibrasyonu gerekir; kamera kayarsa yeniden yapılır. Yazılım senkronunda ±16–33 ms → hızlı kolda ~16 cm hata. Kalıcı kurulum ister |
| c) Tek derinlik kamerası (Orbbec Femto Bolt, RealSense D455) | ~15–35 bin TL | Metre cinsinden gerçek derinlik | Cam tavanda güneş kızılötesini bozar. RealSense'in beden takibi yok (Nuitrack gibi ücretli SDK gerekir). Çocuk vücut modeli zayıf. Android'de pratik değil |
| d) 2 derinlik kamerası | ~30–70 bin TL | En iyisi | Kameralar kızılötesiyle birbirini bozar; donanım senkronu ve kalibrasyon gerekir |

- **İşlem maliyeti:** Kamera başına poz tahmini birkaç ms sürüyor; 2–3 kamera 30 fps'e sığar. Asıl risk USB: her kamera ayrı denetleyiciye bağlanmalı, uzun kablo için aktif uzatma gerekir.
- **Lisans tuzakları:**
  - YOLO-pose ve FreeMoCap AGPL.
  - EasyMocap ve SMPL ticari kullanıma kapalı.
  - OpenPose ücretli lisans istiyor.
  - Üçgenleme gerekirse OpenCV ile kendimiz DLT yazmak en temizi. Pose2Sim BSD-3, ona da bakılabilir.
- **Kameralar arası kimlik:** Epipolar mesafe matrisi + Macar eşleştirmesi + zamansal takip.

## 4. Karar ve sıra

1. **Donanım almadan:**
   - Lens bozulmasını düzelt.
   - Kalibrasyon alanını %25'in üstüne çıkar.
   - Kameradan ekrana gecikmeyi uçtan uca ölç.
2. **Ölç:** Sahadan ve `fake_children.py` ile şunları topla:
   - kaç çocukta kimlik karışıyor;
   - kapanma sırasında bilek güveni;
   - balon ıskalama ve yanlış patlatma oranı;
   - zıplama ve hızlı kol hareketindeki davranış;
   - kare başına poz süresi.
3. **Ölçüme göre seç:**
   - Sorun kapanma ya da kimlikse → b0 (tepeden ikinci webcam).
   - Sorun el derinliğiyse → önce süzgeç ayarı; yetmezse b (üçgenleme).
   - Derinlik kameraları en sona.
4. **Android tek kamerada kalsın.** Çoklu kamera yalnız AVM kurulumuna özel olsun; iki ayrı yol bakımı çıkmasın.
5. **Kural §1:** İkinci kamera kaynağı, rol ataması, kalibrasyon ve kimlik eşleştirmesi baştan IPC ve script tarafına da açılmalı.

## 5. Saha paketi hazırlığı (2026-12-04)

Çok kişili kayıtlı sahnemiz yok. Bu yüzden ölçümü test eden kişilerin oturumlarından
alıyoruz. Görüntü kaydı yok; çocuklar, kamusal alan.

**Yazılanlar (yalnız Python, `tools/perception_bridge`, testler 64/64):**
- `session_report.py`:
  - Her takip oturumu `<Player klasörü>/camera_sessions/session_YYYYMMDD_HHMMSS.json` dosyasını yazar.
  - Player klasörü bulunamazsa `%LOCALAPPDATA%/RayTrophi/camera_sessions` kullanılır.
  - Dosya 30 s'de bir ve kapanışta yeniden yazılır; çökme olsa da son 30 s kalır.
  - Yazma hatası takibi durdurmaz.
- Rapor yalnız sayı içerir:
  - mevcut sayaçlar ve süre yüzdelikleri;
  - `rejected_by_reason` (`no_legs` / `outside`), `anchor_tiers` (ayak bileği / diz / kalça), `people_histogram` (kare başına kişi sayısı);
  - `tracker`: `ids_minted`, `max_concurrent`, `short_tracks` (1 s'den kısa yaşayan kimlik);
  - `session`: kalibrasyon kapsaması, oda ölçüsü, mod, `processed_fps`.
- Konum, iskelet noktası, görüntü ve cihaz kimliği yazılmaz.
- `operator_camera.py` raporu Player'ın kendi takip yolunda açar. `bridge.py` için de `--session-report` bayrağı var.
- Test eden kişi talimatı: `hidden_pictures_oval_toys.TEST.md` (sahne klasörü, yerel). Paketleyici bunu kökte `KAMERA_TESTI.md` olarak koyar. İçinde v2 adlı köşeler, %30 kapsama hedefi, 6 senaryo (tek çocuk → zıplama → 2 ayrı → 2 yer değiştiren → 3–4 kalabalık → kenarlar) ve geri gönderilecekler var.
- ★ Eski ZIP'teki `KAMERA_TESTI.md` 2026-11-22 tarihliydi ve v1 kalibrasyonunu (köşe sırası, elle yaw) anlatıyordu. Yeni paketlemede değişir.

**Dönen raporu okuma (sırayla):**
1. `session.calibration.coverage` < 0,30 ise önce kalibrasyonu düzelt. Diğer sayılar bu olmadan anlamsız.
2. `processed_fps` istenenden düşükse ve `over_budget_frames` yüksekse makine yetişmiyor. Kimlik sayıları bu durumda da bozulur.
3. `rejected_by_reason.no_legs` oranı yüksekse ayaklar kadrajda değil; kamera yerleşimi sorunu. `outside` yüksekse çocuklar alan dışına çıkıyor.
4. `anchor_tiers` içinde diz/kalça payı yüksekse zemin konumu boy tahminine dayanıyor; derinlik zayıf.
5. **Kimlik:** `ids_minted − max_concurrent` dakikaya bölünür, `short_tracks` ile birlikte okunur.
   - Tek çocuk senaryosunda ideal değer `ids_minted` ≈ 1.
   - Yer değiştirme senaryosunda bu sayının sıçraması kapanma ya da kimlik sorununun ölçüsüdür; tepeden ikinci kamera kararı buna bağlı.
   - ★ Uyarı: kimlik **takası** (iki çocuğun kimliğinin yer değiştirmesi) yeni kimlik doğurmaz, bu sayaçta görünmez. Onu ancak test eden kişinin "balon başka çocuğa geçti" notu yakalar.

**Ölçülmeyen:** kameradan ekrana gecikme. Bunun için Player'a C++ dokunuşu gerekir; sonraki parti.
