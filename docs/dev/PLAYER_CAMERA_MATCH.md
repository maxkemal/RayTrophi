# Sahne kamerası = gerçek kamera (kamera eşleme) + kalibrasyon kontrolü

> **Durum:** AKTİF — 2026-12-01: yazıldı, `/Zs` Studio+Player PASS, DERLENMEDİ. Gerçek kurulumda (AVM/hedef salon) test edilecek; geliştirici salonundaki iVCam denemesi referans DEĞİL (kalibrasyon tutarsızdı, aşağıda).

## Devir notu (2026-12-01)

- Yazıldı: zeminden kamera pozu + odak tahmini (genel motor), operatörde eşleme/geri yükleme,
  kalibrasyon kalite kontrolü ve kurulum rehberi (panel, iki dil), kart ışığında parlaklık eşleme.
- Doğrulandı: yalnız matematik — `scripts/test/check_floor_camera_pose.py` sentetik kamerayı
  (1,4 m, 48°, −19,3° eğim) birebir geri buluyor. C++ aynı formülleri kullanıyor.
- Doğrulanmadı: hiçbir canlı adım. Kontrol listesi `NEXT_BUILD_CHECKS.md` başında.

## Neden

Kamera kartı gerçek kameranın açısından çekilmiş bir fotoğraf. Sahne kamerası başka bir
yükseklik/eğim/görüş açısından bakarsa ayaklar zemine oturmaz, çocuk balonlara göre yanlış
boyda görünür, "yapıştırma" hissi artar. Otomatik oda yerleşimi yalnız odanın merkezini ve
yönünü sahne kamerasına hizalıyordu; yükseklik, eğim ve görüş açısı eşlenmiyordu.

İlk canlı denemenin kalibrasyonu (`player_floor_calibration.json`, 4 × 3 m) hesaplanınca kamera
**6–8 m yükseklikte** çıktı ve derinlik çözünürlüğü **5–6,5 cm/piksel**: girilen ölçü işaretlenen
köşelerle uyuşmuyordu ve dikdörtgen görüntünün altına sıkışmıştı (%14). Ölçülen bilek derinlik
titremesi (σ 58 cm) bununla tutarlı. Bu yüzden eşlemeyle birlikte **ölçülebilir bir kalibrasyon
kontrolü** geldi: kurulumu yapan kişi sorunu kalibrasyon anında görmeli, oyun sırasında değil.

## Model

**Poz (`include/Core/FloorCameraPose.h`, `src/Core/FloorCameraPose.cpp`):** 4 metrik zemin
noktası → homografi H = K[r1 r2 t] (ana nokta = görüntü merkezi, kare piksel). Odak, r1 ⟂ r2 ve
|r1| = |r2| kısıtlarından (paydası büyük olan ağırlıklı); ya da operatörün girdiği dikey görüş
açısından. t.z > 0 işareti seçer. Çıktı oda çerçevesinde (x sağ, y yukarı, z öne): konum,
ileri, yukarı, yükseklik, eğim, yatış, dikey FOV; ayrıca arka/ön kenarda **cm/piksel**.

**Sorun kodları (`floorCalibrationIssues`):** `coverage_low` (< %30), `depth_coarse` (arkada
> 3 cm/px), `pose_unknown`, `camera_height_implausible` (0,4–3,5 m dışı: ölçü/köşe uyuşmuyor),
`fov_implausible` (tahmin 25–100° dışı), `camera_tilted_sideways` (> 8° yatış). Panel bunları
eyleme dönük cümleye çevirir.

**Eşleme (`include/Core/PlayerCameraMatch.h`):** takip başlarken (ve açıkken) poz, oda
yerleşimiyle (merkez, yaw, ayna, `step_scale`) sahneye taşınır; sahne kamerasına konum, bakış,
yukarı ve dikey FOV yazılır, sınırlı kameranın "ev" pozu yeniden yakalanır. Oyunun kendi kamerası
saklanır; takip durunca, eşleme kapatılınca geri gelir; oyun değişirse anlık görüntü atılır (başka
sahneye geri yüklenmez). Eşliyken **otomatik oda yerleşimi oyunun kamerasını izlemeye devam eder**
(eşlenmiş kamerayı izleseydi kendini kovalardı). Ayna: konum ve yönler aynalanır, kart zaten
çevrilmiş — görüntü gerçek görüntünün aynası olur.

**Kart ışığı:** prob alanından renk tonu + **parlaklık oranı** (göğüsteki ortam ışığı / alanın
ortalaması, karekök, 0,55–1,35); güç operatör ayarı `card_light` (varsayılan 0,6, kaydedilir,
`input.body_proxy_config card_ambient_tint`'e uygulanır).

## Yüzey

- IPC `player.operator`: `calibration.camera_match {enabled?, vfov_degrees? 0|20..110}`,
  `appearance.card_light {value 0..1}`; `status` → `camera_match {enabled, vfov_degrees, active,
  coverage, error, estimate{…}, issues[]}`, `card_light`.
- Panel (Kamera sekmesi): "Kamera kurulum rehberi" (açılır), kalibrasyondan sonra "Kalibrasyon
  kontrolü" (tahmini yükseklik/eğim/FOV, derinlik hassasiyeti, uyarılar), "Sahne kamerası =
  gerçek kamera", "Lens görüş açısı (dikey)", "Kamera kartına sahne ışığı". TR + EN.
- Çevrimdışı: `scripts/test/check_floor_camera_pose.py [kalibrasyon.json]`.

## Bilinen sınırlar / açık

- Odak tahmini tek homografiden: dar dikdörtgende kararsız → panel FOV girişi önerir.
- Lens bozulması (geniş açı) modellenmiyor.
- Gerçek kameranın en-boy oranı (4:3) ile render (16:9) farklı: dikey FOV eşlenir, yatayda
  sahne daha geniş görünür (kart perspektifi doğru kalır).
- `step_scale` > 1 iken kamera da ölçeklenen konuma gider; perspektif ayaklar için tutarlı,
  uzuvlar gerçek boyda kaldığından hafif uyumsuzluk beklenir.
- Kart hâlâ ışıksız katman: balon/diğer çocuk gölgesi kartın üstüne düşmez.
