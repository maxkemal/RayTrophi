# Player beden takibi — oda ↔ sahne eşlemesi

> **Durum:** AKTİF — 2026-11-30: v2 + kamera döndürme derlendi, yerel canlı kabul PASS, paket arkadaşa gitti; saha sonucu bekleniyor.

## Devir notu (2026-11-30)

- **Durum:** her şey derlendi. Yerel canlı ölçüm (Windows, iVCam 640×480, 4 × 3 m kalibrasyon):
  30 s'de 5 balon beden kontrolüyle patladı, `outside` 0, `rejected` 0, derinlik 2,2 m aralıkta
  izlendi, ileri-geri ve sağ-sol yönler ekranda doğru (kullanıcı gözüyle). Kalibrasyon kapsaması
  %15 (uyarı eşiği %25) — sorun çıkmadı ama uzak taraf titrek olabilir.
- **Doğrulanmadı:** ayna modu, adım ölçeği, 90° döndürme, aynı oranlı çözünürlük ölçeklemesi
  (`NEXT_BUILD_CHECKS.md` "Ek parti" 6, 8, 11, 12). Şeritli önizlemede sürükleme (10) yeni
  derlemede denenmedi.
- **Dağıtım:** `dist/RayTrophiPlayer.zip` 2026-11-30 00:08 derlemesiyle (exe SHA eşit), tek sahne
  `hidden-pictures/hidden_pictures_oval_toys.rtp`, paket kopyasında `body_controls = true`
  (`hidden_pictures_oval_toys.distribution.json`, yerel, git dışı), FSR DLL zorunlu, algı
  sürümleri `requirements.txt`'te kesin pinli ve paketleyicide denetleniyor. Arkadaş testi
  birkaç gün içinde.
- **Sıradaki:** arkadaşın sonuçları; sonra "Kalan iş" listesi. Teşhis araçları: IPC
  `player.operator status` (`room_placement`, `play_area`, `calibration_summary`, kamera
  `people/rejected/outside`), `input.body_poses`, `paint.wet_demo status` (`spawn_now`,
  `body_interaction.taps`).
- **Bu partinin kökü olan hatalar** (tekrar görülürse önce bunlar): `bridge.run()` int dönüşü
  worker'da sözlük sanılıp asıl hatayı gizledi (`'int' object is not subscriptable`); MediaPipe
  maske şekli 0.10.x içinde (h,w) → (h,w,1) değişti, test 2B sahte maske kullandığı için
  yakalamadı; FSR çalışma anında yüklendiği için paketleyici onu sessizce atlıyordu.

## Neden

2026-11-29 canlı denemede (arkadaşa giden Player + yerel test) beden takibi çalıştığı halde balon
patlatılamadı. Ölçülenler:

- Kalibrasyon köşeleri yalnız "1-2-3-4" idi; hangi köşenin ön/sağ olduğunu tıklama sırası belirliyordu.
  Operatör iki kez X eksenini derinliğe koydu → kameraya yürüyünce oyunda yana kayma.
- Oda koordinatı (ilk köşe = 0,0) doğrudan sahnenin dünya koordinatı sayılıyordu; balonlar
  −3…+3 m'de, oyuncu +X/+Z çeyreğinde.
- Kalibrasyon karesi görüntü yüksekliğinin %11'i → karenin dışında homografi tahmini, derinlik
  −4,9 m'ye sıçradı.
- "Ayna" yalnız önizlemeyi çeviriyordu; oyun yayın kamerası gibi (sağa adım = ekranda sağ).
- Balonlar 1,9–2,0 m'de ve 6 × 6 m'ye dağılmıştı; oyuncunun alanı ~1,3 × 0,6 m, eli ≤ 1,72 m.
- Beden kontrolü (`body_controls`) kapalıyken takip "etkin" görünüyordu; hiçbir uyarı yoktu.

## Model

**Oda çerçevesi (kalibrasyon belgesi v2, kamera uzayında):** köşeler adlı — `front_left`,
`front_right`, `back_right`, `back_left` ("ön" = kameraya yakın kenar, sol/sağ = kamera
görüntüsünün solu/sağı, aynasız). X = soldan sağa (0…genişlik), Z = arkadan öne (0…derinlik),
Y yukarı. Bu sağ elli bir çerçeve: kamera sağı × yukarı = kameraya doğru = +Z.
Ayna açıkken önizlemede görünen "sol" kameranın sağıdır; panel kaydederken adları çevirir,
belge her zaman kamera uzayındadır. Ayna böylece kalibrasyonu geçersiz kılmaz.

**Uzuvlar:** MediaPipe dünya noktaları kamera çerçevesinde. Yön açısı (yaw) artık elle girilmez:
homografinin ayak noktasındaki türevinden "kamera sağı" ve "kameradan uzağa" yönlerinin oda
karşılığı çıkarılır ve uzuv ofsetleri bu iki eksene yazılır. Eğim/yatış (pitch/roll) gelişmiş
ayar olarak kalır.

**Alan sınırı:** ayak noktası dikdörtgen + 0,5 m payın dışındaysa poz üretilmez; worker bunu
`outside` olarak sayar (bacak görünmemesi `no_legs`).

**Sahneye yerleşim (`player.operator calibration.placement`, proje başına):**
- `mode: auto` (varsayılan): oda merkezi sahne kamerasının baktığı zemin noktasına, odanın ön
  kenarı sahne kamerasına bakacak şekilde döner. (Yayın modeli: sahne kamerası = web kamerası.)
- `mode: manual`: `center [x,z]` + `yaw_degrees`.
- `step_scale` 1…2 (varsayılan 1): yalnız ayak konumu merkezden ölçeklenir, uzuvlar gerçek boy.
- Ayna (`camera.mirror`): oda X'i merkez etrafında yansır, kamera kesiti yatay çevrilir,
  önizleme çevrilir — üçü tek ayar.

**Oyun alanı:** yerleşimin sonucu olan sahne dikdörtgeni (`Input::bodyPlayArea()`), takip
çalışırken yayımlanır. Balon modülü beden kontrolü açıkken balonları bu alanın içinde ve
`body_reach_height`'e göre ulaşılabilir yükseklikte doğurur.

## Kamera döndürme ve çözünürlük (2026-11-30)

- `camera.rotation` 0/90/180/270 (saat yönünde, görüntüyü dik yapan açı). Worker her kareyi
  işlemeden önce döndürür (`video_card.upright`); kalibrasyon, önizleme ve takip dik boyutu
  kullanır. Döndürme ya da kamera değişirse kalibrasyon düşer.
- Önizleme 640×360 içinde oran korunarak ortalanır (`operator_camera.preview_rect`, panelde
  `previewRect` — ikisi de yarımı yukarı yuvarlar; farklı yuvarlama yarım piksel kayma verir).
- Aynı oranlı yeni çekim modu kayıtlı köşeleri ölçekler (`rescaleCalibration`); farklı oran
  kalibrasyonu düşürür (sürücüler kırpar/kenar ekler, tahmin edilmez).

## Kalan iş (bu partide yok)

- Oyun alanını `game_design` içinde Studio'dan yazılabilir yapmak (şimdi kamera + elle yerleşim).
- Eğimin homografiden + varsayılan odak uzaklığından otomatik hesabı.
- Operatör görünümünde oyun alanı çerçevesi ve ayak işaretinin sahne içinde çizimi.
- Takip açıkken sahne kamerasının başlangıç pozuna kilitlenmesi (`force_home`) kararı.
