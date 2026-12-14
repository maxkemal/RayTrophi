# Son Sinyal • Yönetim halkası • 12 Aralık 2026

Yerel sahne `RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal.rtp`.
Önceki RTP, BIN ve SHARED aynı dizindeki `.pre_ops_20261212/` altında.
Sahne ve yerel üreticiler Git dışında. Ana sahne ve VFX kopyası 239 kural ve
34 boya yüzeyi içerir. Eski sürümler `scorched_steel` profilini tanımaz.
Yeni x64 Release Player kullanın. Bu değişiklik öncesindeki iki RTP
`.pre_armor_contact_20261212/` altında. BIN ve SHARED değişmedi.

## Bölüm

Yeni alanın brüt tabanı 538,44 m². Duvarlar ve ekipman bu ölçüye dahil.
Transferin kuzey kapısı ile deponun doğu kapısı aynı halkaya bağlanır.
Boruların altındaki kuzey galerisi soğutma ve yönetim arasında kestirmedir.
Başlangıç, kart, kayıt kodu ve Röle 07 korunur. Bağlantıdan sonra ilk mesaj
ana vericinin kapalı kalmasını ister. Son vardiya, yük katında mahsur kalmıştır.

| Hedef | Eylem | Beklenen |
|---|---|---|
| 01 Soğutma | J, L | Basınç iner, pompalar devreye girer ve ışık artar |
| 02 Kayıt kasası | K | Son vardiya mesajı ve yönetim hedefi görünür |
| 03 Yönetim | J, K | Ana dalga göstergesi söner, yedek hat aydınlanır |
| 04 Yük katı | L | Kurtarma çağrısı onaylanır ve bölüm biter |

Oyun kolunda J sol, K sağ, L aşağı yön tuşudur. Yanlış sıra olumsuz ses
verir. İlerleme için konsola yaklaşmak ve o hedefin etkin olması gerekir.
Kayıt mesajı metinle iletilir. Yeni seslendirme yoktur.

## Darbe boyası

Python bağlamasındaki `paint.impact_prepare` ve `paint.impact`, aynı adlı IPC
çağrıları ve oyun kuralı aynı serviste birleşir. Hazırlıkta özel materyal,
tek düz mesh, çakışmasız UV0 ve 32–1024 çözünürlük gerekir. İki nöbetçinin
koyu metal, turuncu, ikaz ve mavi yüzeyleri ayrı atlas kullanır. Lens, kablo ve
diğer küçük detaylar boya hedefi değildir. Mevcut 16 çevre yüzeyi korunur.
Yeni mimari için ilave darbe atlası ayrılmadı.

İskeletli nesnede material_id verilmezse hazırlanmış yüzeyler arasında seçim
yapılır. Birden fazla katı yüzeyde material_id zorunludur. İsteğe bağlı
`projection_depth` 0–2 metre aralığında, varsayılan 0. Kutu çarpışmasından
içeri doğru yüzey normalinin tersinde iki yönden de kesişim aranır. Bulunmazsa
`max(radius, projection_depth)` içindeki en yakın üçgen kullanılır. Temas noktası üçgen ağırlıklarıyla
bağlama pozuna taşınır. Bu yöntem özellikle eğik temaslarda yaklaşık sonuç
verir. Eşleşme yoksa `impact_paint_pose_miss`, aralık dışı değerlerde
`impact_paint_invalid_stamp` döner. GPU boyası kapalıysa iz oluşmaz.
Sağlık ve kıvılcım ayrı kurallardır. Uzuv kopması eklenmedi.

## Robot teması ve izli atış

Oyuncunun fizik isabetinden sonra atış yönünde 90 cm içinde hareketli yüzey
aranır. Bulunursa `character.hit` bu noktanın dünya konumunu, normalini ve
gözden mesafesini taşır. Bulunamazsa fizik teması korunur. Olay konumuyla
üretilen VFX katmanları üç köşenin ağırlıklarını saklar. Gecikme sırasında
da hareketi izlerler. Ofset dünya eksenlerindedir, alev yukarı doğru çıkar.
Mesh veya geometri kaybolursa bağlı efekt sonlanır. `game.effects` status
yanıtında `vfx.active[].attached_to` bağlı nesneyi, serbest efektte boş dizeyi
verir. Aynı kurallar Python ve IPC üzerinden `game.post_event` için de geçerlidir.

`paint.impact_prepare` ile seçilebilen `scorched_steel` profili isli dış bölge,
metal kenar ve dar bir çukur üretir. Tanımsız profil `impact_paint_invalid_profile`
döndürür. Sekiz zırh atlasında normal iz yarıçapı 12,8 cm, kapanışta 24,5 cm.
İs temas anında boyanır ve alev söndüğünde kalır.

Her aktörün dördüncü atışındaki görsel iz 84 m/s hızda 92 ms sürer.
Aynı olay grubunda isabet varsa oyuncu için 22, nöbetçi için 12 ek kıvılcım
ve kısa bir duman katmanı oluşur. Iska ek efekt üretmez. İz namlu ekseninde
kısa bir parçacık dizisidir ve çarpma mesafesine göre kesilmez. Hasar ve
temas efektleri fizik isabetiyle hemen işlenir.

## Doğrulama

- Depo kökünde `python -B scripts/test/test_son_sinyal_sector.py` geçti.
  10 cm ızgarada 0,24 / 1,05 / 1,65 m kesitlerinin birleşimi ve 30 cm
  yarıçapla her giriş ayrı kapatılarak dört konsola ulaşım sınandı.
  Bu test Jolt yürüyüşü ve dinamik engelleri kapsamaz.
- Sekiz zırh atlasında iç piksel çakışması bulunmadı. Eklenen 41 gömülü
  görüntü açıldı. Kemikler, klipler, fizik gövdeleri, ses ve NPC bileşenleri
  yedekle aynı. Çalışma anındaki GPU bellek tüketimi ve kare süresi ölçülmedi.
- Yeniden üretmek için yerel sahne dizininde Python, NumPy, OpenCV, Pillow,
  Arial Bold ve xatlas 0.0.11 ile
  `python -B author_ops.py .pre_ops_20261212/Son_Sinyal.rtp yeni/Son_Sinyal.rtp`.
  Üç dosyayı birlikte kullanın. Android tarafında aynı gömülü malzemeler
  kullanılır. Tablet performansı ve GPU boyası henüz sınanmadı.

## Canlı kabul

1. Player ve Studio x64 Release derleyin. Bu değişiklikler artımlıdır.
   Önceki fizik çalışmasının Studio için tam derleme gereksinimi saklıdır.
2. Yeni Player ile sahneyi açın. Günlükte boya hazırlama hatası olmadığını
   doğrulayın. Her iki R-07 üzerinde hareket sırasında izlerin aynı zırh
   parçasında kalmasını, diğer robota taşmamasını ve kapanış pozunu kontrol edin.
3. Ayrı bir yeni Player turunda depo kökünden
   `python -B scripts/test/test_station_impacts_ipc.py --run` çalıştırın.
   İki robotun boya kapsamı artmalı, bağlı alev 12 cm üzerinde hareket
   etmeli ve sentetik izli temas sayacı robot başına bir kez artmalı.
   Test oyun durumunu değiştirir. Sahneyi tekrar açıp gerçek seri atışta
   dördüncü isabeti, ıskayı ve namlu izini gözle kontrol edin.
4. Duvar ve sandık boyasını kontrol edin. İki yönden de halkayı geçin.
   Röleden önce konsolları, yanlış tuşları, duraklama ve yeniden doğmayı sınayın.
   Son çağrıdan önce kazanma ekranı gelmemeli. Yeniden başlatınca hedefleri,
   lambaları ve dalga göstergesini kontrol edin.
5. Studio Playtest ve kaydet/aç denemesini kopyada yapın. İki gövde Kinematic
   kalmalı. Player ve Studio'da süre, VRAM ve isabet anındaki kare süresini
   aynı donanımda önceki sahneyle karşılaştırın.
