# Son Sinyal canlı testleri • 12 Aralık 2026

## 18.33.52 Player • sahne, ses ve geçici efektler

**Buradan devam edin.** `RayTrophiStudio/assets/scenes/son_sinyal/` altında
`Son_Sinyal.rtp` ile `Son_Sinyal_VFX.rtp` eşleşiyor. Eski Studio oturumundan üzerine
kaydetmeyin. Güncel RTP'yi diskten açın. `.bin`, `.shared` ve `assets/audio/station_fx/`
birlikte korunmalı. `.pre_audiofx_20261212` yalnız ses ve iz çalışmasından önceki
RTP dosyalarını içerir. `install_station_fx.py` eski tabandan ara sahne üretir.
Yeni harita veya fizik düzenlemelerini karşılaştırmadan ana dosyanın yerine koymayın.

- Player IPC ile 236/256 kural ve 34 boya yüzeyi görüldü. 32 kırılabilir aydınlatma
  devresinde cam ve ark sesleri bağlı. İki robotta isabet yanması ve üçüncü isabette
  hücre patlaması, kablolarda kıvılcım, vanada buhar ve yükleme alanında toz var.
- Oyuncu için `character.shot_fx` ve iki robot için `npc.fired` olayları IPC ile
  ayrı ayrı dört kez gönderildi. Her kaynakta kısa parlama ve duman görüldü.
  İz kuralının tetiklenme sayısı 0, 0, 0, 1 oldu. Efektler bitince `gpu_bytes=0`.
  Bu ölçüm gerçek oynanışta görsel hizalamayı veya toplam GPU maliyetini doğrulamıyor.
- `author_station_feedback.py` altı tek seferlik ses, `author_station_ambience.py`
  dört ortam döngüsü üretir. Player ses aygıtı hazırdı. Pompa, röle, arşiv ve yükleme
  kaynakları ses kanallarında görüldü. İşitsel denge henüz değerlendirilmedi.
- Çevrimdışı iki kontrol geçti. `python -B scripts/test/test_station_feedback.py`
  ve `python -B scripts/test/test_transient_vfx_scene.py` ile tekrarlanabilir.

### Sonraki oturum

1. Studio 18.39.50 çıktısı diskte var. Açılış ve Playtest doğrulanmadı. Yeni ses ve iz
   katmanı için C++ değişmedi. Önce güncel sahneyi yeniden açıp 34 yüzeyi ve 236 kuralı
   kontrol edin. Kaydetme ve yeniden açma testini ayrı kopyada yapın.
2. İz şu anda kısa, yönlü bir parçacık şeridi. Yakın duvarda isabet noktasında
   kesilmiyor. Önce oyuncu ve robotlarda hizalamayı ve sesleri oyun içinde kontrol
   edin. Sonra isabet konumunda biten iz için ortak olay verisini değerlendirin.
   Yoğun efekt altında 12 eşzamanlı geçici efekt sınırını ve kare süresini ölçün.
3. `python -B scripts/test/test_station_impacts_ipc.py --run` yalnız ayrı ve yeni
   Player oturumunda çalıştırılmalı. Lambaları söndürür ve robotlara hasar verir.
   Üretim sahnesindeki `other=player` filtresini koruyun. Bu tam test son sürümde bekliyor.
4. R-07 aşırı dönüşü ve bölgesel uzuv tepkisi fizik ajanında açık. Sahne çalışmasıyla
   aynı RTP'ye eşzamanlı yazmayın. Aşağıdaki fizik notları geçerli.

## Son kullanıcı kontrolü • aşırı dönüş açık

Kullanıcı oyun içi isabetten sonra robotların devrildiğini ve bazen ters döndüğünü gördü.
Önceki PASS yalnızca devrilmenin gerçekleştiğini ve kapanış pozunun korunduğunu gösteriyor.
Sağlık olayıyla çalışan test 45° üzerindeki her eğimi kabul ediyor. Bu yüzden 180° de
geçebilir. Oyun içindeki aşırı dönüşün nedeni henüz ölçülmedi.
[Sonraki oturumun görevleri](PHYSICAL_ANIMATION.md) aşırı dönüşü, isabet noktasına göre
kol tepkisini, parça hasarını ve kopmayı kapsıyor.

## 16.10.59 Player • ikinci tur

**PASS** İki R-07'nin kapanış klibi son karede kaldı. Eski Player'da yaklaşık 0,48 olan son geçişteki en büyük yerel matris farkı batıda 0,00266, doğuda 0,00258 oldu. Son karede sonraki değişim sıfır. Fiziksel profil açıkken ragdoll sırasında ölüm olayını ayrıca sınadım. Profil `defeated=true` oldu, yeni darbeyi reddetti, diğer robot devriyesini sürdürdü.

**Gövde devrilmesi ilk koşuda FAIL, sahne düzeltmesi sonrası PASS.** Önce iki farklı devriye anında gövdeler 0…0,45° eğimde kaldı. Hareketli robotlarda merkezden verilen tek itki yerine iki zıt itkiyle dönüş sağlandı. Geçici kopyada dört devriye anında sekiz ölçüm de 45° eşiğini geçti. Son Sinyal RTP'sinde yalnız iki `-topple` kuralı değişti. Sahne üreticisi ve ölüm testi güncellendi. Asıl sahne yeniden açılınca iki robot da 90° ölçüldü ve sonraki okumada konumlarını korudu. Ölüm, sağlık olayı üzerinden tetiklendi.

**Wiezzorek PASS** Hem iniş platformlu hem boşluklu parkurda 1,22…1,23 s sendeleme, 1,84 s denge, 3,69 s düşüş, 4,00…4,14 s ragdoll. Yürüyüş saati durdu, destek yokken kalkmadı. Ayrı düz zemin deneylerinde 1,33 s toparlanma ve 2,09 s iki ayakla denge ölçüldü. Yürüyüş yeniden başladı. İki zıt yönde kol motorları devreye girip serbest kaldı. Bu ölçüm ellerin zemine temasını veya görsel doğallığı doğrulamaz.

Studio 15.06 yalnızca geçici parkur üretiminde kullanıldı. Yeni Studio'nun kırılma sonrası geri sarma ve kayıt kontrolleri bekliyor. Önceki ölçümler aşağıdadır.

## Takip testi • Wiezzorek

**R-07 kullanıcı bildirimi doğrulandı • 15.18 Player FAIL.** Ayrı test oturumunda sağlık olayı ile kapanış tetiklendi. Her iki klibin saati 1,20 s'de kaldı. Kafa, gövde ve şasi eklemleri ebeveyne göre ölçüldü. Son kareye geçerken en büyük matris elemanı değişimi batıda 0,4802324 (0,9685 → 1,20 s), doğuda 0,4802022 (0,9674 → 1,20 s) oldu. Ardından iki poz da sabit kaldı. Ölçüm ani sıçramayı doğruluyor. Bu değerler metre veya derece değildir. [İkinci tur kodunun canlı kabulü](PHYSICAL_ANIMATION.md) yeni derlemeyi bekliyor.

Studio'da `wiezzorek.fbx` dosyasındaki 79 kemikli karakteri ve 1,417 saniyelik yürüyüşü geçici sahneye aktardım. Kök hareketi çevrim başına 1,655 m. Studio zaman çizelgesi ilerlemediği için aşağıdaki ölçümler Player IPC'den alındı. Görsel değerlendirme yapılmadı.

- **PASS** Düz zeminde ayak desteği ölçüldü. İlk 27 cm engelde ayak yükseldi, sendeleme olmadı. Engel konumu, yüksekliği ve taban payı birlikte değiştiği için tek bir neden çıkarılamaz.
- **PASS** z=2,38 m konumundaki 20 cm engelde 13 cm taban payıyla sol üst bacak yaklaşık 7° tepki verdi. 1,39 s sendeleme, 1,95 s denge. Hız eşiğini 2,8'den 0,5 m/s'ye indirmek tek başına düşüş başlatmadı.
- **PASS** Platform z=4,2 m'de bitince iki ayak da desteği kaybetti. 3,83 s düşüş, 4,08 s ragdoll, 5,08 s toparlanma, 5,84 s dengede. İkinci platform z=6 m'den itibaren mevcutken 7. saniyede destek geri geldi. Ölçümde darbe veya düşüş komutu kullanılmadı.
- **FAIL** İkinci platform olmayan koşuda z=4,6 m ışını boş döndü. İzole düşüş düzlemi y=−0,6 m iken 5,81 s'de destek sıfır olduğu halde karakter yürüyüşe döndü. Kök ilerlemeyi sürdürdü. `PhysicalFall.cpp` içindeki `canStand` boşluğu denetliyor, altındaki taşıyıcı yüzeyi doğrulamıyor. Kalkıştan önce gerçek destek ve düşüş sırasında kök hareketinin sahipliği incelenmeli.

Yeni test için boş, ayrı Studio oturumunda aşağıdaki ilk komutu çalıştırın. Üretilen RTP'yi ayrı Player'da açıp ikinci komutu çalıştırın. İniş platformunu kaldırmak için farklı boş bir dizinde iki komuta da `--void` ekleyin. Yeni betik iki parkurda da boşlukta kalkışı reddetmeli ve ayrı düz zemin koşusunda destekli toparlanmayı doğrulamalı.

```powershell
python -B scripts/test/rt_probe_mixamo_trip.py docs/dev/.captures/wiezzorek_1212_trip.rtp --prepare "E:\3d model_arsiv\characters\mixamo_arsiv\wiezzorek\wiezzorek.fbx"
python -B scripts/test/rt_probe_mixamo_trip.py docs/dev/.captures/wiezzorek_1212_trip.rtp
```

## İlk test oturumu

Kullanıcının x64 Release Player 15.18.27 ve Studio 15.06.21 derlemeleri, harici `scripts/test/rt_ipc.py` istemcisiyle sınandı. Studio işlemleri geçici kopyalarda yapıldı. Asıl RTP, BIN ve SHARED dosyalarının SHA-256 değerleri test öncesiyle aynı.

## Kayıtta veri kaybı riski • FAIL

Orijinal RTP'deki iki nöbetçi de `Kinematic` ve kırılabilir. Studio kopyayı açar açmaz, simülasyon ve elle ayar öncesinde batı gövdesi `static` döndü. Kaydedilen kopyada iki gövde de `Static` oldu. İkinci kopyada yalnızca doğu robotunun `fracture` alanını kaldırınca batı `static`, doğu `kinematic` açıldı.

İlk incelenecek yer `scene_data.h` içinde `resetFractureToIntact()` (2065–2077). Kod tüm kırılabilir gövdeleri statik yapıyor. Kare sıfır ve geri sarma bu yolu çağırıyor. Düzeltmenin kabulü için açılış, geri sarma ve kaydet/aç sonrasında iki gövdenin de özgün hareket tipini koruduğunu doğrulayın. O zamana kadar Studio'da kopyayla çalışın.

## Player ve NavGrid

- **PASS** Konsol kapalı, kontrolcü etkin. Elle bake öncesinde revizyon 1, 125 × 82, hücre 0,25 m, 1515 açık ve 8735 kapalı hücre. Önceki 1405'e göre 110 hücre kazanıldı. Durum yanıtında bake süresi yoktu.
- **PASS** X/Z örneklerinde (1,8 / −9), (−1 / −6,7), (14 / 3,8) ve iki robotun altı y≈0 düzeyinde açık. (0,9 / −7,55) kutusu engelli. `check_recovery.py --colliders` geçti.
- **PASS doğu** 31 saniye ve 122 örnekte model konumu x 12,920…15,436 ve z 2,722…4,783. Sıra tekrar tekrar 1→2→3→0. Başlangıç noktasındaki oyuncuyu algılamadı.
- **FAIL batı** Aynı koşuda x −0,963…1,249 ve z −6,833…−6,483. Sıra 3→0→2→3→1. Yeniden yükleyince aynı gridde 32 saniyede yalnız dikey kolu gezdi. İkinci koşuda tahmini ayak merkezi x 1,698…1,820 ve z −9,406…−7,016. Bazen 2→3 yalnız 0,1 s sürdü. Dönüş noktasını geçici (2,2 / −6,375) yapmak da çözmedi. Eski noktalar geri yüklendi.
- **Kısmi** Batının iki kolu ayrı ayrı rota buluyor. Doğu → oyuncu (24,35 / 3,1) üç nokta döndürüyor. Batı → oyuncu, batı → doğu ve doğu → merkez (0 / 2,2) için `path_not_found`. Alçak tünelin ayaktaki ajanı engellemesi beklenebilir. Koridordaki (5 / 3,1) ve (8 / 3,1) de kapalı.
- Sonraki incelemede `GameNpc.cpp` 879–929 çevresinde hareket reddiyle hedef indeksinin ilerlemesini izleyin. 0,45 m varış toleransı, 0,25 m hücreli dar dönüşte köşeyi erken kestiriyor olabilir. Kök neden henüz doğrulanmadı. Yakın mesafe için Claude'un 14.59 sonucu korundu, tekrar ölçülmedi.

## Studio, çarpışma ve panel

- **PASS** Revizyon alanı olmayan eski RTP'de otomatik kutu y −0,019…1,475 m. Model konumu çıkarılınca x −0,509…0,515 ve z −0,487…0,875. Elle merkez [0, 0.7, 0] ve yarı boyut [0.4, 0.7, 0.4] ile y 0…1,4 m. Sıfır yarı boyut, vektörde metin ve geçersiz mod reddedildi. Son geçerli değerler korundu.
- **PASS** Elle ayarlar ve `collider_fit_rev=2` kaydet/aç sonrası korundu. Hareket tipi için yukarıdaki ayrı hata geçerli.
- **PASS** Studio Playtest'te 1405 açık hücre vardı. 30 saniyede 161 örnekte iki robot da döngüyü tamamladı. A/B kopyasında doğuya [14, 0, 10] hedefi verildi. Duvar z 6,46…6,70 m, model z 5,556 m'de durdu. AABB üst z sınırı 6,468 m. Duvarı geçmedi. Gövdesiz durum ayrıca sınanmadı.
- **Kısmi** Body panelinde Box, Manual ve değerler var. Yaklaşık 360 piksel genişlikte Center ve Half Extents etiketleri görünmüyor, sekme adları kısalıyor. NPC Body Radius ve Body Height alanları 0 otomatik değerleriyle göründü.
- **PASS** Düz küp ve 35° döndürülmüş kalas üstüne y=3 m'den birer dinamik Box ve Sphere bırakıldı. 60 × 1/60 s ve ardından 60 × 1/30 s sonunda dört merkez de y≈0,75 m.

## Fiziksel animasyon

- **PASS** `python -B scripts/test/test_physical_animation_offline.py` altı test. Player'da `rt_probe_physical_animation_ipc.py --character 8 --bone 8_head --player` ve `rt_probe_physical_animation_r07.py --player` geçti. R-07 testinin `--fall --ground-y 0 --timeout 9` koşusu Player ve Studio Playtest'te geçti.
- **PASS** Geçici profilde sentetik `character.hit` olayı yaklaşık 0,1 s sonra kökte 1,876° tepki verdi. Zorlanan düşüşte kafa y 1,108 → 0,097 → 1,119 m. Örneklenen geçişler 0,05 s düşüş, 0,36 s ragdoll, 1,27 s toparlanma, 2,09 s dengede. Devriye yeniden başladı.
- Üç geçişin ilk örneklerinde kök aynı konumdaydı. Ardışık IPC okumalarında en fazla 6,2 cm fark görüldü. Aynı karede doğrulanmadığı için kesin kilit sonucu çıkarılmadı. Sahne profili otomatik etkinleştirmiyor. Kendiliğinden takılma ve iki bacaklı bir karakterde ayak IK testi açık.

## Ek kontroller

- **FAIL** `check_facing.py` dönüş yürüyüşünde (0 / −6,25) hedefinde zaman aşımı verdi. Son konum (0,772 / −6,181).
- **FAIL** `check_patina.py` eski z < −7,8 koşulunda durdu. Yeni dönüş noktası −6,7. Sessiz tünel davranışı için güncel rota ile tekrar gerekli.
- **FAIL** `check_relay.py` satır 80 yeniden uygulamada birebir eşitlik bekliyor. Yalnız ses verisinde dokuz varlık ve dokuz yayıcı değişti. Örnek farklar paketlenmiş WAV yolu ile kaynak yolu ve 0,680000007 ile 0,68 kazanç değerleri. Oyun tasarımı değişmedi.
