# RoadValley NPC geliştirme planı

## 17 Aralık · 12.21.54 Player ve testlere devam

**4,44 ms ana çizim kaybı giderildi.** PlayerOperator düzeltmesi iki
ardışık yeniden yüklemede geçti. Aynı başlangıç kamerası, 1920×1080 full,
TAA kapalı, GPU rüzgârı açık, capture kapalı, 13 NPC uykuda. Her koşuda
5 × 2 saniye. Toplam 2.521 GPU karesi, ölçüm pencerelerinde 0 kaynak
boşaltma. Ana çizim medyan, diğer sütunlar ortalama.

| Koşu | main_pass ms | GPU ms | Animasyon ms | Slot bekleme ms | FPS |
|---|---:|---:|---:|---:|---:|
| Açılış | 5,877 | 10,93 | 2,66 | 1,13 | 84,97 |
| Yeniden yükleme 1 | 5,929 | 11,25 | 2,20 | 2,67 | 83,04 |
| Yeniden yükleme 2 | 5,905 | 11,31 | 2,25 | 2,59 | 82,26 |

Ham raporlar `%TEMP%/rv1221-start.json`, `rv1221-reload1.json` ve
`rv1221-reload2.json`. Toplam GPU farkı 0,32–0,38 ms. Slot beklemesi
sürüyor. TAA açık profil bu derlemede sınanmadı. Dar geçit hâlâ açık konu.

**Son Sinyal / RoadValley** için Studio kaynak sahnesi
`RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp`.
Ölçümler aşağıdaki paketlenmiş Player sahnesinde yapıldı. Kaynak sahnede
yapılan değişiklikler pakete yeniden aktarılana kadar bu teste yansımaz.

Depo kökünde PowerShell ile başlat. Açılış tamamlanınca kamerayı oynatmadan
ilk ölçümü al. Diğer Player süreçleri kapalı olsun.

```powershell
$scene = (Resolve-Path dist/RayTrophiPlayer/scenes/RoadValley_Player/RoadValley.rtp).Path
Start-Process -FilePath (Resolve-Path x64/Release/RayTrophiPlayer.exe).Path -WorkingDirectory (Resolve-Path x64/Release).Path -WindowStyle Normal -ArgumentList "--project `"$scene`" --width 1920 --height 1080 --continuous --pacing 0"
```

```powershell
python -B scripts/test/roadvalley_startup_perf.py --live --out "$env:TEMP/rv-start.json"
```

Test oturumunda yeniden başlatma oyun ilerlemesini sıfırlar. Harici
PowerShell'de aşağıdaki komutu çalıştır. Sahne yüklenip kamera durduktan
sonra karşılaştırmayı başlat.

```powershell
python -B -c "import sys;sys.path.insert(0,'scripts/test');from rt_ipc import PLAYER_PIPE_NAME,RtIpc;c=RtIpc(PLAYER_PIPE_NAME);c.call('game.state',operation='restart');c.close()"
```

```powershell
python -B scripts/test/roadvalley_startup_perf.py --live --compare-start "$env:TEMP/rv-start.json" --out "$env:TEMP/rv-reload.json"
```

Sıradaki NPC kontrolü için `python -B scripts/test/roadvalley_passage.py --live --out "$env:TEMP/rv-pass.json"`.
Ses tepkisi testinin geçmesi iki nöbetçinin geçidi tamamladığını kanıtlamaz.
Konumları, takılma süresini ve yol verme kararlarını birlikte incele.

## 17 Aralık · 12.09.36 Player ve yeniden yüklemede hareket tamponu

AnimationController değişiklikleriyle 1920×1080 full, capture kapalı, 13 idle
NPC. İki yeni süreçte beşer pencere ortalaması animasyon 2,75 ve 2,82 ms,
advance 8,27 ve 7,96 ms, ana çizim 5,84 ve 5,89 ms. Önceki 3,03 ms ile
fark küçük. Tek başına her sahne için hızlanma kanıtı sayılmamalı.

13 NPC durum denetimi geçti. İki nöbetçi sesi duydu, arama ve taramaya
geçti, birer kez yol verdi. En yakın mesafe 1,22 m. 96 örneğin 20'sinde
en az biri takılıydı. Geçidin tamamlandığı doğrulanmadı.

İlk süreçte ana geçiş 5,91, restart sonrası 10,48 ms. Profilde 12 blok
birlikte çıkarıldığında 3,49 ve 8,09 ms. Işık listesi ve materyal
uzmanlaştırma maskesi aynı. Rüzgâr kapatılınca fark küçülüyor. İki
yüklemede de 35.698 bitki, 144 kayıt, aynı rüzgâr iskeletleri var.

Aynı exe ve shader kopyasıyla iki ayrı başlatmada yalnız ilk TAA isteği
değiştirildi. Örnekleme öncesinde iki koşuda da TAA kapatıldı.

| İlk kare | Ölçüm sırasında | main_pass ms | Rüzgâr kapalı ms |
|---|---|---:|---:|
| TAA kapalı | TAA kapalı | 5,942 / 5,890 | 5,544 |
| TAA açık | TAA kapalı | 10,357 / 10,359 | 6,877 |

ProjectManager yeni sahnede RenderSettings varsayılanlarına dönüyor.
PlayerOperator asenkron yüklemeyi tamamladığı turda geri dönüyor ve
kayıtlı TAA kapalı tercihi sonraki turda uygulanıyordu. Aradaki ilk çizim
HDR render pass oluştururken previous-clip renk hedefini bağlı bırakıyordu.
RayFusionViewportPasses içinde no-motion varyantı uyumluluk için renk
referansını koruyor. İlk açılıştaki UNUSED yolundan farklı olarak önceki
pozisyon çıktısı ve ilgili bitki rüzgârı hesabı shader'da kalabiliyor.
SceneLog ilk açılışta storePreviousClip disabled kaydı verdi, restart
sonrasında vermedi. TAA geçişi ölçüm anında iki tarafta da çalışmıyordu.

PlayerOperator.cpp artık başarılı yükleme dönüşünde aynı tercihleri ilk
çizimden önce uyguluyor. Bu düzeltme henüz 12.09.36 derlemesinde yok.
Yeni Player'da roadvalley_startup_perf.py --live --out ile rapor al.
game.state restart ve yükleme tamamlandıktan sonra aynı testi ayrı
--out ve --compare-start ile çalıştır. TAA isteği ve kaynak durumu,
rüzgâr, kamera ve medyan main_pass karşılaştırılır. %15 üstü artış
regresyon sayılır. Ayrıca TAA açık profilde de iki yüklemeyi doğrula.

## 17 Aralık · 12.02.45 Player ölçümü

RoadValley_Player, 1920×1080, full, pacing 0, capture kapalı. Her satır
aynı başlangıç kamerasında beş adet iki saniyelik pencerenin ortalaması.
13 NPC uykuda ve idle klipleri geçerli. Süreler ms. CPU sayaçları iç içe
ve GPU ile örtüşüyor. Display ortalamaları kendi kısa penceresine ait.

| Durum | FPS | advance | animasyon | timeline | skin | transform | slot | GPU | main | depth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Yeni süreç | 82,08 | 8,51 | 3,03 | 2,40 | 0,36 | 0,89 | 0,61 | 10,94 | 5,87 | 3,66 |
| Restart | 61,72 | 8,38 | 2,72 | 3,08 | 0,35 | 0,83 | 4,90 | 15,37 | 10,11 | 3,81 |

Restart sonrası 634 gönderimde 627 slot beklemesi, sıfır resource drain.
Son kare örneklerinde renk okuma yok. Swapchain fence iki koşuda da
0,003 ms. Main pass farkı sürüyor. Feature spec, çizim sayısı ve kalite
aynı, görünür üçgen sayısı yaklaşık 10,5 milyondan 10,3 milyona düşüyor.
Kamera hareketi algılanan ilk restart örneği dışlandı.

Efekt çalıştırmadan ikinci restart da 10,22–10,24 ms main pass verdi.
İlk iki pencerede 37+1 kaynak beklemesi toplam 561,63 ms tuttu.
Son üç pencerede bu sayaç sıfırken main pass aynı kaldı. Yükleme
geçişindeki beklemeleri kalıcı GPU maliyetinden ayrı izle.

Ses deneyinde iki nöbetçi de investigate ve scan gördü. Doğu nöbetçisi
swat_guard_indoor için dört kez yol verdi. 96 örneğin 39'unda en az
biri stuck, en yakın mesafe 0,90 m. İkisi de x=16,7 civarında kaldı.
Ayrı karşılıklı hedef testinde x sırası değişti, en yakın mesafe 0,901 m.
İç nöbetçinin yield_count değeri bir arttı. İki hedefe de tam varış
doğrulanmadı. 13 NPC canlı durum kontrolü geçti.

roadvalley_vfx_batch.py --live --timings-only ile 24/24 koşu, 5854 efekt
ve 2077 referans GPU karesi. Hibrit farkları patlama 0,468, yangın 0,335,
duman 0,348 ve buhar 0,197 ms. Bu turda renk örneği alınmadı.

Sonraki artımlı derleme için AnimationController.cpp model önekini ve
ters matrisi katman başına çözüyor. Tam kanallarda bind ayrıştırması
atlanıyor ve sıralı anahtarlar ikili aramayla bulunuyor. Uyku sırasında
görünebilecek karakterlerin klip saati ve poz güncelleme sıklığı korunuyor.
Yukarıdaki sayılar bu değişikliği içermiyor. Aynı startup, geçit ve yakın
hareket testlerini yeni Player ile tekrarla. Özellikle kısmi kanalları,
klip sonunu, savaş geçişlerini ve uyanma anını denetle.

## 17 Aralık · Başlangıç animasyonu ve geçiş önceliği

11.33.34 Player kontrolünde aynı kamerada 13 uyuyan NPC için ilk animasyon
11,68 ms, oyun güncellemesi 17,85 ms. Hareket simülasyonu uyurken içe aktarılan
grafikler çalışıyordu. İlk gerçek klipten sonra aynı 13 NPC tekrar uykuda
2,74 ve 8,28 ms ölçüldü. GPU 15,60 ve 15,81 ms. Bu karşılaştırma eski
derlemede geçici simülasyon yarıçapı değişikliğiyle yapıldı.

Yeni kod, karakterin ilk geçerli klibini uyku kontrolünden önce geçiş süresi
olmadan başlatır. Sonraki kararların sıklığı mesafeye bağlı kalır. Tam
simülasyonda aynı yönde yaklaşan takipçi en fazla 0,42 s bekler. Karşılıklı
yaklaşmada kimliği sözlük sırasında sonra gelen karakter en fazla 0,72 s
yana veya geri adım dener. Normal yüzey, kapsül ve kalabalık denetimleri
geçerlidir. Süre dolduktan sonra normal yol bulma devrededir. Oyuncu
öncelik yarışına girmez. Scripting ve IPC üzerinden `game.npc` status
yanıtının `locomotion` bölümünde `yielding`, `yield_to` ve oturum içindeki
karar sayısı `yield_count` izlenir.

DDS RoadValley Player, 1920×1080, full, sürekli çizim, pacing 0 ve yakalama
kapalı. Önce başlangıçta kamerayı oynatmadan, sonra sahne yeniden yüklendiğinde
aynı ölçümü yapın. Geçit testi çalışma zamanı yarıçaplarını sonunda geri alır.

```powershell
python -B scripts/test/roadvalley_startup_perf.py --live --out "$env:TEMP/rv-startup-new.json"
python -B scripts/test/roadvalley_passage.py --live --out "$env:TEMP/rv-passage-new.json"
```

Geçit testinde iki aktörün sesi duyup araştırması, taraması ve katta kalması
denetlenir. Sadece bu testin geçmesi yol verdiklerini kanıtlamaz. Sayaç
artışı, izlenen hareket ve görev dönüşü ayrıca kontrol edilmelidir.

16 Aralık 2026 · Çalışma ağacı incelemesi · Git tabanı `4b95ff90`

**İlk hedef** Bir devriye sesin kaynağını araştırır, oyuncuyu görür, görüş kesilince son doğrulanmış konumu arar ve sonuç alamazsa görevine döner. Geliştirici her geçişin sebebini görebilir. Aynı senaryo yeniden başlatıldığında aynı başlangıç durumunu verir.

**16 Aralık uygulama durumu** A ve B için ilk kod paketi hazır. 15 Aralık Player ile sahne ve animasyon denemesi yapıldı. Yeni karar kodu için x64 Release derlemesi gerekiyor. Aşağıdaki ilk inceleme uygulamadan önceki durumu gösteriyor. Güncel sonuçlar ve test sırası §6'da.

## 1. Referans sahne ve kanıt

[RoadValley.rtp](../../RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp) ve aynı dizindeki `.rtp.bin` ile `.rtp.shared` birlikte kullanılacak. JSON SHA-256 öneki `6B946501E88A8AE7`. Bu sürümde 368 kural, iki kemik bağlantısı ve dört etkin `game_design.components.*.npc_agent` var. Kural sayısı, çalışan kural sayısını göstermez.

| Varlık | Rol / rota noktası | Karakter / poz sayısı | Görüş / işitme (m) | Görüş kaybı / alarm (sn) | Kullanım |
|---|---|---|---|---|---|
| `ss_sentry` | patrol / 4 | 8 / 7 | 7 / 32 | 0,21 / 10 | L rotasında ortak noktaya dönüş |
| `ss_sentry_east` | patrol / 4 | 9 / 7 | 7,5 / 32 | 0,22 / 10 | Dikdörtgen rota ve köşe geçişi |
| `swat_guard_indoor` | guard / 0 | 12 / 12 | 14 / 36 | 5 / 12 | Nöbet yerine dönüş ve iç zemin |
| `swat_guard_outdoor` | patrol / 4 | 10 / 12 | 26 / 45 | 5 / 14 | Açık alan, hava ve görüş kaybı |

Dördünde de işitme, ses araştırma, atmosfer ve taktikler açık. Yalnız son ikisinde `npc_agent.physical_animation` kayıtlı. İlk rotada aynı nokta iki kez kullanılıyor. Test yalnız benzersiz konumları sayarsa dönüşü kaçırır. Nöbetçinin boş rotası geçerli.

### Önceki çalışmaların kapsamı

- [Kasım denetimi](GAME_ENGINE_V2_AUDIT_2026_11_30.md#L70) ve [3 Aralık araştırması](GAME_ENGINE_PRODUCT_RESEARCH_2026_12_03.md#L35) tarihsel durum kaydı. Bugün 2,5 boyutlu hücre tabanlı yol bulma mevcut. Çok katlı bir navigasyon ağı varsayılmamalı.
- [Son Sinyal yol haritası](SON_SINYAL_ROADMAP.md#L258) ve [14 Aralık devri](SON_SINYAL_DEVIR_20261214.md) önceki karakter, ses ve yüzey çalışmalarını anlatıyor. [Ajan panosu §4](AJAN_KOORDINASYON.md) eski sahnede 366 kuralın kabulünü bildiriyor. Bu sonuç yeni sahnenin dört NPC'sine taşınamaz.
- [Ajan panosu §2 ve §3](AJAN_KOORDINASYON.md) 15 Aralık'ta iki farklı uzaklık ayarı veriyor. Güncel [varsayılanlar](../../RayTrophiStudio/source/include/Game/GameNpcLocomotion.h#L29) 36 m, 85 m ve 10 Hz. Her ölçümde `sim_status` ile gerçek ayarı kaydet. Alarm, oyuncu konumunun varlığı ve geçiş payı kademeyi değiştirir.
- [Önceki performans notları](NEXT_BUILD_CHECKS.md#L175) animasyon ve gölge maliyetlerini de içeriyor. Toplam kare süresindeki değişimi yalnız NPC kararlarına bağlama.

## 2. Belgelerin kod karşılıkları

Bağlantılar inceleme tarihindeki kaynaklara gider. İşlev adları satırlar kaydığında da aranabilir.

| Alan | Mevcut uygulama | Açık konu |
|---|---|---|
| Kayıt ve çalışma döngüsü | [GameComponents](../../RayTrophiStudio/source/src/Game/GameComponents.cpp#L1146) → [tickNpcAgents](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L888). [Ayrıştırma ve yazma](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L691), [olay dağıtımı](../../RayTrophiStudio/source/src/Game/GameRuntime.cpp#L1279) | Kaydet, aç, oynat ve sıfırla çevrimlerinde kalıcı ayarlarla geçici durumu karşılaştır. |
| Görüş ve hafıza | [GameNpc](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L1121) görüş konisi, engel, son görüş zamanı, alarm konumu ve gecikmeli kayıp olayı kullanıyor. | Anlık görüş ile gecikmeli `has_target_sight` ayrımını göster. `chase` sırasında canlı hedef konumunun kullanılmasını sınırla. |
| Ses ve haberleşme | [GameNpcPerception](../../RayTrophiStudio/source/src/Game/GameNpcPerception.cpp#L374) alarmı ses uyaranına dönüştürüyor. Mesafe, örtülme ve ortam gürültüsü hesaba katılıyor. | Alarm merkezinin bildirilen konum olması ile bildirimi yapan kişinin konumu arasındaki farkı test et. Ortak görev dağılımı yok. |
| Davranış ve hava | [GameNpcTactics](../../RayTrophiStudio/source/src/Game/GameNpcTactics.cpp#L97) duruş ve hareketi geçici olarak değiştiriyor. [Devriye görevi](../../RayTrophiStudio/source/src/Game/GameNpcLocomotion.cpp#L1104) bekleme ve korunak tercihi içeriyor. | Birbiriyle yarışan kararların önceliği ve kesilen işe dönüş gözlenebilmeli. |
| Yol ve hareket | [GameNavigation](../../RayTrophiStudio/source/src/Game/GameNavigation.cpp#L640) A*, yol sadeleştirme ve yerel ince karo kullanıyor. [GameNpcLocomotion](../../RayTrophiStudio/source/src/Game/GameNpcLocomotion.cpp#L710) kapsül, kayma, kaçınma ve ilerleme kontrolü yapıyor. | Kapı değişimi, dar geçit, yüksek zemin farkı ve aynı yere giden iki NPC için ölçüm eksik. |
| Simülasyon sıklığı | [Kademe seçimi ve uyanma](../../RayTrophiStudio/source/src/Game/GameNpcLocomotion.cpp#L482) Full, Reduced ve Sleep uyguluyor. Reduced koşullu duvar ışını ve zemin düzeltmesi kullanıyor. | Sleep öncesinde geometri ve konum okunuyor. Sıfır toplam maliyet varsayma. Uyanınca ileri sarılan rotayı ve temasları ölç. |
| Animasyon ve yüzey | [Poz seçimi](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L70), [fizik ve adım](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L1025), [yüzey sorgusu](../../RayTrophiStudio/source/src/Game/SurfaceQuery.cpp#L145) mevcut. | Gerçek ilerleme, klip, taban yüksekliği ve adım sesi birlikte kontrol edilmeli. Kalıcı kar izi ayrı teslim. |
| Düzenleme | [Entity Inspector](../../RayTrophiStudio/source/src/UI/EntityInspectorPanel.cpp#L575) kayıtlı bileşeni temel alıyor. [NPC listesi](../../RayTrophiStudio/source/src/UI/MapNpcAuthoringPanel.cpp#L338) ve [görüş katmanı](../../RayTrophiStudio/source/src/UI/GameDebugOverlay.cpp#L196) var. | İşitme, alarm, atmosfer, fizik ve karar gerekçesi için görünür denetimler eksik. Görüş çizimi temel menzili kullanıyor. |
| Otomasyon | [RtApiGame](../../RayTrophiStudio/source/src/Api/RtApiGame.cpp#L1445), [Python](../../RayTrophiStudio/source/src/Api/RtPythonGame.cpp#L425), [gömülü oyun betiği](../../RayTrophiStudio/source/src/Game/GameScript.cpp#L650) | [IPC tanımı](../../RayTrophiStudio/source/src/Api/RtIpcMethodDescriptors.cpp#L3495) çalışan `emit_sound`, `sim_status`, `configure_sim` işlemlerini listelemiyor. Gömülü betiğin doğrudan NPC komutları daha sınırlı. |
| Öğrenilmiş hareket | [GameRl](../../RayTrophiStudio/source/src/Game/GameRl.cpp#L258), [eğitim betiği](../../scripts/ai/train_npc_policy.py) ve [hareket bağlantısı](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L1328) var. 12 gözlemden ilerleme ve dönüş üretiliyor. | Sahnedeki dört kayıtta model ataması yok. Eğitim, yükleme ve geri dönüş ayrı kabul gerektiriyor. |

## 3. İlk teslim paketi

### A. Mevcut davranışı kaydet

1. Testlerin ortak sahne seçimini düzelt. Açıkça verilen yolu koru. Eski dosya bulunduğunda sessizce ona geçme. Çıktıya gerçek yol, sahne özeti, uygulama sürümü ve simülasyon ayarlarını ekle.
2. Önerilen `scripts/test/test_roadvalley_npc.py` dört bileşeni, rol ve rota sözleşmesini, klip referanslarını, fizik ayarlarını ve geçersiz girdileri kontrol etsin. JSON kontrolü ile C++ ayrıştırıcısının gerçek kaydetme testini ayrı raporla.
3. Ayrı süreçte [rt_ipc.py](../../scripts/test/rt_ipc.py) kullanan bir canlı test ekle. Varsayılan kip salt okunur olsun. Kontrollü ses ve hedef değişiklikleri yalnız test oturumunda uygulansın. Başlangıç ayarlarını geri yükle, asıl RTP'yi kaydetme.
4. `game.npc` için `status`, `sim_status`, `game.navigation` için `status`, `sample`, ayrıca `scene.get_world_transform`, `game.surface_query` ve `perf.list` sonuçlarını aynı zaman çizelgesine al. Model pivotu ile ayak konumu farklı olabilir. Ayak konumunu çekirdekteki `npcWorldPose` üzerinden tanıya ekle.
5. IPC işlem listesini güncelle. Mevcut alanların anlamını koruyarak anlık görüş, son bilgi kaynağı, konumu ve yaşı, geçerli hedefin sahibi, kararı değiştiren sebep ve kalan arama süresini önerilen tanı alanları olarak ekle. Her kare sınırsız kayıt üretme.

**Çıkış koşulu** Aynı test iki yeni oturumda dört kimliği bulur. Her devriye en az bir tam döngüyü sırasıyla tamamlar. Nöbetçi uyarı yokken yerinde kalır. Bir hata oluşursa rapor ilk sapmanın zamanı, kimliği, konumu ve kararını gösterir.

### B. Görüş kaybı, ses araştırması ve göreve dönüş

İlk iki maddede kod yolu doğrulandı. Oyuncunun gördüğü sonuç canlı testte ölçülecek.

1. [Görüş kaybı](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L1178) gecikmeli. [Hedef seçimi](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L1245) takip durumundayken güncel `target_pos` okuyabiliyor. Özellikle 5 saniyelik iki karakterle, oyuncunun görünmezken sağa ve sola ayrıldığı iki koşuyu karşılaştır. Yeni ses ve bildirim yokken NPC'nin ilk arama hedefi aynı kalmalı.
2. [Ses araştırması](../../RayTrophiStudio/source/src/Game/GameNpcPerception.cpp#L543) ile [doğrudan komut](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L1597) aynı `has_move_goal` alanını yazıyor. Hedefin kaynağını ayır. Önerilen kural, sesin açık kullanıcı komutunu silmemesi ve yeni görüşün eski ses araştırmasını kesmesi. İptal edilen hedef kendiliğinden geri gelmemeli.
3. Rolü, geçici işi ve animasyon pozunu ayır. Son doğrulanmış bilgiye git, ulaşılabilir çevre noktalarını sınırlı sürede kontrol et, yeni kanıt yoksa göreve dön. Devriye kaldığı noktayı, nöbetçi başlangıç konumu ve yönünü korusun. Ulaşılamayan hedefte yeniden denemeyi sınırla ve sebebi bildir.
4. [Alarm bekleme kaydı](../../RayTrophiStudio/source/src/Game/GameNpcPerception.cpp#L381) işlev içi statik bir tabloda. `resetNpcPerception` bunu temizlemiyor. Aynı kimlikle oturumu yeniden başlatıp ilk alarmı karşılaştır. [Otomatik harita hazırlığı](../../RayTrophiStudio/source/src/Game/GameNpc.cpp#L898) için de aynı nesne sayısıyla yeniden açmayı ve başarısız ilk hazırlığı dene.

**Çıkış koşulu** Görüş kaybı olayı her kayıpta bir kez gelir. Yeni bilgi olmadan gizli konum izlenmez. Ses araştırması biter, nöbetçi ve devriye kendi görevlerine döner. İkinci oturumda önceki alarm, rota veya bekleme süresi taşınmaz.

## 4. Sonraki teslimler ve kabul ölçütleri

| Sıra | İş | Kabul |
|---|---|---|
| C | Zemin, kapılar ve uzaklık geçişleri | İç döşeme, eşik, eğim ve açık arazide ayak, yüzey ve grid yüksekliğini karşılaştır. Full → Reduced → Sleep → Full döngüsünde duvar geçişi, gömülme, uyanışta sahte adım ve kalıcı takılma görülmez. Kapı kapanınca yeniden rota veya gerekçeli bekleme, açılınca ilerleme görülür. |
| D | Doğal hareket ve ortak görev | Önce duruş, dönüş, klip geçişi ve ayak kaymasını düzelt. Sonra iki NPC aynı bildirimi aldığında biri araştırırken diğeri görevini koruyabilsin. Bildirim yinelenerek sonsuza dek yayılmasın. Tek NPC beklemeden çalışabilsin. |
| E | Düzenleme ve hata ayıklama | Mevcut panelde rota noktası seçme, sürükleme ve sayısal giriş, etkin görüş, işitme, alarm ve karar nedeni. Uygula, iptal, geri al ve yeniden aç işlemlerinde ilgisiz alanlar korunur. Dar/geniş düzen, desteklenen ölçekler, klavye ve fare ayrı doğrulanır. |
| F | Ölçüme dayalı ölçekleme | PC'de dört NPC ile başlangıç ölçümü A'da alınır. Ayrı test sahnesinde 16 ve 64 ajanla aynı rota ve kamera tekrarlanır. Karar, fizik, A*, ilk karo hazırlığı, animasyon ve gölge için p50/p95/p99, tahsisler ve en kötü kare raporlanır. Kabul bütçesi ilk ölçümden sonra belirlenir. |
| G | İsteğe bağlı öğrenilmiş hareket | Kural tabanlı sürümle aynı senaryoda karşılaştır. Yeni gözlemleri sürümle, 12 girişli eski modelleri koru. Eksik veya uyumsuz model açık hata verir ve temel hareket devam eder. Ölçülebilir yarar yoksa varsayılanı değiştirme. |

Kaba gridde yerel ince karo zaten var. Yeni bir navigasyon sistemi, kalıcı ekip hafızası ve üst/alt gövde ayrımı ancak tekrarlanabilir bir sorun gösterildiğinde ele alınacak. A* yardımcı dizileri yeniden kullanılsa da kuyruk ve yol vektörleri nedeniyle sıfır tahsis varsayılmayacak.

### Uygulama sınırları

- Oyun kimlikleri ve rota koordinatları sahne ile testte kalır. Genel karar mantığı küçük bir Game modülünde çalışır. Mevcut algı, hareket, animasyon ve olay hizmetleri kullanılır. Yeni bir paralel karar döngüsü kurulmaz.
- Kalıcı bileşen değişiklikleri `game.components` üzerinden, oturum komutları `game.npc` üzerinden yürür. UI, Python ve IPC aynı doğrulama ve hata davranışını paylaşır. Eksik varlık, geçersiz durum, bozuk koordinat ve sınır dışı ayar için beklenen ret veya sınırlama açıkça test edilir. Hatalı işlem kısmi değişiklik bırakmaz.
- [Android kaynak listesinde](../../android/app/src/main/cpp/player_sources.cmake#L566) ortak NPC modülleri mevcut. PC kabulünden sonra aynı RTP ile tablette temel senaryoyu tekrarla. Masaüstü tanı bağlantısı yoksa yerel durum kaydı kullan. Öğrenilmiş model bulunmadığında yerleşik hareket çalışmalı.

## 5. Doğrulama kaydı

16 Aralık'ta güncel sahneye yönlendirilerek geçen çevrimdışı kontroller aşağıda. Son iki testin modül yolları sadece test sürecinde değiştirildi. Depodaki varsayılanları hâlâ eski sahneyi gösteriyor.

| Kontrol | Sonuç | Sınır |
|---|---|---|
| [test_roadvalley_guard_fx.py](../../scripts/test/test_roadvalley_guard_fx.py) açık RTP yolu ile | Geçti | İki karakterin efekt kuralları ve geometri sayfaları |
| [test_surface_contacts.py](../../scripts/test/test_surface_contacts.py) dört test | 4/4 geçti | Ses bütçesi, adım kuralları, hazır ayarlar ve Python yazma çevrimi |
| [test_precip_shelter.py](../../scripts/test/test_precip_shelter.py) | Geçti | Güncel ikili dosyadan korunak haritası ve örnek noktalar |

Bu testler NPC kararlarını çalıştırmıyor. [Önceki R-07 kontrolü](NEXT_BUILD_CHECKS.md#L1594) yeni dört karakterli koşunun yalnız bir parçası.

## 6. İlk uygulama ve Player kabulü

Ana dosya korunuyor. Aynı dizindeki yerel deneme sahnelerinin her birinde dokuz yeni kopya ile birlikte on dış nöbetçi, bir iç nöbetçi ve iki diğer devriye var. [Üretici](../../scripts/test/roadvalley_npc_crowd.py) özgün RTP8 geometrisini, kemik indekslerini, RTAN kliplerini, kinematik gövdeleri ve bağlantıları bağımsız kimliklere taşıyor. Var olan dosyaların üzerine yazmaz. On karakterin çevreyi farklı görmesi için başlangıçları, hızları, rota sırası ve yönü farklı. Rotalar topluca X 14–26 ve Z 21–33 aralığını kapsıyor. Sahneye özel görev ve efekt kuralları çoğaltılmadı.

| Yerel proje | Üretici seçeneği | Kullanım |
|---|---|---|
| `RoadValley_NPC10.rtp` | Seçeneksiz | Mevcut Player'da görsel deneme. Üç kopya alçak pozda yüzüstü klibi kullanır. |
| `RoadValley_NPC10_sound.rtp` | `--sound-only` | Dış grupta görsel hedef bulunmaz. Tek ses ve göreve dönüş testi. İlk yerel örnekte eski animasyonlar korundu. |
| `RoadValley_NPC10_AB.rtp` | `--extended` | **Yalnız yeni derlemede açın.** Yeni poz adları eski ayrıştırıcıda reddedilir. 267 klip, 13 ayrı NPC karakteri. |

### Canlı ölçüm

- İlk kopyalarda baş meshleri sabit engel oluşturdu. Hareketli baş ve bağlı nesneleri ana sahnenin `colliders.exclude` düzenine ekledikten sonra on karakterin de aynı örnekte hareket ettiği görüldü. Ana sahnede değişiklik yapılmadı.
- Mevcut Player'da tek test sesini 10/10 dış NPC duydu, 10/10 aynı hedefi seçti. Yedi saniyelik ölçümde dokuzu en az bir kez hareket bildirdi, ikisinin net yer değiştirmesi sıfırdı. Birden çok NPC'nin aynı dar bölgede takılması devam ediyor.
- Normal denemede 13/13 kimlik, hazır NavGrid ve dokuz örnekte boş animasyon hata alanları doğrulandı. Ayrı örneklemede `ReadyWalk`, `ReadyIdle`, `ReadyStrafe`, `ReadyCrouch` ve `ProneFire` oynadı. Bu deneme yeni geçiş mantığını sınamıyor.
- 8.537 ölçümde `perf.list` birikimli toplamlarından tüm sahnenin ortalama simülasyon süresi 5,69 ms, animasyon 3,21 ms ve oyun döngüsü 0,60 ms. İlk yükleme dahil. Bunlar iç içe sayaçlardır. NPC'lere özel maliyet veya p95 ölçümü değildir.

### Karar ve animasyon sözleşmesi

[GameNpcDecision](../../RayTrophiStudio/source/src/Game/GameNpcDecision.cpp) geçici durumu tutar. Doğrudan hedef komutu, görüş ve duyulan ses sırasıyla değerlendirilir. Görüş kesildiğinde gecikmeli kayıp olayı beklenmeden son gözlem kullanılır. Araştırma en fazla iki yakın yürünebilir noktayı dener. Süre bütçesi 6–24 sn. Nöbetçi başlangıç konumuna ve yönüne dönmeyi dener. Ulaşılamayan nöbet yeri `post_unreachable` olarak raporlanır. Devriye rota indeksini korur. Bilgiler oturumlar arasında saklanmaz.

İsteğe bağlı `tags: ["npc_group:outdoor"]` aynı ses araştırmasına katılacak grubu belirler. İlk dolu `npc_group:` etiketi kullanılır. 0,2 saniyelik katılım süresinde sesi duyan uygun üyeler arasından XZ mesafesi en kısa olan seçilir. Diğerleri görevlerine devam eder. Bu ilk sürümde grup başına bir araştırma vardır. Bireysel görsel temas bağımsızdır. Herkesin oyuncuyu aynı anda gördüğü durumda kalabalık oluşabilir. Kalıcı çevre öğrenme ve çok ajanlı geçiş hakkı bu kapsamın dışında.

Python `rt.game.npc("status", {"entity": id})` ve IPC `game.npc` aynı `agents[id].decision` alanını verir. İlk simülasyon adımı öncesinde değer null olabilir. `phase`, `source`, `reason`, `visible_now`, `feet`, `home`, `last_position`, `age_s`, `remaining_s`, `group` ve `investigator` son karar anını gösterir. `age_s = -1` henüz bilgi alınmadığını gösterir. `has_target_sight` mevcut gecikmeli anlamını korur. `set_goal` ses araştırmasını keser, `clear_goal` geçici işi iptal eder. Geçersiz koordinatlar hedefi değiştirmeden reddedilir.

Entity Inspector ve `game.components` / Python bileşen düzenleme yolu aynı `npc_agent.animations` poz listesini kullanır. Yeni isteğe bağlı anahtarlar `aim_walk`, `crouch_fire`, `prone`, `prone_fire`. Çömelme ve yüzüstü pozları varsa alçak duruşa her girişte sırayla seçilir. [Poz üreticisi](../../scripts/test/roadvalley_npc_poses.py) sahnedeki kaynak kliplerle üst gövdeyi sabit tutarken yürüyüşün kalça ve bacak kanallarını korur. Çömelmede alt gövde sabitlenir. Bunlar görsel pozlardır. Çarpışma şekli ve fizik kuralları değişmez. Yüzüstüne iniş ve kalkış ayrı hareket yakalama klipleri olmadan harmanlanır.

### Yeni derleme sonrası sıra

1. Player kapalıyken Studio ve Player için x64 Release artımlı derleme al. Ortak başlık, shader ve kayıtlı bileşen düzeni değişmedi.
2. Player'da `RoadValley_NPC10_sound.rtp` aç. Harita hazır olunca ayrı terminalde `python -B scripts/test/roadvalley_npc_response.py` çalıştır. Beklenti tek araştırmacı, dokuz görevine devam eden üye ve iç nöbetçinin yerini geri alması. Eski Player ölçümü için `--baseline` kullanılır.
3. Player'da `RoadValley_NPC10_AB.rtp` aç. `python -B scripts/test/test_roadvalley_npc.py --scene RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley_NPC10_AB.rtp --expected-count 13 --live --duration 30` ile kimlikleri, klipleri, navigasyonu ve kararları kontrol et. Duruş geçişlerinde ayağın kaymasını ve zemine gömülmeyi ayrıca gözle.
4. `python -B scripts/test/roadvalley_npc_response.py --observe-loss` çalışırken oyuncu görünür alandan çıkıp bir duvar arkasında yön değiştirsin. Görüş kesilince son konum yeni bilgi gelene kadar sabit kalmalı. Taze yüklemede tekrarla. Aynı sırada ses ile açık bir `set_goal` komutunun bozulmadığını ve `clear_goal` ile kesildiğini kontrol et.

## 7. Kalabalık ve kar kabulü

16 Aralık'ta eski Player ile `RoadValley_NPC10.rtp` üzerinde 13 NPC, 10 dış nöbetçi ve altı saniyede sıfır yeni iz ölçüldü. Yeni C++ kodu için x64 Release Player derlemesi bekleniyor.

1. Aynı sahnede karlı açık zeminde hareket eden gruba yaklaş. `python -B scripts/test/roadvalley_npc_snow.py --duration 15` çalıştır. Betik dış nöbetçilerin örneklenen konumlarını, iz bütçesini ve kar paketini denetler. Dar geçitte karşılaşmayı ayrıca izle. Aynı yükseklikteki NPC'ler adım boyunca birbirlerini engeller. Başlangıçta iç içe doğanlar zorla taşınmaz, ayrılabilirler.
2. Kemiğe bağlı nesneleri hareket ettirip durdur. Nesnenin üzerinde ve eski konumunda geometrik kar kalmamalı. Karakterin yüzey boyaması korunmalı. Diğer hareketli nesneler kar alanı yenilenince dışlanır ve en az iki saniye sabit kaldıktan sonra yeniden kabul edilebilir.
3. PC'de 7,5 m içinde alan güncellemesi başına iki NPC izi, düşük bütçede 3 m içinde bir iz kabul edilir. Düşük bütçede yalnızca CPU yüzey sıkışması vardır. İzler adım yönünden tahmin edilir. 96 temasın en fazla 64'ü yeni NPC izlerine ayrılır. Mevcut GPU paketi 65.216 bayt kalmalı.
4. `game.npc` durumunda `locomotion.crowd_radius_m` ve simülasyon durumunda `crowd_rejected_probes` değerlerini kontrol et. `atmosphere.status` içindeki `surface_field` altında `npc_snow_marks`, `npc_snow_budget_skips`, `npc_snow_updates`, `npc_snow_budget_per_update`, `object_snow_attachment_skips` ve `object_snow_moving_skips` bulunur.

## 8. Görev devri, hareket ve ölüm sonrası geçiş

16 Aralık 2026 kaynak değişikliği. Yeni Windows derlemesi ve görsel kabul bekleniyor.
Eski Player'da kameranın 0,75 m altında 1,55 m yarıçaplı fizik sorgusu sekiz ölü dış
NPC'nin gövdesini döndürdü. Kalabalık listesinden silinmeleri Jolt temasını sonlandırmıyordu.
Artık sadece ölü NPC'ye ait kinematik katı gövdeler fizik dünyasından geçici çıkarılır.
Görünür model, animasyon ve boya kaydı korunur. Yeniden doğuşta aynı gövde geri eklenir.
Dinamik ve statik çevre gövdelerine dokunulmaz.

### Tasarım ve denetim

Entity Inspector içindeki Team & Assignment alanları standart Tags verisini düzenler.
Studio'da oyun dururken Python `game.components("authored.patch", {"entities": ...})`
ve IPC `game.components` için `operation=authored.patch`, `config.entities` aynı kayıt yoludur.
Önce `authored.status` ile mevcut kaydı oku ve diğer etiketleri koru.
Grup için `npc_group:outdoor` örneğini kullanabilirsin. Grupsuz üyeler bağımsızdır.
`npc_leader` öncelik verir. Ardından `npc_rank:0` ile `npc_rank:99` arasında yüksek
olan kazanır. Otomatik değer için Inspector'da -1 seçilir ve rütbe etiketi kaldırılır.
Varsayılan sıra guard 45, patrol 35, chase 25, eşitlikte sabit kimlik sırasıdır.
Idle ve flee grup görevine katılmaz. Yinelenen grup, görev, rütbe veya geçersiz
değerler `invalid_npc_group_tags` hatasıyla reddedilir.

`npc_duty:post` yerini korur. `scout` araştırmada önceliklidir. `patrol` mevcut rotayı
kullanır. `auto` guard rolünü sabit göreve, diğerlerini hareketli göreve bağlar.
Açık hareket komutu önceliklidir. Altı veya daha fazla canlı üyede en çok iki, daha küçük
grupta bir üye görsel takibe ayrılır. Kayıpta sıradaki canlı üye liderliği devralır.
Uygun üyeler boşalan görev noktalarını sırayla kontrol eder, kalıcı rota değişmez.
Bu kurallar öğrenilmiş kişilik ya da sosyal ilişki modeli içermez.

### Yeni derleme ile kabul

1. Player x64 Release içinde `RoadValley_NPC10.rtp` aç. Harita hazır olduktan sonra
   `python -B scripts/test/check_npc_duty.py --live` çalıştır. Python `game.npc("status")`
   ve IPC `game.npc` status sonuçlarında `agents[id].decision.team` altında lider, yardımcı,
   rütbe, görev, aktif üye sayısı, takip ve boş görev paylaşımı aynı olmalı.
2. On ayrı rota, 07 başlangıcı (30, 35), son hücrede ilerleme ve dönüşlerde ayak temasını
   kontrol et. Son hücre merkezine 12 cm yaklaşınca devriye toleransı hücre yarı köşegeniyle
   en fazla 75 cm olur. Açık komutlar son kısmı doğrudan yürür. Geçersiz başlangıçta motor
   2,45 m içinde aynı katta kapsül ve kalabalık kontrolü yapar. Güvenli yer yoksa taşımaz.
   `locomotion.start_status` içinde valid, recovered, no_safe_start veya unchecked görülür.
   07'nin eski noktası (16, 30) ayrı test kopyasında kurtarma kontrolü için kullanılabilir.
3. `animation.blend_s` ve `animation.speed` ile duruş geçişlerini izle. Yüzüstü geçişte
   0,90 s ve çömelmede 0,52 s alt sınırı vardır. Ayrı iniş ve kalkış klipleri kullanılmıyor.
4. Lider kaybında 01, ardından 02 devralmalı. Birden çok ölümden sonra
   `python -B scripts/test/check_npc_duty.py --check-corpses` çalıştır. Ölülerin son
   konumlarında kendi gövdeleri bulunmamalı. Oyuncu ve canlı NPC aynı koridordan geçebilmeli.
   Yeniden doğuşta canlı temasını, tur sıfırlama ve sahne kapatmayı ayrıca dene.
5. Studio'da dar ve geniş panelde desteklenen ölçeklerde fare ve klavye ile grup, rütbe,
   görev ve Tags düzenlemelerini, geri almayı ve kayıt sonrası yeniden yüklemeyi doğrula.
   Android ortak kodu kullanır. Harita veya fizik dünyası yoksa başlangıç taşınmaz.

## 9. NPC10 Player ölçümü, 16 Aralık 2026

- On üyede ölüm sonrası kendi fizik gövdesi kayboldu ve canlandırmada on gövde geri geldi.
  03, liderin son konumuna 0,42 m yaklaşıp komutu bitirdi. Oyuncuyla yürüyüş ayrıca görülmeli.
  Lider sırası ana üye, 01, 02 olarak doğrulandı. Üye kalmadığında lider ve yardımcı boştu.
- 07 yaklaşık (30, -0,18, 35) noktasında valid ile başladı. Görsel hedefi kapalı ses
  sahnesinde 10 üyenin tamamı en az iki rota hedefi değiştirdi. Ses araştırması hâlâ açık.
  Geçiş kayıtlarında çömelme 0,52 s ve yüzüstü 0,90 s görüldü. Bunlar istenen harmanlama
  süreleri, ayak kaymasının veya fiziksel yüksekliğin ölçümü değil.
- Başlangıçta (32,43) çevresindeki 10 m içinde üç üye vardı. 26 saniyelik takipte tepe
  yedi oldu. 05, 06, 07, 08 ve 09 rotaları bu alana giriyor. 09 en yakın 0,28 m.
  Bu testte rotalar değiştirilmedi.
- NPC10 ve sound klip güncellemesi sonrası .shared adres kayması giderildi. Üç kopyada da
  378 gömülü doku ana kaynakla SHA-256 eşleşti. Player yeniden yükleme öncesi 46, sonrası
  461 doku, 347 tam çözünürlük. 56 etki sonrası 10 aktif yüzey, 300,78 MiB, sıfır erteleme.
  `python -B scripts/test/check_npc_duty.py` ikili doku aralıklarını da denetliyor.

### Sonraki artımlı derleme

Yeni yerel tepki mevcut tactics_enabled ve alçak poz kliplerine bağlı. Açık hareket
komutunu korur. Sabit görevde konum değiştirmez. Fizik veya navigasyon yoksa yerinde
alçalır. Hasar olayından sonra Python game.npc ve IPC game.npc status ile
`agents[id].tactics.safety` alanında react, duruma göre avoid, sheltered veya low,
sonra none kontrol edilir. Birincil rota ve grup rolü değişmemeli. Bu bir duruş ve
hareket tepkisidir, çarpışma hacmi değişmez. Takip edilen konumun 8 m çevresindeki
ses için ikinci bir araştırmacı ayrılmamalı. Uzak bağımsız ses hâlâ değerlendirilmeli.

## 10. Yüzüstü geçişler, 16 Aralık 2026

Önceki bölümlerdeki doğrudan duruş harmanlaması, geçiş atanmayan sahneler için
korundu. NPC10, sound ve AB kopyalarında on dış NPC artık ayrı yatış ve kalkış
kliplerine sahip. Yeni poz anahtarları için güncel Player ve Studio derlemesi gerekir.

- Entity Inspector içindeki NPC klip listesinde `prone_enter` ve `prone_exit` seçilir.
  Studio Playtest kapalıyken Python `game.components("authored.patch", config)` veya
  IPC `game.components` içindeki `authored.patch` ile aynı animations alanları yazılır.
  Önce mevcut bileşeni okuyup diğer alanları koru. Her girişte clip, blend_s ve loop
  alanları bulunur. loop varsayılan olarak false olur. true verilirse
  `npc_transition_must_not_loop` döner. Atama yoksa ilgili kenarda eski geçiş çalışır.
- [Çevrimdışı üretici](../../scripts/test/roadvalley_npc_transitions.py) NumPy ve SciPy
  ile 69 kemikli mevcut iskeletteki iki uç pozu kullanır. Bunlar hareket yakalama
  kayıtları değildir. Kalça eğrisi, kol desteği ve ayrı bacak zincirleri 30 Hz örneklenir.
  StandToProne 1,50 s, ProneToStand 1,80 s sürer. Betik sahne yolu ile salt okunur
  çalışır. --write yalnız NPC10 kopyalarında yeni RTAN bloğunu sona ekler. Eski JSON
  .npc10_before_transitions içinde saklanır. Eski ikili blok korunur. Her sahne
  yaklaşık 10 MiB büyüdü. Doku ve paint adresleri değişmedi.
- Çevrimdışı 3 × 20 klipte iki uçtaki konum ve dönüşler, süreler, kemik kimlikleri
  ve artan kare zamanları doğrulandı. Her kopyada 287 klip, 378 eşleşen gömülü doku
  ve 46 boya yüzeyi var. Eklem testi kıyafet veya parmak yüzeyinin teması için yeterli olmaz.
- Yeni x64 Release ile NPC10 aç. Python game.npc veya IPC game.npc status altında
  animation.pose, clip, transition_progress ve error izle. Yatış tek sefer tamamlanıp
  yüzüstü poza geçmeli. Kalkışın sonuna kadar yürüyüş başlamamalı. Ölüm geçişi
  kesebilmeli. Yandan ve önden diz, el, ayak temasını ve eğimli zemini gözle kontrol et.
  Bu değişiklik fizik gövdesini yeniden boyutlandırmaz.

## 11. İstasyon çevresi ve oyuncu alanı

16 Aralık 2026. Player'da duraklatılmış eski dağılımda (32,43) çevresinde 10 m içinde
7 dış üye vardı. 05 ve 09 kendi rotalarında 2,1 ve 1,8 metreye gelmişti. Ana oyun
sahnesi ve oyuncunun doğuş noktası korunuyor. Yalnız RoadValley_NPC10.rtp için
arka ve yanlara yayılan on rota kullanılıyor. AB ve sound önceki rotaları saklar.
Önceki NPC10 kopyası .npc10_before_perimeter klasöründedir.

Yeni dağılımın 44 ayağı için game.navigation sample ve find_path başarılı oldu.
Yeniden yüklemede on başlangıç valid, en yakın üye 07 yaklaşık 14,1 m uzakta.
Mevcut derlemede 100 örnek boyunca 10 m içindeki tepe sayı 2. 01 ve 07 rotadan
ayrıldı. Tur lost durumuna geçti. Yeni tur yüklendi ve game.state pause ile durduruldu.

### Yeni kaynak davranışı ve kabul

- Grup içindeki açık npc_duty:patrol seçimi rotayı korur. İlk gözlemci için yerel
  hareket ve duruş kullanılır. Ses, son bilinen konum veya boş görev noktası bu üyeye
  yürüyüş hedefi vermez. Rütbe devri devam eder. Tümü açık devriye ise boş noktaya
  otomatik ziyaret olmaz. Otomatik ziyaret ve araştırma için auto veya scout bırak.
  Açık devriye üyesi bulunan grupta aynı anda bir üye görsel tepki görevini alır.
- Entity Inspector Team & Assignment ile veya Studio'da Playtest dışında
  game.components authored.patch üzerinden tags alanını düzenle. Mevcut grup
  adı ve diğer etiketleri koru. Python game.npc ve IPC game.npc set_goal işlemi
  entity ve goal ile rotadan çıkış emri verir. clear_goal veya varış rotaya döndürür.
  Geçersiz hedef normal set_goal doğrulamasından geçemez.
- Player ve Studio x64 Release artımlı derleme sonrası ana NPC10 kopyasını aç.
  Ayrı terminalde python -B scripts/test/check_npc_duty.py --live çalıştır.
  decision.team.route_only tüm dış üyelerde true olmalı. defending en çok bir
  canlı üyede true olmalı. Bu üyede reason defend_sector ve has_move_goal false
  beklenir. Eski chase durum adı tek başına yürüyüş anlamına gelmez.
- Oyuncu kapsülü hazır olduğunda NPC adımı ve uyanma inişi oyuncu alanını kontrol
  eder. Yatay sınır yarıçapların toplamına açık devriyede 1,85 m, diğerlerinde
  0,85 m pay ekler. Oyuncu kendisi yaklaşabilir. İç içe ajanlar ayrılabilir.
  Hazır kapsül yoksa NPC-NPC kontrolü sürer. Dar geçitte durarak ve yürüyerek
  NPC'nin oyuncuyu sürüklemediğini denetle. game.npc status player_rejected_probes
  son NPC adımında reddedilen adayların sayısıdır. Yakın dövüş darbesi eklenmedi.

## 12. NPC10 duruş, ses ve oyuncu nefesi

- Devriyede NPC'nin kendi yürüyüşü için §11'deki kapsül payı ile tasarımcının
  `stop_distance` değerinden büyük olanı kullanılır. NPC10 dış grubunda bu 6,5 m.
  Başlangıç düzeltmesi kapsül payını korur. Oyuncu yaklaşırsa karakteri geri itmez.
- Yüzüstü animasyona geçiş için açık alanda izin verilmez. Durağan karakterde
  güncel bir çevre engeli kaydı gerekir. Giriş eşiği 15 m, çıkış eşiği 12 m.
  Başlamış geçiş bitirilir. Bu kurallar çalışma zamanında uygulanır.
  `game.npc` status ile `animation.prone_eligible` alanını kontrol et.
- 13 NPC aynı oyuncu kaydını ve `son_sinyal.player_fire` efektini kullanır.
  Kaynaklar NPC'lere ayrı bağlanır. İlk 10 m içinde mesafe zayıflaması yoktur.
  Oyuncu adım kazancı yarıya indi. NPC çarpanı aynı toplam kazancı sağlar.
- Oyuncuya `breathing` etiketi eklemek nefes olayını etkinleştirir.
  `character.breath` olayında target oyuncu, other cold veya warm, value efor,
  position buhar çıkışıdır. `game.rules_v2` ile ses ve buhar ayrı bağlanır.
  `breath` sentezi dört varyantla kullanılır. Mevcut düşük kalite steam efekti
  yalnız soğuk nefeste çalışır. Efekt çizilmeyen platformda ses bağımsız kalır.
- Oyuncu hareketi ve varsa stamina kaynağı eforu belirler. Hareket artışı 3 s,
  toparlanma 8 s zaman sabitine sahiptir. Ortam sıcaklığı saniyede iki defa
  okunur. 5 °C altında buhar başlar, 7 °C ve üzerinde biter. Geçersiz sıcaklık
  için 15 °C kullanılır. Duraklatınca sayaç ilerlemez. Ölü veya hazır olmayan
  oyuncu olay üretmez.
- Python ve IPC üzerinden `game.session` status çıktısındaki `breathing` alanı
  active, temperature_c, cold, effort, interval_s ve exhales değerlerini verir.
  `audio_cues.status` ses bütçesini gösterir. NPC10 için 4.046.976 bayt beklenir.
- x64 Release sonrası NPC10'u açıp en az 5 saniye çalıştır. Ayrı terminalde
  `python -B scripts/test/roadvalley_npc_audio.py --live` çalıştır. Koşu ve
  dinlenmede aralığı karşılaştır. Soğukta buharı, sıcakta yalnız sesi, duraklatmada
  sabit sayacı denetle. 10 m açık alanda yüzüstü giriş olmamalı. Birden çok
  NPC duyulurken ses yönünü, seviyesini ve olası kırpılmayı kulaklıkla denetle.

### Nefesin çıkış noktası ve rüzgâr

Birinci kişide çıkış gözden 5,4 cm önde, efor 0,4 altında 4,9 cm aşağıda,
daha yüksek eforda 7,7 cm aşağıdadır. Üçüncü kişide göz konumu kapsülden
tahmin edilir. Yüz kemiği gerekmez. Olayın normal alanı çıkış yönüdür.
Steam ve olay konumu kullanıldığında beş yumuşak bölüm tek çizimde dağılır.
Atmosfer rüzgârı kademeli etki eder. Eylemin wind değeri yerel akım ekler.
Normal steam efektleri ve sahne dosyası değişmedi.

Python ve IPC üzerinden game.effects preview için action.kind steam,
action.position $position, event.type character.breath, event.normal sıfır
olmayan yön ve event.value 0–1 arası efor olmalıdır. Geçersiz yön
vfx_invalid_breath_direction döndürür. game.effects status altında
vfx.active içindeki breath_drift_mps, rüzgâr ve yerel akımın bileşkesidir.
Sabit hava koşullarında açık NPC10 üzerinde en az bir nefes sonrası
`python -B scripts/test/roadvalley_npc_audio.py --plume` ile kontrol et.
Başını çevirirken bulutun havada kalmasını, koşarken geride dağılmasını ve
yakın yüzeylerde derinlik geçişini ayrıca gözle kontrol et. Derinliksiz
çizim yolunda yüzey kesişiminde yumuşatma yoktur.

## 13. Ortak oyuncu nefesi

Studio içinde Game Design → Player Breathing kartını aç. Enable breathing ve
Apply breathing ile profil kaydedilir. Oyuncu kontrolcüsü hazır olmalıdır.
İlk uygulama eksik ses ve yoğunlaşma kurallarını kurar. Mevcut character.breath
bağları korunur. Yeni projelerde üç varyantlı breath sesi 518.400 bayt tutar.
Ses bütçesi yetmezse Game Audio Cues kartında varyantları azaltıp tekrar uygula.
Ses düzeyi ve önizleme audio.cue kullanan kurallara uygulanır. Özel audio.play
kayıtlarının kendi kaynak ayarları geçerlidir. Ses ve buhar ayrı kısılabilir.

RTP içinde game_design.breathing isteğe bağlıdır. Profil yoksa eski player
breathing etiketi etkinleşmeyi belirler. Açık bir profil etikete göre önceliklidir.
Kontrolcü hızı yürüyüş ve koşu hızlarına göre ölçülür. Stamina varsa yorgunluk
alt sınırını belirler. Dinlenme, yürüyüş ve koşu aralıkları 4,25 / 3,25 / 1,9 s.
Sıcaklık aralığı en fazla 0,45 s kısaltır. Efor artışının zaman sabiti 2,2 s,
toparlanmanın varsayılanı 8 s. Duraklatmada simülasyon zamanı ilerlemez.

Python `rt.game.session(operation, config)` ve IPC `game.session` ortak işlemleri
kullanır. Örnek Python çağrıları aşağıdadır.

```python
profile = rt.game.session("breathing.status")["profile"]
profile.update(enabled=True, gain=0.55, depth=0.85)
rt.game.session("breathing.configure", profile)
rt.game.session("breathing.preview", {"profile": profile, "effort": 0.4})
print(rt.game.session("status")["breathing"])
```

Configure yalnız Studio'da Playtest kapalıyken kısmi ayar kabul eder.
enabled ve vapor boolean. idle_s ≥ walk_s ≥ run_s, her biri 1,2–12 saniye.
gain 0–1, depth 0,2–1,5, recovery_s 1–30, cold_c −30–20. Önizleme eforu
0–1 arasındadır ve ılıman hava kullanır. Tanınmayan alan, geçersiz tür veya
aralık değişikliği reddedilir. Durum motion, speed_mps, effort, interval_s,
depth, gain_scale, temperature_c, cold ve exhales alanlarını içerir.

Kabul için dar ve geniş panelde normal ve yüksek UI ölçeğinde fare ve klavyeyle
alanları düzenle. Rest, Walk ve Run önizlemelerini karşılaştır. Geçersiz sıralama,
Revert draft, Apply, Undo, Redo ve RTP yeniden açılışını denetle. Boş projede
iki kez Apply sonrası tek ses ve tek buhar kuralı beklenir. Eski NPC10 kayıtları
korunmalı. Test projesinde `python -B scripts/test/rt_breathing_ipc.py --edit`
ile geçmişi doğrula. Playtest'te sabit duruş → yürüme → koşma → duruş sırasında
motion ve gain_scale izle. Duvara dayanırken sürekli koşu eforu oluşmamalı.

## 14. NPC10 yol girişi, tempo ve hacimsel nefes

Yalnız ana NPC10 test kopyasının başlangıcı [2.69, 3.25, 122] konumuna,
21,5 derece yöne taşındı. Player'da zemine oturan yükseklik 3,191 m.
İlk 10 saniyede ve 2 saniye ileri yürüyüş sonrasında 13 NPC'de toplam
atış sıfırdı. A/B, ses kopyası ve RoadValley.rtp korunuyor.

Oyun tasarımında `game.components` üzerinden `npc_cadence:varied` etiketi ve
sonlu kaynak maliyeti birlikte kullanılır. NPC10 her NPC'ye yenilenmeyen
36 action_points veriyor. Tekli ve kısa seri olaylarının her biri bir puan
tüketir. Son çeyrekte tekrar planlanmaz. Sıfırda otomatik olay durur.
Kaynak tanımı ve etiketi olmayan karakterlerin temposu değişmez.
`game.combat` status içindeki series planlanan seri sayısıdır. pending_repeats
kalan tekrarı gösterir. Oyunun koşulları kaybolursa bekleyen tekrar iptal edilir.
Kaynak bakiyesi `game.components` status içindedir. Oturumun başında
`python -B scripts/test/roadvalley_npc_entry.py --live`, seri oluştuktan sonra
`python -B scripts/test/roadvalley_npc_entry.py --series` ile kontrol edilir.

PC raster yolu 44³ RGBA8 geçici alanı paylaşır. GPU'da her kare rüzgârla
taşınan hacim için kıvrımlı yoğunluk üretilir. NPC10 düşük ayarında 12 örnek,
yük altında en çok 8, küçük ekranda kapladığı alan azsa 6 örnek kullanılır.
Android analitik çizimi korur. Gaz çözücü açılmaz. Yeni Release ile yakın
planda görünümü ve GPU kare süresini buhar açık ve kapalı karşılaştır.
Sentezde periyodik titreşim kaldırıldı. Üç hızda sesin doğallığını dinle.

### 15. Nefes geçiş maliyeti ve birinci şahıs derinliği

Değişiklik öncesi NPC10 Player'da sabit kamera ile 23 saniyede altı tam soluk
ölçüldü. Soluk başlangıcını içeren IPC örnek aralıkları 144–190 ms idi.
Bunlar tek kare süresi değildir. Bitişte raster.drain.vfx_prepare her seferinde
bir kez arttı ve 24,6–32,9 ms bekledi. Çizim sırasında bildirilen alan 442.368
bayt, aralarda sıfırdı. Sabit 7 FPS düşüş bu örnekte doğrulanmadı.

Yeni yolda canlı soluk kaynakları son çizimden itibaren 14 saniye tutulur.
game.effects status içinde vfx.gpu_cached true iken alan ayrılmıştır, yeniden
çizim istenmez. Hedef değişiminde normal güvenli bekleme ve bırakma uygulanır.
Yalnız birinci şahıs nefesinde yakın modelin küçültülmüş derinliği, en çok
10 cm içindeki derinliklerden tahmin edilir. Bu bir nesne maskesi değildir.
Yakın duvar, eğilme, kamera dönüşü ve üçüncü şahıs geçişini görsel olarak denetle.

Yeni Release Player ön planda ve kamera sabitken ilk nefes sonrası ayrı süreçte
`python -B scripts/test/probe_breath_frames.py --verify` çalıştır. Diğer efektler
olmayan örnekte her nefes arasında kaynak yeniden kullanılmalı, ek VFX beklemesi
olmamalıdır. İlk kurulum ve uzun aradan sonraki ilk kare ayrıca ölçülmelidir.
