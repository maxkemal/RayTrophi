# Fiziksel iskelet animasyonu

12 Aralık 2026 · PC öncelikli çalışma planı

Karaktere bağlı, çalışma sırasında açılan bir profil kullanılır. Varsayılan durumda klip,
NPC durum makinesi ve sahne verisi değişmez. R-07 modelini ve klip seçimini diğer ajan
yönetir. Motor tarafında oyun adı veya kemik adı varsayılmaz.

## Sonraki oturum • R-07 bölgesel hasar

12 Aralık 2026, Player 16.10.59. Kullanıcı robotların oyun sırasında devrildiğini,
bazen tamamen ters döndüğünü bildirdi. Kapanış klibinin son kare düzeltmesini koruyun.
Öncelik R-07. Yeni insan NPC denemesi bundan sonra değerlendirilebilir.

1. **Aşırı dönüşü düzeltin.** `author_recovery_bots.py` içindeki `configure_topple`
   ve RTP'deki iki `-topple` kuralını birlikte inceleyin. Oyun içi isabet ile
   yalnızca sağlık olayının tetiklendiği koşuları karşılaştırın. İtkilerin
   üst üste binip binmediğini ölçün. Bu henüz doğrulanmış bir neden değil.
   İki robotta farklı devriye konumları ve yönlerinde en yüksek eğimi, dönüş
   hızını ve durulduktan sonraki pozu kaydedin. Takla ve baş aşağı kalma
   `rt_probe_physical_animation_death.py` tarafından da yakalanmalı.
2. **İsabeti doğru parçaya bağlayın.** Mevcut `character.hit` olayından dünya
   konumu ve yönünü izleyin. `PhysicalAnimation.cpp` içindeki en yakın kemik
   seçimini gerçek isabetlerle doğrulayın. Mevcut geçici profilin normal oyun
   açılışında etkin olduğunu varsaymayın. Gerekirse kemiklere bağlı basit
   çarpışma hacimleri kullanın. Sağ ve sol kolu, gövdeyi ve kafayı ayrı sınayın.
3. **Yerel tepki ve hasar ekleyin.** Hafif isabette ilgili kol darbe yönünde
   geriye gidip sönümlenerek klibe dönsün. Gövdeye sınırlı tepki aktarılsın.
   Parça dayanıklılığı ile robotun toplam sağlığını ayrı izleyin. Bir isabeti
   bir kez sayın. Diğer kol ve ikinci robot etkilenmemeli.
4. **Kopmayı ayrı durum olarak uygulayın.** Dayanıklılığı tükenen kolu güncel
   eklem pozundan ayırın. Bağımsız fizik gövdesine hızını aktarın. Eski görsel
   ve çarpışma hacmi aynı anda devreden çıkmalı. Klip değişimi, ölüm veya ikinci
   isabet parçayı geri getirmemeli ya da çoğaltmamalı. Yeniden başlatmada temizleyin.

Bu işler henüz uygulanmadı. Ortak motor kodunda robot adı sabitlemeyin. Profil ve
parça eşlemeleri sahne verisinde kalsın. Betik ve IPC aynı servisi kullanmalı.

## Aşamalar ve kabul ölçütleri

### İkinci tur • tek derleme planı

1. Kapanış klibinde son kareyi hem Ozz hem klasik denetleyicide tut. Kırılabilir gövdeyi geri sararken özgün hareket tipini koru.
2. Fizik düşüşü boyunca yürüyüş saatini ve NPC hareketini durdur. Fizik zamanı akmaya devam etsin.
3. Kalkışta taşıyıcı yüzeyi ve baş üstü boşluğunu denetle. Boşlukta bekle, geçerli zeminde kademeli toparlan.
4. İsteğe bağlı kol zincirleriyle düşüş yönüne uzanmayı ve dizlerden doğrulmayı dene. Eski profilleri koru.
5. Platform, boşluk, destekli düşüş ve ölüm son karesi için testleri hazırla. Kaynak ve çevrimdışı kontrollerden sonra tek x64 Release turu yap.

| Adım | Uygulama | Kabul deneyi |
|---|---|---|
| P1 | Graph, Ozz ve Controller değerlendirmesinden sonra aynı karaktere ait eklem düzeltmesi. | İki karakterden yalnızca seçileni değişir. Duraklatma pozu korur. Sıfırlama ana poza döner. |
| P2 | Kemik adı veya dünya noktası, yön, sınırlı şiddet, üst eklemlere azalan etki. | Aynı noktada zıt yönler zıt dönüş verir. Tekrarlı darbeler limiti aşmaz. 30/60/120 Hz sonuçları karşılaştırılır. |
| P3 | Ayak zinciri, destek zemini ve engel sorgusu. | Düz zeminde ayak kayması, basamakta diz yönü ve desteksiz ayakta uzama ölçülür. Kendi gövdesi engel sayılmaz. |
| P4 | Destek kaybı, takılma, toparlanma ve düşme kararı. | Duvar önünde tek temas sürekli tökezleme üretmez. Yavaş temasta kurtarır. Düşüşte navigasyon ilerlemez. |
| P5 | Jolt eklem gövdelerine poz ve hız devri. | Düşüşte ilk kare sıçramaz. Zemin teması korunur. Sıfırlamada tüm fizik kaynakları bırakılır. |
| P6 | Eklemlerde hedef poza dönüş ve kontrollü kalkış. | Yüzüstü ve sırtüstü durumlar, dar alan, kalkış iptali ve hareket denetiminin geri verilmesi sınanır. |

## Çalışma sırası

1. Önce P1–P2 ile iskelet ve dünya uzayı eşlemesini doğrula. Aynı çekirdek üzerinden
   Python ve IPC erişimi, otomatik olaylar ve tekrarlanabilir test sağla.
2. P3–P4 için iki bacak zincirini açıkça bağla. Yürüyüş klibi, ayak temas evresi,
   hareket isteği ve gerçek ilerleme ayrı girdilerdir. Navigasyon reddi tek başına düşüş değildir.
3. P5–P6 için eklem yönleri, kütleler ve sınırlar profilde tanımlanır. Fiziksel kontrol
   sırasında tek bir kök sahibi olmalı. Kurtarma alanı boş değilse ayağa kalkma ertelenir.
4. Ortak kaynak kayıtlarını ve çevrimdışı kontrolleri toplu gözden geçir. Windows x64
   Release derlemesi kullanıcıya ait. Ara derleme yok. Son doğrulamada Studio ve Player
   aynı kayıtla, önce tek sonra çoklu karakterle karşılaştırılır. Her aşamada kare maliyeti,
   etkin gövde sayısı ve geçici bellek ölçülür. Android'de önce temel poz yolunu koru,
   pahalı çözücüleri ölçüme göre etkinleştir.

Bir aşamanın kaynakta bulunması canlı kabul testlerinin geçtiği anlamına gelmez.

## 12 Aralık 2026 teslim kapsamı

[API sözleşmesi ve hata kodları](PHYSICAL_ANIMATION_API.md) dört işlemi açıklar.
Profil oturuma aittir. Sahneye otomatik kayıt yapılmaz. Son Sinyal'deki iki R-07
paletlidir. İki bacaklı deneyde Wiezzorek kullanılır.

| Adım | Kaynaktaki ilk sürüm | Canlı kontrolde aranacak sorun |
|---|---|---|
| P1 | Üç poz yolunun ortak çıktısında eklem ve alt ağaç düzeltmesi | Klip değişirken veya duraklatırken poz birikmesi |
| P2 | En yakın ağırlıklı kemik parçası ya da doğrudan kemik, iki üst ekleme kadar sönümlü yay | Kutudaki temas noktasının görsel uzuvdan uzak olması |
| P3 | İki doğrudan bacak zincirinde zemin yüksekliği ve kaval yönü çözümü, öne ayak sorgusu | Basamak kenarı, düz diz, hareketli platform ve taban kayması |
| P4 | Ayak destek alanına göre kalça öngörüsü, gerçek engel teması, bekleme süresi ve denge kaybı | Aynı engelden yinelenen tepki veya normal yürüyüşte yanlış düşüş |
| P5 | Ayrı Jolt dünyasında tanımlı düzlem, küreler ve menteşeler, önceki pozdan hız devri, 120 Hz fizik | Eklemlerde başlangıç sıçraması, küre örtüşmesi veya zemin sapması |
| P6 | Menteşe motorları, hedef pozda boşluk sorgusu ve 0,8 saniyelik klibe dönüş | Dar alanda bekleme, hareketin erken başlaması, klibe ani sıçrama |

**Sınırlar.** Düşüş görsel iskeleti etkiler. Ana kinematik gövde yerinde kalır.
Odadaki eşya ve duvarlar uzuvları fiziksel olarak durdurmaz. Düşüşün ayrı Jolt
düzlemi zeminsiz alanda da bir alt sınır oluşturur. Kalkış sahne desteği gerektirir.
Destek hiç gelmezse karakter ragdoll durumunda kalır ve düşüş bütçesinde bir yer
tutar. Yüzüstü ve sırtüstü için ayrı kalkış klipleri, hareketli platform takibi
ve çok eksenli omuz motorları henüz yoktur. Kol motorları ilk 0,38 saniyede
yönlü tepki verir. Kalkışta gövde önden doğrulur, yükselen kalçanın ayaklarda
oluşturduğu yükseklik farkı iki bağlantılı diz çözümüyle azaltılır.
NPC hareketi ve yürüyüş saati fiziksel devrin sonuna kadar bekler. Açık zaman
atlamaları ve grafiğin dışarıdan verilen zaman girişi kendi yetkisini korur.

Her etkin düşüş kendi Jolt geçici belleğini ayırır. İlk eşzamanlı düşüş sınırı PC'de iki,
Android'de birdir. Sınır dolduğunda yerel tepki korunur. Bu bütçeler ölçüm öncesi başlangıç
değerleridir. İki platformda da çalışma zamanı performansı henüz ölçülmedi.

## Toplu doğrulama

İkinci turda `FractureComponent` düzeni değişti. Kullanıcı tek x64 Release
tam derleme turunda Studio ve Player'ı birlikte yenilemeli. Eski Studio ile
Son Sinyal'i kaydetmeyin. Aşağıdaki kontroller yeni sürüm için canlı kabul bekliyor.

- Geçici Son Sinyal kopyasında iki nöbetçinin hareket tipi açılışta, kırılma
  sonrası geri sarmada ve kaydet/aç sonrasında `Kinematic` kalmalı.
- Aşağıdaki R-07 profil testlerinden sonra ayrı Player oturumunda
  `python -B scripts/test/rt_probe_physical_animation_death.py --player` çalıştırın.
  Bu test oyun oturumunda ölüm olayını tetikler. Gövde devrilirken kafa ve gövde
  eklemlerinin ebeveyne göre son pozunu ölçer. Doğu robotu için aynı komuta
  `--entity ss_sentry_east --character 9 --shutdown-clip 9_Shutdown` ekleyin.
  Sonrasında sahneyi yeniden açın.
- [Wiezzorek parkurunu](SON_SINYAL_PLAYER_20261212.md) yeni betikle tekrar kurun.
  Önceki ölçümler eski sürüme aittir. Yeni testte her iki parkurda da adım,
  sendeleme, kol tepkisi, düşüş ve desteksiz bekleme aranır. İkinci platforma
  yürüyüş klibiyle havadan geçiş başarısızlıktır. Betik ayrıca zeminde kontrollü
  düşüş başlatır, yürüyüş saatinin durup kalkıştan sonra ilerlediğini sınar.

1. Yeni Player'da Son Sinyal'i başlatın. Oyun akarken depo kökünde ayrı bir
   terminalden aşağıdaki ilk iki komutu sırayla çalıştırın. Her deneme kurduğu
   profilleri sonunda kaldırır. Studio Playtest için `--player` seçeneğini çıkarın.

   ```powershell
   python -B scripts/test/rt_probe_physical_animation_r07.py --player
   python -B scripts/test/rt_probe_physical_animation_r07.py --player --fall --ground-y 0
   ```

2. İlk denemede batı nöbetçisinin başı tepki vermeli, doğu nöbetçisinin
   açı durumu değişmemeli. İkinci denemede gövde devrilirken hareket durmalı,
   kalkıştan sonra devriye sürmeli. Deneme takılırsa `status.diagnostic` alanına bakın.
3. Normal oyun için aşağıdaki etkinleştirme komutunu kullanın. İkinci komut
   iki nöbetçinin profilini kaldırır. Yalnızca bölgesel tepki istenirse
   etkinleştirme komutundan `--ground-y 0` çıkarılabilir.

   ```powershell
   python -B scripts/test/rt_probe_physical_animation_r07.py --player --enable-only --ground-y 0
   python -B scripts/test/rt_probe_physical_animation_r07.py --player --disable
   ```

4. İki bacaklı denemede `rig.list_bones` üzerinden iki gerçek kalça–diz–ayak
   zinciri seçin. `legs` ile birlikte doğru `sole_m` ve `target` girin. Düz
   zeminde destek sayısını, basamakta diz bükülmesini ve engelin kaldırılmasından
   sonra düz yürüyüşe dönüşü kontrol edin. Sahne fiziği yoksa
   `ground_query_unavailable` beklenir. Düşme için ayrıca `links` ve `ground_y` gerekir.
5. 30, 60 ve 120 Hz'de aynı profilde zıt yönlü darbeleri, ani duraklatmayı ve
   düşüş ortasında `reset` işlemini tekrarlayın. CPU süresi ve bellek farkını
   profil kapalı, yalnız yay, iki bacak ve etkin düşüş için ayrı kaydedin.

Çevrimdışı denetimler `python -B scripts/test/test_physical_animation_offline.py -v`,
`python -B scripts/audit_ipc_capabilities.py` ve
`python -B scripts/gen_player_android_cmake.py --check` ile tekrarlanır.
Yay testi analitik referansı, istemci testleri sahte IPC yanıtlarını kullanır.
