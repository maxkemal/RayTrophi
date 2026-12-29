# Character Studio • Kas, tendon, fasya ve yağ dokusu

> **Durum:** AKTİF — arka plan ve ölçümler. Güncel sıra ve iş paketleri: [ANATOMY_WORK_PACKAGES.md](ANATOMY_WORK_PACKAGES.md); 1B.3–1B.8 sırası orada değişti.

**29 Aralık 2026 · 1B.2 at arka bacak prototipi WebGL'de.** İlk C++ kas çekirdeğinin
yerel derlemesi ve C++/Python karşılaştırması bekliyor. Yeni anatomi çalışması
Python ve WebGL'de kalır. Studio ve Player bağlantısı 1B.8 sonrasında değerlendirilir.
Hedef, aynı rig animasyonuna kas hareketi, deri altı kayma ve yumuşak doku tepkisi eklemek.
İlk doğrulama modeli at. Diğer dört ayaklılara geçişte tür başına ayrı profil kullanılacak.

Referanslar [HêzFX kas iş akışı](https://www.linkedin.com/posts/shirzad-bahrami_creaturefx-physics-animation-activity-7500950605121757184-sxbn)
ve [fasya örneği](https://www.linkedin.com/posts/shirzad-bahrami_hezfx-creaturefx-vfx-activity-7506014885944860673-VYR_).
Aşağıdaki yöntemler ve performans hedefleri RayTrophi için öneridir.

## Mevcut sistem ve veri akışı

- `RayTrophiStudio/assets/characters/bodies/horse.json` içindeki 37 kabartı kaydı kemik
  çıkıntılarını ve çukurları da kapsar. `BodyCage.cpp::sculpt` bunları üretim sırasında işler.
  Şablonun statik ayrıntıları korunur. Animasyon yalnızca dinlenme pozuna göre fark ekler.
- Rig/IK → güncel kemik matrisleri → kas katsayıları → dinlenme yüzeyinde düzeltme →
  dört ağırlıklı skinning → normal ve teğetler → tüy kökleri, raster ve RT güncellemesi.
  Poz değiştiğinde her zaman özgün yüzeyden başla. Önceki kareyi tekrar deforme etme.
- Studio'da tek geometri kaynağı düz `TriangleMesh` ve DNA SoA. Jolt yumuşak gövde
  yazıcısı ile skinning aynı konum tamponuna ayrı ayrı yazmamalı. Sonraki fazlarda
  fizik sonucu ortak deformasyon adımına girer. Profil eksikse eski skinning korunur.
- Faz 2 için poz değerlendirmesi, Faz 3 için hacimsel kafes ve bağlantılar gerekir.
  Faz 4 ve 5 bu kafeste maske ve kayma üretir. Faz 6–7 aynı bağlama verisiyle
  sinematik çözümü ve taşınabilir oynatmayı doğrular.

## Faz 1 — At üzerinde prosedürel kaslar

### 1A • Referans uygulama ve tekrar üretim

`RayTrophiStudio/assets/characters/tissues/horse.json` v1 profili triceps, pectoral,
gluteal, biceps femoris ve quadriceps gruplarını sağ ve solda ayrı sürer.
`origin` ve `insertion` kemik adlarıdır. `{side}` alanı left/right ile değiştirilir.
Yüzeydeki `from/to` uçları yaklaşık bağlantılardır. Veteriner anatomisi doğrulanmış değildir.

`scripts/character/muscle_pose.py` her uç için dinlenme noktasını ilgili skin matrisiyle taşır.
Kısalma oranı `s = 1 − L/L0`. Etki `tanh(5s)`, uzama yönünde bunun %35’i kullanılır.
Yarıçap ve eksen boyunca yumuşakça azalan maske, köşe normalinde `peak_mm` kadar
yer değiştirmeyi sınırlar. Çakışan maskelerin toplam üst sınırı 25 mm’dir.
Kasılma yalnız geometriden tahmin edilir. İzometrik kasılma, tendon ve fiziksel hacim
koruması henüz yoktur. WebGL önizlemesi seyrek konum ve yaklaşık normal farklarını
kullanır, örnek kareler arasında katsayıları doğrusal harmanlar.

Depo kökünde Python, NumPy ve SciPy ile çalıştırın. Atın eski sürümü için
`--legacy` eklenebilir. Bu durumda SciPy gerekmez.

```powershell
python -B scripts/test/check_horse_muscles.py
python -B scripts/test/check_horse_correctives.py
python -B scripts/character/body_viewer.py RayTrophiStudio/assets/characters/bodies/horse.json --muscles --clips walk trot gallop sprint kick --out "$env:TEMP/rt_user_horse"
```

Çıktıdaki `viewer.html` dosyasını WebGL 2 destekli tarayıcıda açın. Dörtnal 23/48
karesinde **Kalça** ile yakınlaşın. **A · Önce** eski kas ve skinning sonucunu,
**B · Sonra** düzeltmeyi gösterir. **Kas etkisi** iki sürümde de ayrıca kapatılabilir.
**Etki haritası** yalnız kas ofsetini gösterir ve 6 mm'de doyar. A'da dinlenme
uzayında, B'de pozda ölçülür. Hacim değerleri seçilen örnek kareye aittir.
`--muscles` verilmezse standart görüntüleyici çalışır.

### Derlemesiz hareket incelemesi

Yukarıdaki beş klipli çıktıdan bağımsız MP4, yakın plan PNG ve video içeren
`at-inceleme.html` üretmek için aşağıdaki komutu kullanın. Bu Windows inceleme
betiği NumPy, ModernGL, Pillow, imageio-ffmpeg, Segoe UI ve OpenGL 3.3 kullanır.

```powershell
python -B scripts/test/render_horse_muscles.py "$env:TEMP/rt_user_horse/viewer.html"
```

Üstte tüm gövde, altta aynı kameradan kalça karşılaştırması var. Her iki tarafta
kaslar açık. Video 12 ayrı poz/sn hızında oynar. WebGL özgün klip sürelerini kullanır.
Eski `--legacy` çıktısıyla video ilk kas açık/kapalı karşılaştırmasını üretir.

### 1C öncesi Python deneyi • Kalça ve hacim

`horse_correctives.py` kalça açısına göre üst bacağın pelvisle ilişkisini düzenler.
8.255 köşelik bölgede döndürülmüş kenarları seyrek bir denklem sistemiyle yüzeye
uydurur. Hacim hatasını aynı bölgede yumuşatılmış hacim gradyanı ile azaltır.
Kas maskeleri bağlantı ekseninde daha fazla yayılır. Sol ve sağ ayrı tutulur.
WebGL için poz düzeltmesi 0,02 mm, kas ofseti 0,2 mm adımla paketlenir.
Her iki yüzeyde normaller pozdan yeniden hesaplanır. Bu deney v1 profiline ve
C++ çekirdeğine dokunmaz. Hesaplama Python'da önceden yapılır.

| Klip | En düşük gövde hacmi A → B | Kalçada sıkışan yüz-kare sayısı A → B |
|---|---:|---:|
| Yürüyüş | %94,75 → %99,36 | 327 → 78 |
| Tırıs | %93,32 → %99,25 | 1.737 → 203 |
| Dörtnal | %84,34 → %98,95 | 4.810 → 432 |
| Sprint | %80,76 → %98,87 | 7.792 → 1.629 |
| Tekme | %83,68 → %99,16 | 3.182 → 336 |

241 karede dinlenme alanının %30'undan azı kalan kalça yüzleri her karede sayıldı.
Toplam 17.848 → 2.678. Hacim bütün kapalı yüzeyin işaretli hacmidir. Kas bazında
koruma ya da çarpışmasızlık garantisi vermez. WebGL'de dörtnal 23/48 ve tekme 11/49
katlanması azaldı. Sprint 32/48'de kalça altında kıvrım kalıyor. 1C öncesinde bu
pozda rig açıları, yerel hacim ve iç içe giren yüzler ayrıca incelenmeli.

### İlk ölçüm • 23.002 gövde köşesi

| Klip | Kare | Skinning sonrası en büyük fark | En düşük hacim oranı kapalı / açık |
|---|---:|---:|---:|
| Yürüyüş | 48 | 7,70 mm | %94,71 / %94,75 |
| Tırıs | 48 | 9,17 mm | %93,27 / %93,32 |
| Dörtnal | 48 | 11,46 mm | %84,29 / %84,34 |
| Sprint | 48 | 11,84 mm | %80,73 / %80,76 |
| Tekme | 49 | 11,52 mm | %83,59 / %83,68 |

Tüm karelerde aynı üçgenlemenin işaretli hacmi dinlenme hacmine bölündü.
Bu metrik yerel kas hacmini ölçmez. Görüntüleyicinin konsol özeti kareleri seyrek örnekler.
Sprintteki yaklaşık %19 kayıp temel skinning yolunda da var. Omuz ve kalçadaki
ağırlık geçişlerini ve eklem bükülmesini ayrı incele. Etkiyi büyüterek kaybı gizleme.

### 1B.1 • C++ çekirdeği ve tarihsel at kabul testi (korunan kanıt)

`Animation/MusclePose.h` ve `Animation/MusclePose.cpp` iki Windows projesine
eklendi. Modül sahneden bağımsızdır ve tür adı içermez. Atın v1 profili ve seviye 2
gövdesiyle ilk kullanım sırası aşağıdadır.

1. `loadProfile` açık dosya yolundan JSON okur ve üst düzey şemayı doğrular.
   Geçersiz dosya önceki profili temizler. Yükleme başarısızsa eski bağlamayı kullanma.
2. Karakter başına bir `Binding` tut. `ensureBound` çağrısına rig, `RigBody::Part`
   içindeki Body, gövde belgesi, profil ve dört revizyonu ver. Rig sırası veya
   dinlenme pozu, kafes/normal dizisi, ağırlıklar ya da profil değiştiğinde sahibi
   ilgili sayacı artırır. Aynı revizyonlarda maske yeniden üretilmez. `bind` her
   zaman yeniden kurar. Hatalı bağlama önceki sonucu temizler.
3. `evaluate` rig ad sırasıyla her kemik için ters bağlama dönüşümünü içeren,
   satır sıralı 3×4 matris alır. Birim metre. Katsayılar profil sırasıyla sol/sağ
   çiftlerdir. `Result::points` yalnız `indices()` sırasındaki **mutlak** konumlardır.
   İlk değerler her karede dinlenme yüzeyinden gelir. Bunları ikinci kez toplama.
   Eski revizyonda `stale_binding` döner ve çıktı boşalır. Yeniden bağlamadan devam etme.
4. Python referansındaki 23.002 köşeden ağız ve burun ayrıldığında 19.857 Body
   köşesi kalır. Bunların 914'ünde 934 sıfırdan farklı kas ağırlığı bulunur.
   Bu değerler ölçümdür, çekirdek içinde sabit sayı olarak kullanılmaz.

**Doğrulama**
Depo kökünde `python -B scripts/test/check_muscle_pose_port.py --self-test` komutu
karşılaştırıcıyı sentetik sonuçlarla sınar. 242 poz ve iki kasıtlı hata testi geçti.
`scripts/test/check_horse_muscles.py` içindeki sekiz referans testi de geçti.

Windows x64 Native Tools terminalinde kullanıcı `scripts\test\build_muscle_pose_port.bat`
komutunu çalıştırır. Betik bağımsız `tests/muscle_pose_port.cpp` testini derler ve
Python ile karşılaştırır. Studio açılmaz. Test, eksik kemik, yinelenen kas, geçersiz
sayı, sıfır uzunluk, eski revizyon ve yeniden bağlama işlemlerini de denetler.
Başarı ölçütü `PASS muscle pose parity`, dinlenme + 241 hareket karesi, aynı köşe
kümesi, en fazla 0,05 mm konum ve 1e-8 katsayı farkıdır. Bu sonuç henüz ölçülmedi.
Ardından Studio ve Player x64 Release artımlı derlemelerinde yeni kaynak kaydını doğrula.

### 1B.2 • Atın arka bacak iskeleti

Depo kökünde NumPy ve SciPy ile yeniden üretim

```powershell
python -B scripts/test/check_anatomy_horse.py
python -B scripts/character/body_viewer.py RayTrophiStudio/assets/characters/bodies/horse.json --muscles --anatomy --clips walk trot gallop sprint kick --out "$env:TEMP/rt_user_horse"
```

**anatomy.html** ayrı açılır. **viewer.html** aynı kliplerin önce/sonra yüzey
karşılaştırmasıdır. Şablonlar model verisini oluşturma sırasında alır.
Anatomi görünümünde sol, sağ veya her iki tarafı seç. Kemiğe tıkla ya da bölge ve
kemik listesini kullan. İzole et, döndür, yaklaştır, klip seç ve kare kare ilerle.
Şematik katmanlar izolasyonda gizlenir. Sıfırla düğmesi dinlenme görünümüne döner.

**Model ve kanıt**

- [Kentucky Üniversitesi iskelet şeması](https://afs.mgcafe.uky.edu/files/equine_skeletal_structure.pdf)
  ve [Arizona Üniversitesi arka bacak çizimi](https://opentextbooks.library.arizona.edu/app/uploads/sites/274/2023/10/Equine-Ultrasonography-of-the-MC-MT.pdf#page=12)
  kemik sırası, tarak kemikleri ve distal parmak elemanları için kullanıldı.
- [Minnesota Üniversitesi lateral pelvis](https://vanat.ahc.umn.edu/ungDissect/Lab05/Img5-1.html)
  ve [kranial pelvis](https://vanat.ahc.umn.edu/ungDissect/Lab05/Img5-2.html)
  ilium kanadı, asetabulum, obturator açıklık ve trokanterler için referans oldu.
- [Anatomy of the Horse, 6. baskı](https://equinetherapies.net.au/wp-content/uploads/2020/12/Anatomy-of-the-Horse-6th-Edition.pdf#page=23)
  kısa fibula, talus, kalkaneus ve birleşik tarsal I–II varyantını yönlendirdi.
  [Kas mimarisi çalışması](https://pmc.ncbi.nlm.nih.gov/articles/PMC2408980/) için
  sonraki adım kas bazında lif yönünü, tendon varlığını ve bireysel farkı incelemek.
- Şekiller bu projede üretildi. Ölçüler mevcut at rig'ine elle uyarlandı. BT verisi,
  ölçülmüş eklem yüzeyi veya doğrulanmış veterinerlik modeli değildir. Sakrum ve
  omurga bu ilk bacak çalışmasının dışındadır.

**Veri sözleşmesi ve sınırlar**

`assets/characters/anatomy/horse.json` içindeki rol eşlemeleri rig adlarını çözer.
Sağ taraf solun X aynasıdır. Formlar eklem merkezine göre mm cinsindedir. Altı
sayı merkez ve üç yarıçapı, yedinci değer X dönüşünü dereceyle verir. Sekiz sayı
iki uç ve yarıçaplarıdır. `cut` boşluk açar. `anatomy_mesh.py` örtük yüzeylerden
indeksli ağ çıkarır. Her ağ bir rijit dönüşüm taşır. Patella femuru, tarsal grup
arka bileği, üç falanks aynı parmak dönüşümünü izler. Bağımsız eklem hareketleri,
kıkırdak, çarpışma ve kas kuvvetleri henüz çözülmüyor.

Her yanda 20 ayrı parça bulunur. Os coxae, femur, patella, tibia, fibula, altı tarsal
parça, üç metatarsal, iki proksimal sesamoid, üç falanks ve distal sesamoid.
40 ağda kapalı kenar sayımı, tek bağlantılı bileşen, dışa dönük hacim, simetri
ve 241 karede örnek kenar uzunlukları denetlenir. Bu test kemiklerin birbirine
girmediğini veya deri içinde kaldığını kanıtlamaz.

29 Aralık WebGL kontrolü beş klibi, iki tarafı, doğrudan seçimi, tarsus
izolasyonunu ve katman anahtarlarını kapsadı. Genel kamera tüm klip boyunca
kemiklerin kapladığı alana göre sabitlenir. Tekmede 24/49 kadrajı düzeldi.
Sprint 32/48'de dizin kalça üstüne çıkması mevcut rig hareketinden kaynaklanıyor.
1B.3 öncesi açı ve çarpışma incelemesine bu kareyi dahil et.

Gluteus medius, rectus femoris ve gastrocnemius kılavuzlarının iki ucu seçilen
kemik yüzeyindeki en yakın köşeye bağlanır. Lifler yön gösterir. Tendon payları
ve fasya kabukları görsel tahmindir. Yağ, derinin 8 mm içine çizilen örnek yüzeydir.
Bu veriler fizik çözücüsüne veya oyuna aktarılmaz. 1B.3 için hedef, tek noktaları
anatomik bölgelere çevirmek, doğrudan kemik bağlantısını tendondan ayırmak ve
hareket boyunca temas, kayma, penetrasyon ve uzama hatalarını ölçmektir.

### 1B.2–1B.8 • WebGL öncelikli anatomik prototip sırası

Bu maddeler 1C native entegrasyonundan önce, mevcut Python/WebGL deneyi üzerinde
kanıtlanır. Her madde düz `TriangleMesh`/DNA SoA kimliklerini korur; yüz-koleksiyonu
otorite değildir.

1. **1B.2 Kemik geometrisi (WebGL ilk):** atın kemik gövdeleri, eklem merkezleri ve
   yüzey çıkıntıları görünür katman olarak üretilir. Rol tabanlı profil yalnız atta
   sınandı. Önce kurt ve geyik, ardından kuş ve insan örnekleriyle rol farklılıkları
   sınanır. Omurga, kaburga, kanat ve yüzgeçler için tekil, iki taraflı ve tekrarlı
   segment şablonları gerekir. Yeni türde mevcut rolleri eşle, anatomik işaretlerden
   eksen ve ölçek çıkar, türün eksik/birleşik kemiklerini tanımla ve yalnız farkları
   kaydet. Her tür için kaynak, uyum hatası ve dinlenme/hareket kabulü ayrı tutulur.
2. **1B.3 Anatomik origin/insertion:** her kas için kemik, yön, taraf ve dinlenme
   noktası ayrı kaydedilir; yaklaşık yüzey `from/to` noktaları açıkça belirsiz olarak
   işaretlenir. Şablonlar insan/at gibi tür varsayımını zorlamaz; bilinmeyen rol,
   eksik landmark veya birden çok olası bağlantı validasyon uyarısı verir.
3. **1B.4 Bağımsız kas hacimleri:** kaslar tek yüzey ofseti yerine ayrı hacim,
   kapsül ve ağırlık alanı olarak çizilir; hacim çakışması ve hacim kaybı ölçülür.
4. **1B.5 Tendonlar ve lif yönleri:** tendon hacmi origin/insertion arasında,
   fiber yönü ise bölgesel alan olarak gösterilir. Keskin normal sıçraması, ters
   uzunluk ve kopuk attachment WebGL testinde hata kabul edilir.
5. **1B.6 Aktif/pasif kuvvetler:** aktivasyon pozun yanı sıra hız, ivme, temas ve
   pasif gerilmeden türetilir. Kuvvetler yalnız görsel katsayı değil, birim, yön ve
   sınırları olan teşhis verisi olarak kaydedilir.
6. **1B.7 XPBD çarpışmaları:** kas/tendon parçacıkları sabit iterasyonlu XPBD ile
   kemik, kafes ve kendi aralarında çarpışır. WebGL referansı deterministik olur;
   runtime fiziği henüz çağrılmaz.
7. **1B.8 Fasya ve ilk deri:** fasya kayması, yağ kalınlığı ve başlangıç deri
   bağlaşımı ayrı maskelerle denenir. Bu adım üretim solver'ı değil, seam/normal,
   kayma ve hacim ölçümü sağlayan ilk kabul prototipidir.

### 1C • Native düz geometri ve servis teslimi

1B.2–1B.8 kabulünden sonra native `MusclePose` hattı düz geometriye bağlanır;
CPU/GPU skinning, RT refit, kayıt/yükleme ve geri sarma aynı kareyi kullanır.
Profil, anatomi rol şablonu, kuvvet, tanı ve bake işlemleri scripting ve IPC'de
aynı servisten sunulur; geçiş kapalıyken eski skinning birebir korunur.

### 1C sonrası üretim sertleştirmesi (eski Faz 2–7'nin birleşik planı)

Üretim sertleştirmesi, özellik sırasını değiştirmeden şu kapılardan geçer:

- **Determinism ve kalite:** 1.000 kare replay'de konum farkı 0,1 mm, CPU/GPU RMS
  farkı 0,5 mm, 10.000 karede NaN/Inf sıfır, seam/normal çatlağı sıfır ve hacim
  kaybı <%3. Kas/tendon kapalıyken ek GPU maliyeti sıfır olmalıdır.
- **Sinematik bake:** yüksek çözünürlüklü FEM yalnız Studio/offline'dır; cache
  rig/kafes/DNA hash'i ile doğrulanır, bozuk cache yeniden bake ister. Runtime
  XPBD veya güvenli skinning fallback'i kullanır.
- **Player/LOD:** LOD0 bake delta+tendon, LOD1 seyrek kas, LOD2 aktivasyon şekli,
  LOD3 salt skinning. PC'de raster/RT piksel ve silüet karşılaştırması yapılır;
  Android'de LOD2/3 bellek ve kare süresi deterministik, destek yoksa görünür hata
  yerine LOD düşüşü olur.
- **Opsiyonel oyun iskeleti yardımcıları:** oyun rig'i için helper-bone bake,
  anatomik kemiklere kalan dönüş/poz hatasını delta olarak yazar; ana anatomi
  verisini değiştirmez. PC ve Android'de bake sonrası residual translation/rotation,
  silüet RMS ve attachment drift ayrı raporlanır. Eşik aşılırsa varlık reddedilir
  veya daha düşük LOD'a düşer; yardımcı kemik zorunlu değildir.

### Katman UI kabul kontrolü

Character Studio'nun viewport-first katman listesinde **bone, muscle, tendon, fiber,
fascia, fat, skin** ayrı ayrı görünür/gizlenir, solo ve A/B karşılaştırılabilir.
Her katman için renk/etki haritası, sayısal değer, canlı önizleme, hata mesajı,
Cancel ve undo/redo çalışır; değişiklik RTP kaydet/aç sonrasında aynı DNA köşe
kimliklerini korur. Dar/geniş pencere, desteklenen UI ölçekleri, klavye ve pointer
ile smoke testi; scripting/IPC ile UI sonucunun eşitliği teslim kapısıdır.

## Servis, scripting ve IPC sözleşmesi

Planlanan `character.tissue.*` arayüzü her fazda serviste ortak doğrulama kullanır: `profile.list`,
`profile.get/set`, `preview`, `bake`, `paint` ve `lod.select`. Örnek Python ve IPC
çağrısı aynı alanları (`character`, `profile`, `strength`, `seed`, `lod`) kabul eder;
UI yalnız bu servisi çağırır. Aralık dışı değer `invalid_argument`, eksik attachment
`missing_attachment`, uyumsuz cache `stale_cache` olarak döner.

IPC descriptor üretimi ve capability audit her fazın teslim kapısıdır. Offline testler
aynı isteği üç yüzeyde çalıştırıp JSON sonuçlarını karşılaştırır; yalnız UI’dan
erişilebilen bir kas, boya veya bake işlemi kabul edilmez.

## UX ve platform kabulü

Panel viewport-first düzeni korur: sol bağlam ray’inde Anatomy/Tissue seçimi, sağ
bağlamsal dock’ta attachment, aktivasyon ve LOD, altta zaman çizelgesi ve bake kuyruğu.
Sık işlem tek tık, hassas değer doğrudan girişlidir; değişiklik canlı önizlenir,
validasyon mesajı düzeltme önerir, Cancel ve undo görünürdür.

Dar/geniş pencere, desteklenen UI ölçekleri, klavye kısayolları ve pointer ile her
fazın UX smoke testi yapılır. PC önce profillenip kalite eşiği ölçülür; ortak veri ve
servis platform bağımsızdır. Windows’a özel GPU yolu adapter’da kalır, Android
fallback’i açıkça gösterilir ve aynı asset taşınır.

## Riskler, ölçüm ve teslim biçimi

Başlıca riskler hacim patlaması, attachment drift’i, solver nondeterminism, geniş
başlık derleme maliyeti, bake cache uyumsuzluğu ve Android bellek baskısıdır. Her
teslimde CPU/GPU süreleri, bellek, RMS hata, NaN sayısı, seam ve temas kayması
raporlanır; rastgele görsel onay tek başına yeterli değildir.

Test paketi: `body_viewer.py` offline golden’ları, rig/mesh port kontrolleri,
RTP save/load ve eski sürüm okuma, `check_secondary_motion.py`, yeni tissue
property testleri, determinism replay, shader `spirv-val` ve IPC/scripting parity.
Canlı Studio veya Windows derlemesi ayrı doğrulanır; o zamana kadar
değişen dosyalar, beklenen derleme ve kullanıcı kabulü koordinasyon panosuna yazılır.
