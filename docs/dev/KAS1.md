# KAS-1 · At kalçası ve uyluğu: derisiz yapısal inceleme

> **Durum:** AKTİF — KISMİ teslim; devamı KAS-1B

**Durum (30 Aralık 2026): kısmi teslim; teknik kabul geçmedi. İki geometri denemesinde duruldu.** Hacimler, baş sayıları, kemik–kas tutunması, bilateral ayna ve ölçülen dokular arası girişim sınır içinde. Komşu yüz aralığı ve çok yüzlü kenarlar kaldı. Görsel inceleme kullanıcının; KAS-2, deri uyumu veya G-2 uygulanmadı.

## Ne üretildi?

- `anatomy/horse.json:muscle_structure`: sakrum, L6, ilk kaudal omur; 13 kas, tek taraf için 17 ayrı kas başı. Biceps üç, semitendinosus iki, gastrocnemius iki; adductor, gracilis, vastus intermedius var. Yeni eksen kemikleri orta çizgide birer kez üretilir; biceps/semitendinosus omur başları sakrum/Cd1'e, gluteus medius sakruma bağlanır. Diğer bağlantılar mevcut pelvis/femur/patella/tibia/kalkaneus yüzlerinedir.
- Hacim kaynağı: [Payne ve ark., J Anat 206 (2005), Tablo 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC1571521/), DOI `10.1111/j.1469-7580.2005.00420.x`. Paket tablosundaki tek taraf hedefleri ve 0,93 ölçek esas; ayrı baş oranları aynı tablodaki örnek ortalamalarıdır. Kemik şekilleri, baş konumu ve levha kalınlıkları **yaklaşık yazar verisi**, ölçülmüş birebir anatomi değildir.
- `anatomy_mesh.build_structure_bones` ve `anatomy_muscle.MuscleStructure.solve`: kemik yüzüne bağlı uçlar arasında kıvrılan geniş/dar kesitli levhalar. Her baş kendi genişlik ekseni, kalınlık oranı ve kesit yönüyle adreslenir. Uçlardaki kısa tendon şeridi, gerçek kas üçgeninin üç köşesini gerçek kemik yüzüne bağlar.
- Paylaşılan 3B bölme alanında hacim kapasitesi ve komşuluk birlikte çözülür; kemikler dışlama alanıdır. Hesap her pozda çevrimdışı; iki sınırın aynı hücreyi kestiği yerde ortak yüzey ağı köşesi kullanılır. **Deri, hacim veya yerleşim çözümüne girdi değildir.** Eski `bind_muscles/rest_state/pose_state` ve deri/oyun yolu korunur; bu aday yalnız açıkça çağrılan yapısal girişte kullanılır.

## Ölçüm

`python -B scripts/test/check_muscle_structure.py --self-test`: bilinen tetrahedronun yönlü hacmi ve içeride/dışarıda ışın paritesi, sekiz ayrı ret kapısı.

`python -B scripts/test/check_muscle_structure.py`: sol dinlenme, sol dörtnal 23/48 ve iki taraf dinlenme aynası. Tam test 26,25 sn (≤60 sn), çıkış 1: boşluk ve çok yüzlü kenarlar. İki tarafın hareketi asimetriktir; bu denetim bütün 48 kareye ilişkin garanti vermez. Kapalı yönlü üçgen toplamı kas karnı hacmidir; kemik/tendon dahil değil. Ölçülen her başın tüm köşe ve yüz merkezleri ile tendon köşeleri karşı dokulara sınanır. İçeride kararı yön bağımsız ışın paritesiyle, uzaklık yakın aday üçgenlere izdüşümle belirlenir; sürekli bütün üçgen çiftleri için matematiksel çarpışmazlık kanıtı değildir. Basit en-yakın normal işareti dar/kıvrımlı bölgelerde yanlış pozitif verdiği için içeride kararında kullanılmadı.

5 mm üretim ızgarasında, doku aralığı açılmadan önce farklı başlara ait karşılıklı hücrelerden geçen **her ayırıcı kenar** işaretlenir. Bu kayıt noktalarından iki gerçek kas üçgen yüzüne izdüşümlerin ayrımı ölçülür. Büyük aralıklar elenmez; ayrıca bildirilen anatomik komşuların gerçekten birbirine yaklaştığı sınanır. Komşuluğu yalnız ölçüm eşiğine göre seçmek yoktur.

| Kapı | Dinlenme | Dörtnal 23/48 | Sonuç |
|---|---:|---:|---|
| En büyük kas hacim hatası | %3,92 | %4,68 | PASS ≤%15 |
| Örneklenen en büyük dokular arası girişim | 0,821 mm | 0,839 mm | PASS ≤2 mm |
| Kemiğe giriş / tendonun konak yüzünden ayrılması | <1e-9 mm | <1e-9 mm | sayısal sıfır |
| İki taraf dinlenme Hausdorff farkı | 0 mm | uygulanmaz | PASS |
| Komşu yüz aralığı, en kötü | **17,039 mm** | **10,548 mm** | **FAIL ≤5 mm** |
| En kötü çiftin ötesinde, çift başına P95'lerin en büyüğü | 5,121 mm | 5,543 mm | tanı bilgisi |
| İncelenen arayüz konumu | 30.018 | 34.174 | |
| Açık kenar / dört üçgen paylaşan kenar | 0 / **257** | 0 / **284** | manifolt değil |

En kötü aralık: dinlenmede semimembranosus–vastus medialis, dörtnalda biceps femoris–semimembranosus. Fazla kenarlar tek köşe/hücreli yüzey ağında ince veya eyer biçimli birleşimlerde dört yüzün ortak kenarında ortaya çıkar; açık delik yoktur fakat bu kapalı hacimler üretime hazır iki-manifolt ağ sayılamaz. Bazı başlarda küçük ayrı bileşenler de gözlendi. Bir sonraki çözümde çoklu malzemeli kesişim topolojisi ve bağlantılı başlar doğrudan ele alınmalı; eşiği büyütmek doğru olmaz.

| Kas | Hedef cm³ | Dinlenme cm³ | Dörtnal cm³ |
|---|---:|---:|---:|
| Gluteus medius | 7520 | 7426 | 7397 |
| Biceps femoris (3) | 6950 | 6866 | 6870 |
| Semitendinosus (2) | 3870 | 3776 | 3774 |
| Semimembranosus | 3360 | 3257 | 3242 |
| Vastus lateralis | 1520 | 1488 | 1507 |
| Vastus medialis | 1650 | 1604 | 1605 |
| Tensor fasciae latae | 1270 | 1252 | 1271 |
| Rectus femoris | 2010 | 1972 | 1967 |
| Gastrocnemius (2) | 1430 | 1395 | 1404 |
| Gluteus superficialis | 570 | 554 | 570 |
| Adductor | 3440 | 3305 | 3408 |
| Gracilis | 1540 | 1504 | 1519 |
| Vastus intermedius | 440 | 428 | 419 |

Eski derinin dışına en büyük taşma **52,55 mm** (gluteus medius); semimembranosus 47,92 mm, biceps 44,89 mm. Okunan deri ağında içeride/dışarıda bağımsız ışın paritesi ile ayrıldı; kasa sıkıştırma/sığdırma uygulanmadı.

## İnceleme ve sınır

`docs/dev/.captures/kas1_review/viewer.html` dosyasını **aynı klasördeki `pose_00.js…pose_12.js` ile birlikte** açın. Deri yoktur. Yan, arka, çapraz; dinlenme ve 48 karelik dörtnaldan her dördüncü kare (12 örnek), oynat/duraklat, kare sürgüsü, kemikler/tutunmalar/sağ taraf ve tek tek kasların görünürlüğü. Ağ gerçek kapalı levha ve kemik üçgenleridir, gösterim için eski tüp modeli kullanılmaz. Bu çevrimdışı kas incelemesi; gerçek zamanlı oyun hesabı veya motor performans ölçümü değil.

Yeniden üretim: `python -B scripts/test/check_muscle_structure.py --review docs/dev/.captures/kas1_review`. Chrome/SwiftShader WebGL2: dinlenme ve farklı iki dörtnal pozunda üçer açı (9 farklı ekran), GL hata 0, JS istisna 0. Görsel kabul verilmedi. Önizleme dizini inceleme teslimidir, git dışı. C++, Studio, derleme, commit ve KAS-2 yok.

Deneme 1: 6 mm bağımsız bölme, bütün hacimler sınırda; en yakın hücre etiketi üçlü kesişimde uzaktaki kası karşı yüz sandı ve sağ/sol ayrı örnekleme asimetri üretti. Deneme 2: 5 mm ortak hücre dikişi, doğal bilateral dinlenme yansıması, gerçek ayırıcı kenar kayıtları. Sonraki doğrulama yalnız ölçüm (ışın paritesi, kenar sayımı), yeni geometri denemesi yapılmadı.
