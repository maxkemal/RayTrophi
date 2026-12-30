# KAS-1B | Tutunma alanı ve levha biçimi

**Tarihsel FULL denemesi: FAIL / deney adayı; teknik ve görsel kabul verilmedi.** Güncel kapsam 8 dış grup + 1 dolgu; ayrı rapor \`KAS1B_GROUPS.md\`. İki geometri denemesi tamamlandı; üçüncü yok. KAS-2, G-2 ve deri değişikliği başlatılmadı. Önceki KAS-1 raporu `KAS1.md` korunmuştur.

## Uygulama

- `anatomy/horse.json` içindeki yalnız açık yapısal aday şeması `muscle_structure.v2`: 13 kas ve 17 kas başı; her başta sıralı gerçek kemik yüzüne izdüşürülen `origin` ve `insertion` çizgileri, `depth`, lif boyunca en/kalınlık ve en boyunca kenar kalınlığı profili. Eski `muscles` listesi ve eski deri tüketicisinin arayüzü korunur.
- Gluteus medius için L6, ilium ve sakrum çizgisi; biceps için sakrum/kuyruk/oturak kökenleri ve patella–tibia–kalkaneus uçları; semitendinosus arkaya uzatıldı; TFL geniş distal çizgi; vastus/rectus patellaya. Adductor ve intermedius derin, rectus femoral eksenin önünde kısıtlandı. Kaynak hacimler [Payne et al., J Anat 206 (2005) Tablo 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC1571521/), 0,93 ölçek. Bağlanma geometrisi yaklaşık yazar verisidir, ölçülü anatomik tarama değil.
- `MuscleStructure` levhası, kemik üzerindeki uç çizgilerinin eksenel ve normal sapmasını gerçek geometri alanına taşır. Genişlik ve kalınlık profilleri farklı; elipsoit yerine merkezde daha düz, kenarda incelen kesit. Kemik alanı, rakip baş alanları ve katman derinliği çözümde. Geniş kısa şeritler kemik çizgisini en yakın kas yüzeyine bağlar; **bu son yaklaşım başarısız**: şeritler bazı bölgelerde kemiği ya da başka kası keserek gerçek hacim dışı bağ izleri oluşturur. Noktasal eski kapak yerine geniş geometrik çizgi var ama fiziksel doğru geçen bağlantı alanı henüz yok.
- `anatomy_mesh.tetra_surface` yalnız adayda: konform 6 tetra/cell, ortak grid kenarı kimliği ile tek indeks. Face-net belirsizliği ve 4 yüzlü kenar yok; 6-komşulu hücre ana bileşeni ve bağlı dış yüz takibi var. Bağımsız iç boşluk kabukları silinmedi (aksi halde kemik/negatif hacim doldurulurdu). Bu yüzden tek kabuk kapısında halen FAIL.
- 1. deneme: en/kalınlık profili + geniş çizgiler + sert derin destek + tetra ağ; adductor hacmi %55,6 hedef ve 10.731 ayrı hücre (1,34 litre), bağlantılı ana başa sığmadı. 2. deneme: medial yarı-uzay ve daha yumuşak derinlik cezası, adductor yön ve çizgisi düzeltilip geniş yüzey başları yeniden eğrildi. Toplam gerçek hacimler geçti; diğer sorunlar kaldı. Başka geometri denemesi yapılmadı.

## Gerçek ölçüm

`python -B scripts/test/check_muscle_structure.py --self-test`: PASS. Tetra küre iki yüz/kenar, yönlü kapalı hacim, bağımsız ışın paritesi ve 12 olumsuz kapı.

`python -B scripts/test/check_muscle_structure.py`: ilk tam son-aday seri ölçümü **110,81 s (≤60 s FAIL)**; aynı örnekler, kapılar ve bütün sayısal sonuçlar korunarak yalnız ray kutuları ve 2 bağımsız poz CPU işçisiyle **46,235 s PASS süre**. Sol dinlenme ve dörtnal 23/48; dinlenme aynası ayrıca sağ ile karşılaştırıldı. Geometri 5 mm grid, doku nüfuz örnekleri 3 mm fiziksel konum kümelerinden üçgen köşe/merkezleri ve bağ şeridi örnekleri; içeride/dışarıda ışın paritesi ve yakın aday gerçek üçgen uzaklığı. Bu bir sürekli üçgen-üçgen çarpışmazlık ispatı değildir. Derin görünürlük 6 hafif eğik ortografik yönde gerçek yüzeylere ışın engeli; kendi kası engel sayılmaz. Tüm 48 kareye garanti yok.

| Ölçü | Dinlenme | Dörtnal 23/48 | Kapı |
|---|---:|---:|---|
| En büyük kas hedef hacim sapması | %9,516 | %5,383 | PASS ≤%15 |
| En büyük tek baş hacim sapması | %9,516 | %5,383 | bilgi |
| Doku girişimi, ölçülen | **18,952 mm** | **11,793 mm** | FAIL ≤2 |
| Kemik girişi, ölçülen | **20,342 mm** | **17,862 mm** | FAIL 0 |
| Bağ şeridi kemik tabanlarının konak yüzünden farkı | <1e-9 mm | <1e-9 mm | PASS, fakat geçiş yolu FAIL |
| Komşu aralığı tüm temas örnekleri P95 | **6,431 mm** | **10,018 mm** | FAIL ≤6 |
| Maksimum boşluk (rapor) | 99,469 mm | 120,841 mm | adductor–semimembranosus |
| Hacimsel boşluk | %1,849 | %1,840 | PASS ≤%3 (alt sınır) |
| Açık / çok-yüzlü kenar | 0 / 0 | 0 / 0 | PASS |
| En çok kapalı bileşen | 7 (GM) | 6 (GM) | FAIL 1 |
| Dışarıdan görünür adductor köşesi | **27.385** | **24.880** | FAIL 0 |
| Dışarıdan görünür vastus intermedius köşesi | **1.061** | **1.413** | FAIL 0 |
| Rectus femoral ön düzlem arkasındaki köşe | 0 | 0 | PASS |
| Yüzler arası dihedral P95 | 38,17° | 38,17° | tanı; yumuşak kabul değil |
| Ayna Hausdorff | 0 mm | — | PASS |
| Temas konumu | 33.872 | 36.535 | tüm kayıtlar |

Boşluk hacmi ölçülen *ungapped* sürekli birleşim zarfı gerçek tetra kapalı hacmi ile toplam gerçek baş hacimleri farkıdır. İki yüzlü geometriler üst üste geldiğinde toplam hacim çifte sayabileceğinden bu **alt sınırdır**; doku girişimi FAIL iken KAS-2 için kesin yağ hacmi sayılamaz. P95 tüm ayrılma kenarlarından karşılıklı üçgen izdüşümü, büyük mesafeler elenmemiştir. En yüksek çift P95 dinlenmede semimembranosus–semitendinosus 83,57 mm, dörtnalda gastrocnemius–semimembranosus 89,48 mm. Başların yer değiştirmesi/ana bileşen dışındakilerin çıkarılması bu yerel aralıkları büyüttü. Gluteus medius, semitendinosus ve (dörtnalda) adductor birden fazla kapalı kabuk. Hacmi tek başına doğru tutmak bütün katman yerleşimini sağlamıyor.

## Taşma (>25 mm)

Eski deri çözümden bağımsız okunup ışın paritesiyle dışarıdaki köşeler ayrıldı; deriye göre kas kesilmedi. İnceleme ağının 0,1 mm konum kuantizasyonuyla bulunan en kötü konumlar (rig dünyası mm; +x sol, +z kranial):

| Kas | Taşma (mm) | Nokta x,y,z mm | Gözlenen neden / teşhis |
|---|---:|---|---|
| BF vertebral | 110,21 | 325,970,-735 | Aşağı-arka dış yanda yayılma aşırı, düz yatay yelpaze alt sınırı. Önce kas levhası yerleşimi yanlış; doğrudan deriyi büyütmek yanlış olur. |
| GM | 90,70 | 105,1375,-832 | Geniş çizgi kaudal üstte yatay kanat üretmiş; kuyruk arkasına uzanıyor. Fazla kaudal kas şekli. |
| ST vertebral | 60,45 | 140,1141,-809 | Arkaya konmuş şerit deriden gereğinden fazla caudal uzuyor; arka ortada boşluk var. Kas yerleşimi önce düzelmeli. |
| Vastus lateralis | 43,33 | 305,1065,-455 | Ön/yan komşu levha ile düz yüzleşen şişkin dış kenar; BF ile katman dağılımı sorunlu. |
| Gracilis | 41,28 | 70,985,-693 | Medial/kaudal dış taşma; iç yüzlerdeki örtüşen atlas katmanlarının ve kalça/deri formunun birlikte sınanması gerekli. |
| Semimembranosus | 39,44 | 59,949,-630 | Aşağı-orta bölgeden açıkta; arka levhalar çevresinde fazla dar/düz bağlanma. |
| Adductor | 33,08 | 93,1050,-740 | Derin baş açıkta; **kas katmanı yanlış**. Deri genişliği birincil açıklama değil. |

Mevcut gövdenin bazı yerlerinin hedef kas hacmi için yetersiz olması mümkündür fakat bu aday anatomik olarak yanlış. Bu rakamlar tek başına hangi kesitte eski deri dar olduğunu ispatlamaz. KAS-2'de gövde genişletme kararı bu hatalı kasa dayanarak alınmamalı.

## Gerçek anatomik çizimle yan/arka karşılaştırma

Referanslar: [Equine Guelph, superficial lateral muscle chart](https://files.thehorseportal.ca/portal/uploads/2023/03/Muscles.pdf), [University of Minnesota veterinary dissection guide, proximal pelvic limb](https://open.lib.umn.edu/ungulateanatomylabguide/chapter/part-2-proximal-pelvic-limb/) ve [Fig 2-1 lateral](https://open.lib.umn.edu/app/uploads/sites/549/2021/10/image1-2.jpeg), [posterior equine superficial musculature, veterinary teaching illustration](https://inkymousestudios.com/portfolio-item/superficial-musculature-equine-hindquarters/), [Horse Side Vet Guide posterior illustration](https://horsesidevetguide.com/hsvg/OnlineDatabase/media/1005.correction%20.png).

Kendi gerçek WebGL dinlenme yan/arka/çapraz ekranları incelendi. BF eskisine göre daha geniş levha/yelpaze; ST arkada daha uzun net şerit. Bununla birlikte yan görünüşte GM ayrı yatay yassı kanat, BF'nin alt yatay kırığı çok keskin; TFL çevresinde basamak ve testere dişi. Arkada omur yakını temas ediyor olsa da ST arasında büyük V boşluğu, derin koyu iç kaslar görülebiliyor. Gerçek çizimdeki bütünleşik yuvarlak sağrı, geniş yan BF, düzgün uzun hamstring sınırı ve TFL üçgeni ortaya çıkmadı. Görsel sonuç **FAIL**. Üretime alınmaz. Sonraki paket gerekirse farklı yaklaşım (önce elle anatomik yüzey sınırı ve katmanları, sonra volumetrik kapanış ve kesişimsiz bağlantı alanı; salt hacim kapasitesi optimizasyonuna şekil kararı bırakmamak) gerektirir.

İnceleme: `docs/dev/.captures/kas1_review/full_legacy_viewer.html` (**Teknik kabul FAIL** etiketli). Yan/arka/çapraz; dinlenme ve örneklenmiş dörtnal fazları. WebGL dinlenme 3 görüntü, 2.013.828 üçgen; dörtnal 23/48 üç açı, 1.931.748 üçgen; GL hata 0, JS istisna 0. Tarihsel gerçek ekranlar \`kas1b_side.png\`, \`kas1b_rear.png\`, \`kas1b_oblique.png\` aynı klasörde. Kaynak C++, build, Studio, commit yok; sadece KAS-1 dosyaları ve bu rapor.
