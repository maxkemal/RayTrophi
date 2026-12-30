# KAS-1B · Değişen kapsam: 8 dış grup + 1 dolgu

**Durum: deney adayı, teknik ve görsel FAIL.** Kapsam değişikliğiyle iki grup denemesi yapıldı; önceki tam ayrıntılı iki deneme `KAS1B.md` raporunda ve `full_legacy_viewer.html` içinde korunur. Başka kalça turu açılmadı; KAS-2 veya G-2 başlatılmadı.

## Veri ve ortak çözüm

- `anatomy/horse.json:muscle_structure.v3`, dondurulan ortak biçim: sıralı `origin:{bone,line}`, `insertion:{bone,line}`, `via:[{bone,point}]`, `thickness:[[u,oran]…]`, `edge`, `source`, `confidence`, `depth`, `filler`. Önceki çok kemikli alanlar ek `origin_areas` / `insertion_areas` dizileriyle korunur; tek kemik çizgileri en az iki nokta. En/kalınlık profili, genişlik ekseni ve anatomik yarı-uzay kontrol düzlemleri de veri. Kas adına özel geometri üretim dalı yok. Eski `anatomy_muscle.bind_muscles/rest_state/pose_state` ve skin tüketicisi değiştirilmedi.
- Önceki 13 yapısal kas silinmedi; 3 mevcut legacy anterior baldır kasıyla 16 ayrıntı kası tercihe bağlı. Eski legacy kayıtlarının her birine `group` eklendi; peroneus tertius tendon kaydı, yüzeysel/derin dijital fleksörler eski distal yolu için **korundu ancak bu kalça/uyluk kapsamının yeni hacim hesabına katılmadı**. Peroneus tertius'a kas hacmi uydurulmadı.
- `muscle_detail` tek ayar: varsayılan `groups`, isteğe bağlı `full`. İkisi aynı levha alanı/kapasite/tetra çözücüsünü kullanır. Grup hedefi çalışma anında member `target_cm3` toplamından türetilir; JSON'da tekrar yazılmaz. Dolgu tek kütle; kemiklere yaklaşır, deri girdi değildir. Sol dinlenme dolgu alanı hazırlanır, pozda femur kemik matrisiyle **rijit** taşınır, diğer gruplar onun alanından dışlanır. Ayrıntılı kasların eski FAIL raporu tutulur; yeni tam mod kabul kapılarına tabi değil.
- Hacim kaynağı önceki [Payne et al. 2005, J Anat 206:557–574, Tablo 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC1571521/) ve paket tablosu, 0,93 ölçek. Baldır önü yalnız mevcut tibialis cranialis (291), extensor digitorum longus (435), extensor digitorum lateralis (181) cm³ kaynak ortalamaları ×0,93 = 843,51 cm³. Çizgi/levha ve katman geometrisi yaklaşık yazar verisidir.

| Grup | Üyeler | Hedef cm³ |
|---|---|---:|
| gluteus medius | gluteus medius | 7520 |
| gluteus TFL | gluteus superficialis + tensor fasciae latae | 1840 |
| BF | biceps femoris | 6950 |
| ST | semitendinosus | 3870 |
| SM | semimembranosus | 3360 |
| quadriceps | rectus + vastus lateralis/medialis/intermedius | 5620 |
| gastrocnemius | gastrocnemius | 1430 |
| baldır önü | üç mevcut anterior kas | 843,51 |
| medial dolgu | adductor + gracilis | 4980 |

İSK-1'in dosyalarına dokunulmadı. Tam gövde için ortak biçim okuyucusunda `via` boş/çoklu, isteğe bağlı en/kenar profili, `bone_ids` bölge seçimi ve eklem rolleri parametrik. İskelet entegrasyonu bu paketin dışında.

## İki grup denemesi ve gerçek ölçümler

Birinci deneme: 9/9 tek parça, hacim max %3,54/%6,60; P95 aralık 1,267/3,460 mm; zarf boşluğu %0,873/%0,872; girişim 3,728/3,106 mm, kemik 8,056/8,406 mm; dolgu dıştan görünür 14.522/15.674, eksik bağ örneği 90/84; test 33,96 sn. İkinci deneme dolgu merkezini femur iç-ön bölgesine kaydırdı, diğer levhaların yanal/arka örttüğü bölgede alan önkoşulu ekledi, SM örtüsünü düzenledi, skor yumuşatmasını güçlendirdi ve kemik/doku kesen şeritleri gerçek üçgenlerle filtreledi. Sonuncular **eksik bağ örneği olarak FAIL** sayıldı; görünmezce silinip PASS sayılmadı.

Son deneme sol dinlenme ve dörtnal 23/48; öz sınama PASS, ayna iki taraf dinlenme. Son grup testi **35,025 sn (≤60 PASS)**. Sonrasında yalnız ölçülen anatomik düzlem formülleri eşdeğer veri alanlarına taşındı; yeni bake rest ve 23/48 aynı hacim/zarf ölçülerini yeniden verdi (%3,111/%3,521 ve %1,078/%0,932). Tüm kasların gerçek kapalı tetra mesh hacmi; 5 mm üretim grid'i, 3 mm fiziksel örnek aralığıyla aday gerçek köşe/yüz merkezleri ve bağlantı şeritleri için ışın paritesiyle girişim. Dolgunun **gerçek** yüzey köşeleri, dış levhaların gerçek üçgenlerine lateral ve posterior ışınlar (medial yüz serbest). Shader/görsel gizleme yok. Doku aralığı örnekleri bütün gerçek ayırıcı kenar kayıtları, büyük mesafe elenmedi. Bütün 48 kare için sürekli çarpışmazlık garantisi değil.

| Ölçü | Dinlenme | Dörtnal 23/48 | Kapı |
|---|---:|---:|---|
| En büyük hacim sapması | %3,111 | %3,521 | PASS ≤%15 |
| Açık / 4 yüzlü kenar | 0/0 | 0/0 | PASS |
| Maksimum ayrı kapalı bileşen | **2 (quad)** | 1 | FAIL rest |
| Doku girişi | 0 mm | **7,619 mm** (dolgu–quad) | FAIL hareket ≤2 |
| Kemik girişi | **0,081 mm** (ST–tibia) | **0,098 mm** (BF–coxa) | FAIL 0 |
| Aralık P95 | 2,623 mm | 3,587 mm | PASS ≤6 |
| En büyük aralık | 51,163 mm | 36,921 mm | bilgi |
| Toplam zarf hacim farkı | %1,078 | %0,932 | ≤%3, hareket overlap varken alt sınır |
| Yan/arkadan görünür dolgu köşesi | **7.391** | **8.107** | FAIL 0 |
| Eksik/güvensiz bağ örneği | **266/316** | **262/316** | FAIL |
| Taşınan gerçek dolgu konum farkı | — | 0 mm | PASS, hacim sabit |
| Ayna Hausdorff | 0 mm | — | PASS |
| Komşu yüz normal açısı P95 (tanı) | 23,68° | 30,43° | görsel onay değil |
| Gerçek doku konumu/arayüz örnekleri | 223.614 / 12.207 | 225.157 / 14.396 | |

Ölçülen dolgu hacmi rest 4825,061 ve gallop 4825,061 cm³. Bütün grup hedefleri geçti. Hareketli gerçek dolgu alanı ve quad kesişimi çözülmedi; derin kas yüzeye çıkma kısıtı da sağlanmadı. Kapalı bileşen rest quad'da küçük iç kabuk, açık ya da 4-yüz kenar değil. Doğru anatomik katmanlar ve bağ şeritleri çözülmeden KAS-2'ye geçilmemelidir.

### Taşma için somut teşhis

Eski deri çözümde girdi değil; yalnız rest çıkışında içine/dışına ölçüldü. 25 mm üstü beş grubun gerçek rig koordinatları (mm, +x sol, +z ön), 0,1 mm preview konum kuantizasyonundan:

| Grup | En büyük mm | Konum x,y,z | Gözlem |
|---|---:|---|---|
| BF | 86,42 | 310,985,-715 | Distal/arka-dış yelpaze fazla dışa; kas biçimi fazla iri. |
| Quad | 65,69 | 335,1100,-460 | Ön uylukta dışa şişkin blok; kas dağılımı/katman biçimi yanlış. |
| SM | 46,53 | 54,944,-637 | Medial-alt uç çok kalın; arka boşluğu kapatmak için yerel kas yanlış yayılmış. |
| GM | 46,40 | 272,1437,-480 | Dış-üst çıkıntı ve bağımsız sivri üst levha; kas yerleşimi yanlış. |
| ST | 43,79 | 115,1082,-784 | Kaudal dış çizgi fazla arkaya; uzun arka şerit biçimi düzeltilecek. |

Dolgu taşması 73,66 → 2,80 mm geriledi. Diğer gruplar eski deride ≤25 mm. Eski vücut bazı bölgelerde dar olabilir fakat görünüm yanlış olduğundan doğrudan gövdeyi büyütmek anatomik çözüm değil. Hacimleri ezme yapılmadı.

## Görsel karşılaştırma ve inceleme

[UMN veteriner diseksiyon atlası Fig 2-1, lateral](https://open.lib.umn.edu/app/uploads/sites/549/2021/10/image1-2.jpeg), [Equine Guelph lateral chart](https://files.thehorseportal.ca/portal/uploads/2023/03/Muscles.pdf), [Horse Side Vet Guide posterior](https://horsesidevetguide.com/hsvg/OnlineDatabase/media/1005.correction%20.png) çizimleriyle gerçekten üretilmiş yeni yan/arka görüntüler karşılaştırıldı. BF artık tek daha düzgün ve geniş alan, baldır önü/arkası ayrıştı; fakat GM bağımsız sivri üst kütle, quad önde balon/blok, arkadan büyük V boşluğu ve açık iç bölge sürüyor. ST uzun arka yüzey olsa da iki uzun bağımsız demet gibi; doğal çizimde geniş yuvarlak sağrı ve birbirine oturan düzgün hamstring yüzleri var. Çok yüzlü kenar çözülmesi görsel anatomiyi tek başına çözmedi. **Görsel FAIL; kullanıcıya kabul değil, deney incelemesi.**

`docs/dev/.captures/kas1_review/viewer.html`: varsayılan Gruplar / Tam kas düğmesi; iki gerçek modun pişmiş üçgenleri, deri yok. Yan/arka/çapraz, rest ve seçilmiş dörtnal. Gerçek grup dinlenme üç açıda 1.472.228 üçgen; GL hata/JS istisna 0. Kanıt `groups_side.png`, `groups_rear.png`, `groups_oblique.png`, git dışı. Önceki ayrıntılı galeri `full_legacy_viewer.html` ve old `pose_00…03.js` korunur. C++/Studio/build/commit yok. Yeni kalça paketi açılmadı.

### İsteğe bağlı full gerçek çalışma ve son WebGL kontrolü

Yeni ortak şema ile full 16 mevcut ayrıntı kasını aynı çözümde, iki taraf dinlenme ve dörtnal 23/48, çökmeden üretti. Sol dinlenme maksimum hacim sapması %9,422, zarf farkı %2,184; sol 23/48 %11,839 ve %1,756. Bunlar bilgi ölçüleridir; tam mod için kabul kapısı veya çarpışmazlık iddiası yoktur. İki bağımsız pişirme işçisi aynı anda çalışırken full ilk rest dosyası 18,91 sn, her iki pose ile toplam 67,82 sn; group üç pose (rest, 1/48, 23/48) 85,84 sn. Bunlar JSON+gzip+çift taraf+önizleme pişirme süresi, ≤60 sn denetim süresi değil.

Gerçek WebGL2 tarayıcı kontrolü: varsayılan Gruplar 23/48 (1.435.724 üçgen) yan/arka; Tam kas düğmesi rest (2.077.324 üçgen) yan/arka, full 23/48 (2.022.920) yan/arka; tekrar Gruplar rest (1.472.228) yan/arka. 8 ayrı canlı görüntü, GL hata 0, JS istisna 0; mod düğmesi ve poz seçimi doğrulandı. İki mod aynı dosyadan/ortak çözücüden pişer. Eski başarısız full deneme ayrı tarihsel galeriye taşınmıştır.

Son bağımsız doğrulama (nihai veri ve kaynak): öztest PASS (14 ret kapısı); groups tam denetim 42,625 sn, aynı ölçüler; çıkış 1. Rest bone/deep exposure/disconnected/uncovered attachment ve gallop tissue/bone/deep exposure/uncovered attachment FAIL. Yan/arka PNG bağımsız görsel incelemede de kabul edilmedi. Geometri tekrar değiştirilmedi.
