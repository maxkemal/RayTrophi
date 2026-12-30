# KAT-2 · 2. aşama — bütün at kas katmanı

**30.12.2026 — KISMİ / fiziksel ve görsel kabul yok.** İki geometri adayı
tamamlandı, üçüncü yok; sonradan verilen görünüş hedefi için bağımsız deri
kemik/landmark rölyefi eklendi. KAS-2 başlatılmadı. C++, Studio, build,
rig, GÖZ-1, iskelet/hacim verileri ve commit yok.

## Taban ve yapılanlar

- AĞ-2 reddedildi, AĞ-1 taban korundu. Ayrı görevden gelen AĞ-1 yerel
  kalça/omuz adayı kullanıldı: kalça 121,52° → 36,53° (25° üstü 12
  kenar), omuz 100,61° → 30,64° (25° üstü 8); yerel ters yüz 0,
  ancak eskisine göre siluet farkı 21,15 mm / yerel konum farkı 23,50 mm.
  Bu **AĞ-1 yerel düzeltmesi de kısmi**, kabul diye sunulmuyor.
- Veride latissimus dorsal yelpazeye, karın yanı arka kaburgadan TC ve
  kasık önüne yayıldı; pectoral önden projeksiyonla göğüs önüne ve iki
  ön bacak arasına, triceps kürek arkasından dirseğe üçgene taşındı.
  Masseter arka yanağa genişletildi (gerçek kesilmiş sol alan 579,25
  cm²; önceki 181,26 cm² ağırlıklı köşe alanıyla birebir aynı ölçüm
  olmamakla birlikte yaklaşık üç kat; göz üstü örneği 0). TFL üst
  patellaya, BF kaval sırtına uzatıldı; quad ön dar şerit.
- \`muscle_map.py\`: kemik yerel eğrilerden işaretli sürekli alan,
  dört bakış (yan/arka/iç/ön). KAT-1 jeodezik otomatik etiketleyici
  yeni çözüme kullanılmıyor. Alan, kaynak üçgenin içinde barycentrik
  işaretli sıfır kesişimleriyle kesilir; sahiplik köşeleriyle merdiven
  çizilmez. Örtüşme varsa iki alanın eşitlik çizgisinde ortak indeks.
- \`muscle_layer.py\` yeni \`CurveMuscleLayer\`: tek ortak dış/iç köşe
  havuzu. Komşu iki hacmin yan duvarı aynı indeksleri ters sargıyla
  kullanır (ortak hareket). İçte yalnız konveks, yaklaşık düz iç
  yelpazeleri kaldıran seyrekleştirme; hiçbir duvar köşesi kaldırılmaz.
  Kemik sınırı mevcut kemik implicit form ve düzgün birleşim/kesimlerinden,
  karşı deri sınırlaması gerçek üçgen ışınından, ayrıca yerel eğrilik.
  Kas geometrisinde voksel yok.
- Efor ve tutunma yolunun boy oranı kabarıklığı etkiler. Anatomik hacim
  açığı dışarı itmez. Her grup için dinlenme ve dörtnal efor 0/0,3/1
  kapasitesinden ortak görünür pay çözülür; kalan \`hidden_cm3\`
  **meshsiz dolgu**. Her grubun kendi kaynak hedefi ve güven etiketi
  saklanır, tahminler ölçülmüş anatomi diye sunulmaz.
- Anatomik kalınlık kapıları GM 90, BF 60, ST/SM 70, quad 70, gastro 45 mm;
  öteki üst sınırlar veri içinde tahmini. Katman dış sınırı düzeltilmiş
  AĞ-1'den 20 mm. Deri kalınlığı 2,5, yağ 5 mm yaklaşık.

## İki gerçek geometri adayı

1. Bütün at 39.608 üçgen/40 kapalı bölge, çekirdek çözüm 9,70 sn.
   Ortak görünürlük marjı eşitliğinde 27 problemli ortak kenar, masseter
   küçük ada, quad tepe yalnız 0,19 mm. Aynı eşitlik eğrilerinde gerçek
   işaretli uzaklık korundu; masseter üst sınırı ve TFL/quad ayrımı
   elle düzeltildi.
2. Son aday **35.398 gerçek üçgen** (dış 15.446, seyrek iç 10.588, yan
   duvar 9.364; iki taraf ve iki duvar yönü sayımda). 1.049 ortak
   duvarın hepsinde aynı indeks ve ters sargı; açık/çok yüzlü kenar 0.
   Quad tepesi 17–17,62 mm; masseter tek parça. Ancak quad her iki
   yanda iki bileşen kaldı; aşağıdaki FAIL kapıları geçmedi.

## Son fiziksel test — FAIL

\`check_muscle_layer.py --kat2 --self-test\`: PASS (barycentrik imzalı
kesme, ortak sınır, 17 hata enjeksiyonu). Gerçek test 16,97 sn; 6 durum
aynı topolojiyle (dinlenme ve dörtnal kare 22, her biri efor 0/0,3/1).

| Ölçüm | Sonuç / durum |
|---|---|
| Toplam üçgen | 35.398 / 100.000 — PASS |
| Açık / çok yüzlü kenar | 0 / 0 — PASS |
| Ortak yan duvar | 1.049, hatalı 0 — PASS |
| Tek bileşen | 38/40; sol ve sağ quadriceps 2 parça — **FAIL** |
| Görünür hacim maksimum değişim | %0,00123 (±%3) — PASS |
| Katman dış yer değiştirme | 20 mm (düzeltilmiş baza göre) — PASS |
| Büyük kasların efor 1 tepeleri | 17–20 mm; efor 0→1 en az 14 mm — PASS |
| Kemik girişimi | 8,05 mm (≤1 mm) — **FAIL** |
| Komşu girişim | 0 mm, iki poz × 15.446 gerçek prizma orta noktası — örneklem PASS |
| Gri aralık | deklaratif komşu çiftlerin en yakın sınır örneği maks 183,87 mm (≤10) — **FAIL** |
| Dinlenme aynası | dışa verilmiş üçgende kullanılan köşeler 16,36 mm — **FAIL** |
| Karın altı boyalı alan | 0 mm² — PASS |
| Göz yarıçapı içinde masseter örneği | 0 — PASS |
| Kalınlık üst sınırı aşımı | 0 mm — PASS |
| Süre | 16,97 sn (≤60) — PASS |

Kemik örneği 320.328 gerçek katman köşesi / üçgen merkezidir; kaynak
kemik implicit fiziksel alanı temel alınır (Gaussian yüzey pişirme ağının
tam üçgen mesafesi değildir). En kötü sol trapezius, dinlenme/efor0,
konum (0,10556, 1,42333, 0,34464) m; dışa verilen geometri üzerinden
bağımsız ölçüm 8,0493 mm. Komşu olumsuzluğu için gerçek üçgen kabuklara
ışın-parite ve prizma merkezleri kullanılmış, yalnız yapısal varsayım
değil; fakat sürekli yüzeyin tamamına matematiksel garanti değildir.

Aynada ilk kontrol tüm ortak havuzu içerdiğinden seyrek içte artık
kullanılmayan köşeleri de saymış, 1,76 mm çıkmıştı. Bağımsız dışa
verilmiş **gerçek üçgen indekslerinin iki yönlü** en yakın köşe
kontrolü 16,36 mm (triceps, rest0): iki yana farklı iç yelpaze seçimi de
katkıda bulunur. Test bundan sonra yalnız kullanılan indeksleri ölçer.
Bu katı köşe-topoloji aynasıdır; sürekli yüzey mesafesi diye gösterilmez.
İkinci geometriye ilave düzeltme yapılmadı.

Gri aralık denetimi önceden anatomiyle yazılmış komşu grafı üzerinde
her iki eğri sınırının gerçek köşe ve kenar ortaları en yakın mesafesidir;
bu **en geniş açıklığın alt sınırı**; küçük değer tüm sınırın 10 mm'yi
geçmediğini kanıtlamaz. 10 mm'yi aşan çiftler:

- gluteus_medius / abdomen_side_group: **58.93 mm**
- semitendinosus / gastrocnemius: **88.08 mm**
- latissimus_group / deltoid_scapula_group: **134.63 mm**
- triceps_group / pectoral_group: **183.87 mm**
- triceps_group / forearm_cranial_group: **20.00 mm**
- triceps_group / forearm_caudal_group: **29.44 mm**
- pectoral_group / brachiocephalicus_group: **25.84 mm**

Aralıkların bir kısmında araya başka kas girebilir; bu ölçüm bunları
doğrulamadan yok saymadığı için sonuç FAIL. Kemiğin çıplak alan ve karın
altı dışındaki tüm gri boşluğunun kapanması henüz sağlanmadı.

## Grup grup sonuç (gerçek katman, cm³ ve mm)

Görünür pay ve gizli pay **bir taraf**; iki tarafta aynıdır hedefi,
hacim hatası yukarıda. Yükseklikler iki tarafın büyük değeri, **güncel sıra 0/0,25/1**;
0,3 çekirdek denemesi arşivde saklanır; kalınlık altı durumun maksimumudur. Tümü gerçek üretilmiş
hacimlerden, yalnız render gölgesi değil. Toplam anatomik hedef
149.047,02 cm³; görünen 70.064,28 cm³, gizli 78.982,76 cm³
(iki yan; %53 gizli). Mevcut beş derin dolgu hacmi ayrı kayıt (medial
4.980, neck 3.800, shoulder 2.168, ribcage 6.600, lumbar 2.200 cm³).

| Grup | Görünen cm³ | Gizli cm³ | Rest 0/0,25/1 mm | Gallop 0/0,25/1 mm | Kalınlık mm |
|---|---:|---:|---:|---:|---:|
| semimembranosus | 84,44 | 3275,56 | 3,00/6,50/17,00 | 3,62/7,12/17,62 | 62,60 |
| semitendinosus | 711,85 | 3158,15 | 3,00/6,50/17,00 | 5,00/7,64/18,14 | 62,49 |
| masseter_group | 850,00 | 0,00 | 3,00/6,50/17,00 | 3,00/6,50/17,00 | 24,80 |
| back_long_group | 3392,76 | 2807,24 | 3,00/6,50/17,00 | 3,04/6,54/17,04 | 71,97 |
| trapezius_group | 1071,01 | 328,99 | 5,00/6,50/17,00 | 10,00/10,00/17,30 | 49,50 |
| brachiocephalicus_group | 2059,86 | 1540,14 | 7,22/9,81/17,57 | 7,96/11,21/20,00 | 48,84 |
| deltoid_scapula_group | 1257,12 | 1800,88 | 3,00/6,50/17,00 | 3,04/6,54/17,04 | 54,31 |
| neck_side_group | 4367,07 | 1832,92 | 3,00/6,50/17,00 | 3,00/6,50/17,00 | 66,77 |
| triceps_group | 3106,19 | 2295,81 | 3,00/6,50/17,00 | 4,52/8,02/18,52 | 63,30 |
| pectoral_group | 2024,63 | 2725,37 | 3,00/6,50/17,00 | 10,77/11,68/17,00 | 58,38 |
| gluteus_medius | 4853,79 | 2666,21 | 3,00/6,50/17,00 | 3,00/6,50/17,00 | 76,04 |
| gluteus_tfl | 659,66 | 1180,34 | 3,00/6,50/17,00 | 3,52/6,94/17,22 | 48,59 |
| latissimus_group | 1637,77 | 962,23 | 3,00/6,50/17,00 | 3,00/6,50/17,00 | 40,63 |
| quadriceps | 460,63 | 5159,37 | 3,00/6,50/17,00 | 3,62/7,12/17,62 | 62,65 |
| abdomen_side_group | 4399,44 | 1800,57 | 3,00/6,50/17,00 | 3,00/6,50/17,00 | 40,74 |
| biceps_femoris | 2394,80 | 4555,20 | 5,00/6,50/17,00 | 5,00/6,56/17,06 | 53,52 |
| gastrocnemius | 664,00 | 766,00 | 10,00/10,00/17,00 | 15,01/15,02/17,12 | 40,90 |
| forearm_cranial_group | 452,80 | 407,20 | 3,00/6,50/17,00 | 3,01/6,51/17,01 | 31,46 |
| calf_front | 362,91 | 480,60 | 5,68/6,50/17,00 | 5,70/6,88/17,38 | 30,72 |
| forearm_caudal_group | 221,39 | 1748,61 | 3,00/6,50/17,00 | 3,09/6,59/17,09 | 27,47 |

## Önceki görünüş kapsamı — ayrı geometrik deri rölyefi (0,3 ara çıktı, arşiv)

Kullanıcının gösterdiği gri heykel yalnız görünüş referansı (Gareth Cook'a
atfedilen https://tr.pinterest.com/pin/1548181161704183/; bir görsel
depoya alınmadı, kopya mesh yok). Yeni \`muscle_landmark_relief.py\`
kapalı kas hacmini yeniden çözmeden, **bir kez CC yapılmış gerçek
deri köşelerinde** bağımsız normal yer değiştirmesi üretir (shader/boya
değil). Mevcut ribcage_front/mid/rear segmentleri gerçek eğik
kaburga yerini verir; scapula forms 26–28 kürek sırtı, coxa'nın
kalça ve oturak çıkıntıları, patella ve mevcut flank eğrisi deri
kıvrımı; triceps–lat, BF–ST ve neck–brachio ortak duvar kesişim
çizgileri oluklar; pelvis/kuyruk rig noktaları sağrı orta oluk.
Alt bacakta carpus/tarsus altında kas bileşeni söner. Bu ayrı deri
rölyefi **üçüncü kas geometrisi denemesi değildir**; fiziksel
kabuk, ilk test ve dört FAIL kapısı değişmedi.

| Gerçek ölçülen yeni deri rölyefi | Tepe mm |
|---|---:|
| Kaburga | 4,33 |
| Kürek sırtı | 4,30 |
| Kalça/oturak | 3,28 |
| Patella–karın kıvrımı | 3,49 |
| Sağrı orta oluk | 3,00 |
| Triceps arkası oluk | 5,00 |
| BF–ST oluk | 4,00 |
| Jugular oluk | 3,00 |

Zar eklenmeden önceki arşivlenmiş deride, düzeltilmiş tabana göre rest efor0,3/1 **10,81/20,00
mm**, dörtnal 10,85/20,00 mm. 0,3 kuvvet yaklaşık yarım görünüş
genliğine ulaşıyor; alt 29.434 köşede tepe <0,000009 mm. Kaburga
bölgesinde güçlü ince maskeli 2.440 köşe; deri kas bileşeni hedef
3 mm, ölçülen 0,3/1 maksimumu rest 3,40/4,35, dörtnal 3,55/4,50
mm. Bu **deri bileşeninin** ölçüsüdür, fiziksel lat/abd kabukları
tekrar inceltilmedi; dolayısıyla anatomik birkaç mm fiziksel
kalınlığın kabulü değildir. Birleşik rölyef alan testi PASS 5,49
sn (sonlu, ortak baz/üçgen aynı, 20 mm kapı, 8 özellik mevcut).
Eski orijinal AĞ-1'e göre toplam coarse fark 23,50 mm; bir kez CC
son deri rest max farkı 20,65 mm (düzeltilmiş bazın kendisi de 20,65
mm, kas katmanı ayrı sınırla kontrol edildi).


## Güncel ek kapsam · kas ve zar ayrımı, dinlenme 0,25

Kullanıcının renkli kas referansından tarif edilen zar/kas farkı ikinci
alan türü olarak uygulandı. İlgili görüntüler depoya alınmadı. \`horse_muscle_map.json\`
mevcut 20 grubu \`kind: muscle\` olarak korur, dört ayrı \`kind: fascia\`,
\`closed:true\`, \`contractile:false\` kemiğe yerel periyodik eğri ekler.
Zar için hacim/kasılma çözücüsü, bağımsız kabarma veya kenar oluğu yoktur.
Kapalı eğrileri işaretli uzaklıkla gerçek bir kez CC deri köşelerine
izdüşürüp yumuşak ağırlık oluşturur. 8 topolojik ağırlıklı yumuşatma adımı,
yalnız alttaki mevcut kas yer değiştirmesini düşük frekansta yayar ve
azaltır. Birleşik zar ağırlığı, kenar oluğunu \`(1-w)^2\` ile bastırır;
zar alanının kendisi hiçbir oluk üretmez. Bu gerçek deri pozisyon alanıdır
(boya/shader değil), fiziksel 35.398 üçgenin üstünde ayrı katman.

| Zar alanı | Pozitif sık deri köşesi | Tepe ağırlık |
|---|---:|---:|
| Thoracolumbar: cidago arkası–sağrı geniş sırt bandı | 1.643 | 1 |
| Gluteal: sağrı üst-ön yarısı | 1.146 | 1 |
| Fascia lata: TC altı kısa TFL–patella geniş ön uyluk, quad altında | 1.126 | 1 |
| Ventral/inguinal: karın altı ve kasık önü | 3.194 | 1 |

Birleşik 6.087 köşe (örtüşen zar katları olabilir); 4/4 kapalı eğri,
kesişim 0, kapanış teğeti 0, ayna hatası 0, ağırlık [0,1],
sıfır kas uyarımında bağımsız zar yer değiştirmesi **0,000 mm**.
Tam zar (w>0,99) altında eski adlandırılmış kas oluklarının kalan
tepe değeri 0,000244 mm; geçişte sürekli söner. Zar etkisinin maksimum
azaltımı dinlenme 0,25'te 4,51 mm, efor 1'de 11,80 mm.
Core fiziksel dosyasının SHA-256 özeti işlem öncesi ve sonrası aynı;
dışa verilmiş üçgen, referans, bary dizileri birebir aynı. Bu üçüncü
kas geometri adayı değildir.

**Dinlenme orta sütunu artık kesin efor 0,25**; eski 0,3 PNG öncesi
arayüz çıktısı \`layer_compare_pre_fascia.npz\`, fiziksel 0,3 çekirdek
\`layer_compare_core.npz\` arşivde. 0,25'i eski 0,3 resminden
enterpole etmedik: aynı 35.398 üçgenli çekirdeğin \`state_depths\` dış
alanını ve görünür hacim bisection çözümünü 0,25'te (rest ve gallop22)
yeniden değerlendirdik. Yeni gerçek kabuklar \`layer_effort025.npz\`;
görünür payın maksimum hatası **%0,000514**. Yukarıdaki grup
tablosu bu kesin yeni eforu içerir.

| Son birleşik deri | 0,25 | 1 |
|---|---:|---:|
| Rest tepe mm | 8,77 | 20,00 |
| Gallop tepe mm | 13,45 | 20,00 |
| Kaburga görünür izi tepe mm | 1,385 | 4,328 |
| Güçlü ince maskede rib kas bileşeni rest mm | 3,34 | 4,35 |
| Güçlü ince maskede rib kas bileşeni gallop mm | 3,35 | 4,35 |
| Alt bacak kas kabartısı mm | 0 | 0 |
| Alt bacak kemik kabartısı tepe mm | 3,90 | 3,90 |

Ayrıca gerçek carpus/fore sesamoid/p1 ve talus/calcaneus/tarsal
\(central/t12/t3/t4\)/arka sesamoid/p1 kemik formlarına geometrik
alt bacak izi eklendi (tepe 4,586 mm). Gerçek mc3/mc2_4 ve mt3/mt2/mt4
şaftları uzun kemik izi ve aralarındaki kanalın konumuna kaynak
oldu (şaft tepe 0,728 mm, kanal 0,092 mm: zayıf). Bu açıkça
kemik ve interosseous kanal ipucudur, özel anatomik tendon ağı
üretilmiş sayılmaz. Damar/G-3'e dokunulmadı.
Gri restte rib görünürlüğü azaltıldı; triceps arkası ve patella
olukları nispeten okunur, BF/ST, jugular ve median oluklar daha
silik, efor1 heykel hedefinde belirgin. Yeni tarifin kas sınırı
gereklerinden dorsal/geçişli yelpaze, quad örtüsü ve ön uyluğun
daha düz okunması fasciayla desteklenir; fiziksel core haritasında
kaburga–karın parmak parmak kenetlenmesi, BF/ST'nin tam posterior
2–3 dikey demeti, ayrı 3–4 boyun demeti, küçük trapezius üçgeni ve
bütün posterior kas sınırları **yeniden kurulmadı**; 3. fiziksel
geometri denemesi yok. Masseter önceki geniş arka yanak alanıyla
korundu. Bunlar görsel/anatomik kabulün eksik kalan kısmıdır.

**Güncel appearance field testi PASS 13,57 sn**: 4 kapalı destekli
fascia, exact 0,25 hacim kapısı, sıfır distal kas ve bağımsız distal
kemik, 20 mm birleşik sınır, finite ve referans/core geometri
birebir. \`layer_compare.npz\` gerçek yeni
\`rest_effort025_points\` / \`gallop_effort025_points\` dizileri,
\`fascia_names/weights/union\` alanları ile son çıktı; eski 0,3
sütunu burada yeniden etiketlenmedi. **Core 4 FAIL aynen duruyor**:
quad iki parça, kemik 8,05 mm, gri aralık 183,87 mm, kullanılan
indeks aynası 16,36 mm. Görsel kabul ayrıca yapılır; sayısal
fascia PASS tüm anatomik görünüşün kabulü değildir.

## Görsel inceleme — KABUL YOK

Gri deri, aynı ışık/açı, köşe normalli yumuşak gölgeleme, aynı
topoloji (tek Catmull–Clark); soldan sağa baz / **güncel efor0,25** / efor1,
dinlenme ve dörtnal. Kayıtlar \`docs/dev/.captures/kat2_layer_review/\`:

- \`rest_side.png\`, \`rest_oblique_front.png\`, \`rest_oblique_rear.png\`
- \`gallop_side.png\`, \`gallop_oblique_front.png\`, \`gallop_oblique_rear.png\`

Bağımsız görsel kontrolde omuz ayrımı, boyun şeridi, BF/ST uzun
çizgisi ve masseter okunuyor; alt bacak değişmemiş, efor farkı
görülüyor. Ancak ön gövde kaburga izleri zayıf ve bazı dik tırtık;
gövdenin yanında geniş dikdörtgen lat/abd sınırı kabarık levha gibi,
sağrı bazı sert kıvrımlı. Dörtnal aynı pozda kabartıyı gösteriyor;
omuz/ön gövdede dik tırtıklar, BF/ST çizgisi uzun fakat sert kenarlı;
göğüs ve sırt düz levha/çerçeve izlenimi veriyor. Referanstaki sürekli yelpaze ve yuvarlak,
akıcı heykel biçimi oluşmadı. Kullanıcı incelemesi olmadan görsel
kabul yok; teknik kabul de yukarıdaki dört kapı nedeniyle yok.

## Yeniden üretim

\`\`\`powershell
python -B scripts/test/check_muscle_layer.py --kat2 --self-test
python -B scripts/test/check_muscle_layer.py --kat2 --base docs/dev/.captures/kat2_layer_review/base_fixed.npz --out docs/dev/.captures/kat2_layer_review/layer_compare_core.npz
python -B scripts/test/check_muscle_layer.py --appearance-core docs/dev/.captures/kat2_layer_review/layer_compare_core.npz --base docs/dev/.captures/kat2_layer_review/base_fixed.npz --out docs/dev/.captures/kat2_layer_review/layer_compare.npz
\`\`\`

Bağımsız tekrar doğrulama: self-test PASS (17), aynı dört fiziksel FAIL
11,772 sn; appearance PASS 7,290 sn, son NPZ bütün diziler maksimum
fark 0 (bit-eşit çıktı). Altı PNG ayrıca görsel olarak incelendi.

Gerçek kapalı geometri \`layer_geometry.npz\`; iki taraf, 40 grup,
aynı indexed üçgenler ve altı poz/efor dizisi. \`measured_core.json\`
ilk gerçek ölçüm; \`measured.json\` bağımsız dışa verilmiş ayna ve
kemik denetimi eklenmiş; \`appearance_measured.json\` ayrı deri testleri.
Tüm NPZ/PNG ve ölçüm JSON'ları git dışıdır; repo kaynakları ve bu
rapor dışında kalıcı asset eklenmedi.

## Son kapsam: bağımsız tekrar ve görüntü incelemesi

Self-test 17 PASS; son fiziksel test 10,752 sn, aynı dört FAIL (quad bağlantısı, kemik 8,049 mm, boşluk 183,874 mm, ayna 16,364 mm). Son dört zar ve gerçek efor 0,25 görünüş testi 13,286 sn PASS; iki NPZ tüm dizileri birebir aynı (maksimum fark 0). Altı PNG son veriden yeniden üretildi. Yandan ve arkadan dörtnal görünümünde boyun/omuz ve BF/ST hatları okunuyor; fakat yan gövde düz çerçeve gibi, kaburga geçişleri tırtıklı, sağrı çizgileri sert ve distal tendon/kemik kanalları zayıf. Görsel hedef KISMİ; kabul değildir. İki fiziksel aday sonrası duruldu; KAS-2 ve G-3 başlatılmadı.
