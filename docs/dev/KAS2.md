# KAS-2 · Yağ, bağ ve deri

**30.12.2026 — KISMİ.** Dört gerçek poz, iki bağ ayarı, tek donmuş
kabarma ve ortak destek/yağ/deri çözümü yazıldı; teknik kabul yok.
İlk çalışma arşivlendi; yalnız açık normal/offset uygulama kusuru
için izin verilen dar düzeltme yapıldı ve bir final test. Başka
geometri denemesi yok. Pano, AĞ-1, GÖZ-1, rig, C++, build, Studio
ve commit bu çalışmada değiştirilmedi.

## Donmuş kabarma

\`scripts/character/muscle_layer.py::FrozenBulge\` tek aktif KAS-2
kabarma API'si. KAT-2B'nin **gerçek arşivlenmiş** R (efor 0,25)
ve K (efor 1) vektörleri, \`mix_try.py\` ile aynı üçgen komşu
yarım-adım ortalaması (10/6 tur):
\`\`\`
displacement(e) = sm(R,10) * (leg*(.75+.75*e)+(1-leg))
                + sm(K,6) * leg*e
leg = clamp((rest_y-.62)/.12,0,1)
\`\`\`
14–20 mm arası C1 tanh yumuşak doyum (14 mm'ye kadar doğrusal),
20 mm üstü yok. Efor skaler ve kas başına sözlük olabilir; mevcut
imzalı alanın yumuşak ağırlığı kullanılır. Gerçek kemik yerel
tutunma yolu kısalması pozda etkin eforu artırır. Alt bacakta
R bağımsız: 34.148 gerçek sık köşede efor0→1 fark tam sıfır.
Kabarma tepe e0,25 10,172 mm, e1 19,800 mm. Skaler sentetik
self-test monoton; gerçek vektör alanı 0/0,25/0,50/0,75/1
örneklerinde 163 köşenin yer değiştirme normu bir aralıkta
en çok 0,331 mm azalır (44.956 aktif köşe, R/K oluk vektörleri
yer yer zıt). Tek formül korunuyor, tüm köşelerde mutlak norm
monotonluğu **tam kabul değil**. Eski \`muscle_kat2b.py\` ve
\`make_kat2b_skin.py\` artık yalnız önceki raporun tarihsel yeniden
üretimi olarak etiketlendi, aktif KAS-2 kodundan çağrılmaz.
\`R/K\` NPZ SHA-256 değişmedi.

## Veri, katman ve çözücü

\`horse_muscle_map.json/skin_layer\` dört kemik-yerel C1 karışan
harita: skin_mm, fat_mm, bind, slide_mm. Sırt, yüz, sağrı,
kasık, karın, omuz, skapula sırtı, kalça çıkıntısı, patella,
kaval, dirsek, bilek/topuk ve alt bacak bölgeleri. Gerçek sık
köşe aralıkları: deri 1,278–5,464 mm, yağ **nominal**
1,971–7,037 mm, bağ 0,114–0,947, kayma 2,534–24,222 mm.
Harita aynası 0; 610 sıkı kemik bind köşesi.

Deri kalınlığına kaynak bulundu; bölgeler arasında farklı yöntem/ırk
nedeniyle yaklaşık interpolasyon, yağ/bağ/kayma mühendislik tahmini.
- A topographic analysis of skin thickness in horses,
  DOI 10.1007/s11259-026-11124-4: dorsum yaklaşık 6 mm, inguinal
  yaklaşık 1 mm, 15. kaburga biyopsisi 3,06±0,75 mm.
- 2023 histoloji, PMID 37185892: croup dermis 1,764 + epidermis
  0,036 mm; iç uyluk 0,824 + 0,049 mm. Histolojik ve gross ölçümler
  farklıdır; doğrudan eşitlenmez.
- Equid ultrasound, DOI 10.1186/s13028-016-0243-2: 3. lumbar
  deri+yağ yaklaşık 7,1 mm, BCS≈5,5. **Yağ tek başına** ölçülmedi;
  çalışmalardan farklı sayıları birbirinden çıkarıp kaynaklı yağ
  kalınlığı uydurulmadı.

\`muscle_skin_layer.py::SkinLayer\`: arşivlenmiş R/K ve aynı corrected
AĞ-1 skin mesh'ten bir ortak kapalı **destek yüzeyi**. Dondurulmuş
dış deri alanı - sabit deri - dinlenme yağ derinliği ile üretilir;
bütün 40 kası yeniden hacim çözmez. Ayrı gerçek \`fat_outer\` ve
\`skin_outer\`; sabit deri kalınlığı aynı normal boyunca.
İlk denemede iç ofset yüzey normalinin yeniden kullanılması ve
referans yağ kütlesinin iç alanla karşılaştırılması rest'te bile
yapay şişme/katlanma oluşturdu. Dar düzeltmede aynı **dış taşıyıcı**
alanı ve yumuşatılmış normal ref/pozda aynıdır, fiziksel karşı deri
ışını/eğrilik yağ derinliğini kapasiteyle sınırlar. 39.737 köşede
nominal yağ kapasiteye indirgendi (çoğunda küçük fark).
Alan×derinlik referans nominal 26.386,26 cm³, kapasiteyle
25.921,58 cm³; gerçek kapalı yüzey farkı referans yağ **24.935,32 cm³**.
Bu nominal alan integraliyle gerçek shell hacmi farklı niceliklerdir.

Pozda actual LBS taşıyıcı + frozen tissue displacement, 6 dengeli
antisymetrik yağ kütle akışı (komşuya eşit/zıt), 12 sabit
konum adımı (kenar uzunluğu, ortak destek dışı, bind/slide),
6 sabit yerel kenar/ters yüz onarımı. Son gerçek kapalı
yağ hacmi tek skaler bisection ile sabitlenir; skin thickness
değişmez. Bağlar açık/kapalı aynı ortak destek, aynı düzende
farklı bağ kuvveti. Önceki kare, RNG yok; aynı poz ve giriş aynı
işlem sırası; ayrı poz geçmişi yok. Yağ salınımı/dinamiği bu
offline statik çözümde uygulanmadı; salınım ikincil ileriki iş.

## Son fiziksel ölçüm — bağlar açık

Self-test PASS (15 hata enjeksiyonu). 95.074 sık köşe/190.144
üçgen (tek Catmull–Clark), 23.770 oyun köşesi/23.768 quad.
Actual rig rest, walk kare12, gallop kare22, graze head-y en düşük
kare75. Pinned KAT-2B dinlenme karşılaştırması ve AĞ-1 düzeltilmiş
orijinal referans kullanıldı; mevcut canlı AĞ-1/GÖZ-1 değişiklikleri
yeniden haritalanmadı. Kurulum 11,73 sn, dört sonuç birlikte
37,92 sn (kurulum ve poz üretimi dahil). Poz başına iki ayrı
çözüm ve gerçek parity denetimi dahil süre aşağıdadır.

| Poz | Efor | süre sn | yağ hata % | kemik slide mm | gerilme P95 % | gerçek support içinde köşe | bone vertex mm | yeni/taşınan ters üçgen | yeni >25° | cap mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rest | 0,25 | 5,41 | 0,00416 | 0,0009 | 0,47 | 1261 | 6,78 | 14/8 | 1970 | 12,17 |
| walk | 0,35 | 5,50 | 0,00125 | 0,0617 | 15,02 | 1747 | 10,45 | 271/359 | 2388 | 13,13 |
| gallop | 0,85 | 5,53 | 0,00416 | 0,0954 | 22,13 | 1690 | 7,67 | 115/225 | 2300 | 19,94 |
| graze | 0,25 | 5,50 | 0,00430 | 0,0696 | 29,85 | 1077 | 19,15 | 101/1586 | 2491 | 14,53 |

**PASS:** yağ hacmi ±%3 (en kötü %0,00431), sabit deri kalınlığı
hatası <2,2e-13 mm, kütle akışı muhasebe hatası ~1e-14%, 20 mm
kabarma/poz sınırı, kemikte slide ≤3 mm, bağ açma-kapama etkisi,
her poz ≤10 sn. Gerilme rest/walk PASS, gallop/graze FAIL.
Kapasite sıfır yağ bölgelerinde raporlanan min yağ −1e−13 mm
float yuvarlamasıdır (fiziksel negatif derinlik değil);
testin katı negatif kontrolü olduğu gibi FAIL listesinde saklandı.

**FAIL:** vertex ray parity ile gerçek ortak destek içine giren
deri köşesi 0 değildir; yalnız eşleşmiş normal sütunda 0
giriş iddiası yeterli değil. İç/alt katman kendi kesişmeleri ve
pinned kafa/hip kök kıvrımlarında gerçek parity sonucu kötü.
Rest 1.261'in 735'i kafa, 526'sı iç arka bacak; walk 1.747'nin
1.077/644'ü; gallop 1.690'ın 955/735'i; graze 1.077'nin
649/358'i (kalanlar diğer bölgeler).
Bone form signed field vertexler dışarıda değil; gerçek dış
tri merkezleri dahil bağımsız denetim daha kötüdür (tablo aşağı).
Taşınan rest normaliyle ters ve pose tabana göre yeni ters
üçgenler, >25° yeni kenarlar geçmedi. Önceden var olan pinned
bükülme/katlanma ayrı; yeni skor da 0 değil. Bu sonuç fiziksel
onay değildir.

| Poz | kapalı→açık bone slide mm | bağ farkı max mm | P95 fark mm | game min köşe ° | game ters quad | export gerçek yağ hata % | bone vertex+tri merkez mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| rest | 0,009 → 0,001 | 1,94 | 0,02 | 10,89 | 18 | 0,00417 | 10,93 |
| walk | 0,595 → 0,062 | 4,42 | 0,42 | 3,19 | 87 | 0,00124 | 11,33 |
| gallop | 1,463 → 0,095 | 4,75 | 0,82 | 5,33 | 71 | 0,00417 | 10,76 |
| graze | 0,476 → 0,070 | 8,97 | 0,75 | 7,45 | 276 | 0,00431 | 22,31 |

Pose başına bağ kapalı ve açık ayrı gerçek çözümler; karşılaştırılan
maksimum fark 1,94–8,97 mm, bind işliyor. Game corrective+normal
pişirme, aynı CC özgün köşe descendant'ından orijinal oyun
köşesine örnekleme; gerçek 4 örnek poz, oyun runtime kas/yağ hesabı
yok. \`kas2_game_bake.npz\` kaynak quads + 8 pose delta/normal.
Bütün AĞ-1 suite'in geçtiği söylenemez: bağımsız canlı AĞ-1
\`check_skin_topology\` selftest PASS ama tam FAIL (23.770 köşe,
siluet 21,89 mm, rest min 10,15°, posed .108°, 585 inverted,
halka/alan vb.). Bu KAS-2 selected game 4 poz min köşe/ters
quad da mevcut limitleri geçmedi; AĞ-1 gate değişmedi.

## İlk ölçüm → izinli dar normal/offset düzeltmesi

| Poz | Gerilme P95 % | Yeni ters triangle | Yeni >25° kenar | Actual support içi |
|---|---:|---:|---:|---:|
| rest | 11,24 → 0,47 | 332 → 14 | 5323 → 1970 | 1454 → 1261 |
| walk | 25,92 → 15,02 | 449 → 271 | 5966 → 2388 | 2016 → 1747 |
| gallop | 33,28 → 22,13 | 419 → 115 | 5992 → 2300 | 1970 → 1690 |
| graze | 43,49 → 29,85 | 359 → 101 | 6110 → 2491 | 990 → 1077 |

Belirgin iyileşme ancak özellikle graze ve gallop gerilmesi,
kafa/iç uyluk içe geçmesi ve bone/kenar kusuru kalıyor; üçüncü
deneme ve eşik gevşetme yok.

## Teslim ve yeniden üretim

\`\`\`powershell
python -B scripts/test/check_skin_layer.py --self-test
python -B scripts/test/check_skin_layer.py --out docs/dev/.captures/kas2_review/kas2_compare.npz --viewer docs/dev/.captures/kas2_review/kas2_viewer.npz
\`\`\`

\`docs/dev/.captures/kas2_review/\` (git dışı):
- \`kas2_compare.npz\` dört pose, base/unbound/bound gerçek skin.
- \`kas2_geometry.npz\` gerçek ortak destek, fat-outer, skin/fat
  kalınlıkları, bind ve slide; \`measured.json\` sekiz sonuç.
- \`attempt1_*.npz\` / \`attempt1_measured.json\` ilk tam ölçüm.
- \`kas2_game_bake.npz\` oyun düzeltmesi+normal.
- \`kas2_viewer.npz\` AT-1 için exact final dinlenme e0/e1 ve
  karşılık ortak alt destek; aynı pinli taban+üçgen. İki ayrı
  endpoint çözümü 2,59 / 2,58 sn, yeni geometri adayı değildir.
  Viewer arasında 0–1 lineer interpolasyon yapılırsa yaklaşık
  görsel örnek, tam solve değildir.

Görsel dört poz beklenen aynı ölçek/açıda bind kapalı/açık.
Kabul başarısız olduğundan KISMİ; KAS-2'nin çözülmediği
yukarıdaki kapılar saklanır. Sonraki göreve kullanıcı/koordinatör
kararıyla geçilir.
