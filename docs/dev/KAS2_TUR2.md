# KAS-2 · İkinci tur: deri–ortak destek penetrasyonu

**KISMİ / kabul yok (30.12.2026).** ÖNB-1 sonrasında kullanıcı tarafından
istenen tek penetrasyon odaklı aday tamamlandı; başka fiziksel geometri
denemesi yapılmadı. Eski görünüş kalır; bu rapordaki problemli per-pose
bake çıktıları kabul edilmiş oyun deformasyonu değildir. Canlı sayfada
yalnız dinlenme uçları KISMİ etiketiyle gösterilebilir.

## Kaynak ve yöntem

- Girdi \`docs/dev/.captures/onb1_review/{base,frozen,source_map}.npz\`.
  23.770 oyun köşesi, 95.074 sık deri köşesi, 190.144 üçgen. GÖZ-1
  koruması 3.824 köşe ve yumuşak collar. exact dense \`rest_weights\`
  kullanıldı (yeniden hesaplanan ağırlık farkı değil; max fark 0).
- ÖNB-1 kaynak AĞ-1 tam simetrik değildir: coarse mirror max 16,82 mm,
  450 köşe 0,0001 mm üzerinde. Önceki MuscleMap strict mirror girişi
  reddetti; bu ilk solve başlamadan çözülen giriş uyumsuzluğuydu.
  Kaynağı aynalamak yerine eski **kas kaynak alanlarının** gerçek
  \`source_map\` barycentric lineage'ı aktarıldı; mevcut anatomik
  tutunma yolları kullanıldı. Yeni kas haritası/hacim/partition fit yok.
  Kaynak base/frozen ve eski KAT-2 fiziksel 35.398 üçgenli
  \`layer_geometry.npz\` SHA-256 işlem sonrası aynı.
- Donmuş \`FrozenBulge\` formülü ve R/K değişmedi. Yeni GÖZ1 kilidinde
  hem R/K hem final deri konumu sıfır ek yer değiştirme; ÖNB-1
  motor karın/askı/swing koduna dokunulmadı.
- Yeni \`skin_contact.py\`: actual closed support triangle sheared-ray
  **parity** ve yönlü winding sayısı; exact point-to-triangle closest.
  KNN yalnız başlangıç üst sınırı, üçgen çevrel yarıçapına göre
  radius-bucket backstop ile daha yakın olabilecek tüm actual
  üçgenler ölçülür. Test penetrasyon P99 yalnız **gerçek inside
  köşeler arasında**, tüm 95.074 köşeye seyreltilmez; count/max ve
  winding conflict ayrı. Reverse actual support→skin dışta da ölçülür.
- Kök neden tanısında önceki deep parity noktalarının %88–98'i
  en yakın support'a kendi dış normale ters yönde gidiyordu.
  Üç farklı shear ekseninde parity sayımı tutarlı; winding/nearest
  face orientation uyumsuzluğu katlanmış/nested olmayan destek
  problemini gösteriyor. Eski defekte deriyi içeri çekmek veya
  winding 2'ye girip parity'yi değiştirmek doğru düzeltme değil.
- \`SkinLayerRound2\` yalnız actual desired skin dışında kalan
  ortak destek offset köşelerinin **aynı skin+fat fiziksel derinlikle**
  geçerli iç yönünü seçer (normal, taşınmış rest, kemik radial
  ve tangent). Yön geçersizken yalnız yerel yağ kapasitesi
  azaltılabilir; skin kalınlığı sabit, yağ target muhasebesi
  korunur. Geçerli yön yoksa impossible olarak kaydedilir;
  destek global küçültülmez. Closed muscle archive değişmez.
- Deri için üç sabit yerel tur: gerçek winding-zero exterior
  çıkışına bounded contact; yakın duvar gerçek dışa çıkışı
  doğrulanmadıkça kullanılmaz. Kemik implicit form alanı hem
  gerçek vertex hem triangle centroid'de, Newton gradient norm²
  ile yerel düzeltme. 20 mm total cap/slide/GÖZ1 korunur.
  Temas dışındaki güvenli düğümlerde hacim telafisi, ilgili
  temas öğelerini volume solve ile geri sokmaz. No prior-frame state.

## Final gerçek ölçümler (bağlar açık)

PASS self-test: signed winding, exact cube closest, 10 hata enjeksiyonu.
Setup 12,67 sn. Dört poz ve bağımsız çift audit toplamı viewer
öncesi 108,60 sn. Poz başına iki bağ varyantı + actual pose solve
süresi aşağıda; independent reverse/bone denetimi dahil toplam
21,89–23,46 sn/pose, hedef ≤10 sn **geçmedi**.

| Poz | actual inside önce→sonra | inside P99 önce→sonra mm | max mm | >2mm köşe | bone vertex+centroid mm | gerilme P95 % | export yağ hata % | solve sn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rest | 1039 → 608 | 6,85 → 7,14 | 8,22 | 434 | 5,86 | 0,54 | 0,01434 | 15,84 |
| walk | 1221 → 745 | 6,77 → 7,18 | 9,13 | 545 | 5,23 | 17,24 | 0,00098 | 17,08 |
| gallop | 1301 → 798 | 11,96 → 12,30 | 12,97 | 624 | 4,24 | 24,24 | 0,01032 | 16,63 |
| graze | 1450 → 966 | 7,40 → 7,83 | 9,65 | 678 | 58,69 | 40,18 | 0,00075 | 16,74 |

**FAIL:** actual inside P99 <=2 mm dört pozun hiçbirinde sağlanmadı.
Temas köşe sayısı aynı yeni kaynak/aynı adayın ön ölçümüne göre
azaldı (sığ temaslar dışarı çıktı), ancak kalan derin kuyruk
P99 yüksek ve küçük miktarda kötüleşti. Bone <=3 mm dört pozda
FAIL, graze strain <=30% FAIL. Runtime >10 sn. İlk üç
gerilme, fixed skin, yağ hacmi, bağ/slide, eye lock ve 20 mm
sınırı PASS. Bu artık düzelmiş bir fiziksel kas/deri sonucu
değil; başarısız kapıları açık teslim.

Yeni referans yağ hacmi 24.764,50 cm³ (önceki source 24.935,32 cm³;
yeni ÖNB/GÖZ kaynak biçiminden gelen −%0,685). Hacim hedefi
**contact düzeltmesinden önce** alındı, sonradan küçültülmedi.
Yağ telafisi aynı hedefe karşı gerçek kapalı float32 volume
farkından ölçüldü.

## Local destek offset ve reverse audit

| Poz | ilk outside destek | same-depth/yerel geçerli yön | yalnız yağ sıkışan | impossible | max support shift mm | support signed hacim farkı cm³ | final reverse dışta | reverse P99 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rest | 1172 | 180 | 7 | 992 | 5,91 | 4,06 | 1150 | 6,89 |
| walk | 1307 | 210 | 6 | 1097 | 7,00 | 10,18 | 1264 | 7,46 |
| gallop | 1387 | 206 | 3 | 1181 | 7,09 | 10,13 | 1408 | 11,53 |
| graze | 1546 | 399 | 7 | 1147 | 7,53 | 15,01 | 1592 | 7,61 |

Yalnız 3–7 köşede fat compression; yaklaşık pose başına
0,41–1,23 cm³ nominal yağ alan payı, skin thickness farkı 0.
Shared support hacim farkı 4,06–15,01 cm³ (local offset; eski
fiziksel kas archive dosyası bit aynı). "Impossible" sayısı
same physical depth, skin fixed ve test edilen geçerli yönlerde
actual nesting sağlanamayan köşe. Reverse outside final count
ve P99 yüksek; destek/deri çift katlanmasının çözülmediğini
açıkça gösterir, sadece parity flip ile kabul üretilmedi.

| Poz | nearest-outward vs parity conflict | even nonzero winding | local correction P95 mm | local correction max mm | safe fat compensation max mm | yeni/taşınan ters triangle | yeni >25° kenar |
|---|---:|---:|---:|---:|---:|---:|---:|
| rest | 434 | 2 | 0,0072 | 19,99 | 0,01 | 427/428 | 2749 |
| walk | 574 | 1 | 0,0085 | 20,16 | 0,02 | 694/774 | 3282 |
| gallop | 619 | 0 | 0,0131 | 20,07 | 0,02 | 570/784 | 3259 |
| graze | 630 | 1 | 0,0283 | 20,20 | 0,04 | 888/2177 | 4533 |

Yerel değişiklik P95 çok küçük (≤0,0283 mm) fakat küçük sayıda
nokta kuvvetli (~20 mm) oynar; bu nedenle görünüş/penetrasyon kabulü
değil. Başka ters/kenar geometrisi düzenlemesi yapılmadı;
bu eski kapılar henüz geçmedi. Actual max vector baseline
cap her pose ≤20 mm (floating arithmetic ~1e−13). Local
correction ölçüsü iki ayrı çözülen konum arasındaki fark
olduğundan ~20,2 mm olabilir; total baseline cap ayrı.

## Bağ varyantı ve gaze kaynak teşhisi

| Poz | kapalı/açık inside | kapalı/açık P99 mm | kapalı/açık bone mm | açık bone slide mm | kapalı-açık max fark mm | fark P95 mm | protected eye mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| rest | 485 / 608 | 7,21/7,14 | 6,24/5,86 | 0,003 | 28,09 | 0,017 | 0,000000 |
| walk | 626 / 745 | 7,13/7,18 | 5,70/5,23 | 0,775 | 26,38 | 0,498 | 0,000000 |
| gallop | 680 / 798 | 12,30/12,30 | 4,45/4,24 | 0,219 | 23,86 | 0,913 | 0,000000 |
| graze | 737 / 966 | 7,39/7,83 | 56,73/58,69 | 0,365 | 30,31 | 1,018 | 0,000000 |

Bind max farkı büyük ve lokal (23,86–30,31 mm); karşılaştırma
fiziksel temasların farklı lokal çözümünü de içerir,
yalnız bağ katkısının büyüklüğü diye sunulmuyor.

| Poz | ONB posed baseline bone vertex+centroid mm | final bone mm | baseline quad-edge strain P95 % | final strain P95 % |
|---|---:|---:|---:|---:|
| rest | 11,02 | 5,86 | 0,00 | 0,54 |
| walk | 11,02 | 5,23 | 16,07 | 17,24 |
| gallop | 11,02 | 4,24 | 23,08 | 24,24 |
| graze | 64,81 | 58,69 | 38,38 | 40,18 |

Graze önemli regresyonu: önceki KAS-2 gerçek en düşük kafa
\`graze\` kare75 idi; güncel eylem aynı minimum-head seçimiyle
**kare163** (rig matrix max eleman farkı1,97644). İlk üç poz
matrisleri eski ölçümle bit aynı; graze aynı poz değildir.
Yeni graze posed baseline bone64,81 mm; final **58,69 mm**.
En kötü actual triangle centroid cranium (mid), rest kaynak
[13133,26842,53868] baş üstü (y=1,879–1,889; z=1,102–1,112 m),
eye lock false. Ağırlıklar neck.3 %76,04; head %14,65; iki ear
%9,31. Baseline aynı sample cranium penetrasyon62,19 mm,
final58,69. Newton 2,5 mm hedefe gidebilmek için yaklaşık
60,34 mm toplam yer değiştirme gerekir (20 mm cap açık çatışma).
Yeni source/pose strain baseline %38,38, final %40,18;
eski graze %29,85 ile doğrudan aynı frame karşılaştırması
değildir. Source müdahalesi ve iskelet/rig/baş ağırlığı değişikliği
bu turun kapsamında değil. Regresyon gizlenmiyor; graze sonucu
kabul edilmiş deformasyon olarak kullanılmamalı.

Rest/walk/gallop mevcut posed baseline bone yaklaşık 11,02 mm
iken final 5,86/5,23/4,24 mm. Yine 3 mm geçmedi.
P99 giriş kapısı yalnız "count azaldı" gerekçesiyle PASS yapılmaz.

## Teslim

\`\`\`powershell
python -B scripts/test/check_skin_layer_round2.py --self-test
python -B scripts/test/check_skin_layer_round2.py
\`\`\`

\`docs/dev/.captures/kas2b_round2_review/\`:
- \`kas2_compare.npz\`: rest/walk/gallop/graze base ve iki gerçek
  bound-unbound skin dizisi.
- \`kas2_geometry.npz\`: gerçek ortak support/fat_outer/triangles,
  fixed skin, bind, slide, eye lock, actual matrices.
- \`kas2_game_bake.npz\`: **başarısız aday değerlendirme verisi**,
  kabul edilmiş oyun poz düzeltmesi değil.
- \`kas2_viewer.npz\`: exact new source rest_base_points, rest_weights,
  rest_triangles, bound dinlenme effort0/1 actual skin ve support
  endpoints; eye displacement her ikisinde 0. Süre 9,86/10,23 sn.
  Viewer lineer arası yaklaşık; yeni ÖNB/KAVAL salınım/askı
  bağlantıları korunur; eski ONB aktarım dosyaları değişmedi.
- \`measured.json\`: full eight metrics, actual float32 emitted
  inspection and source hashes, support-local history.

C++/Studio/build/git yok. Tek aday (asimetrik girdi uyarlaması
solve başlamadan giriş düzeltmesidir). Sonraki geometri/rig
denemesi yapılmadı; kullanıcı incelemesine KISMİ teslim.
