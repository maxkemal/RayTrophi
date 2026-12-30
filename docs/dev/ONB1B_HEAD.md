# ÖNB-1B / madde 3 — baş derisinin doğru kemiğe bağlanması

**At kafatası kapısı PASS; bilinen mandibula geometrisi kusuru ayrı ve değişmedi.** Gerçek kaynak üzerinde 952 at karesinde ters yüz artışı sıfır; graze ve drink ters yüz sıfır. 11 dört ayaklıda veri ve ölçüm: 10 tür etkin, tavşan eski sonuçta (adayın iki eyleminin izole karelerinde ters yüz artışı).

## Kök neden, yöntem ve kapsam

- Horse baş halkaları 0 ve 1 eğimli kafatasının üst-alt ortalaması ile Chain.at üzerinden sırasıyla %12.8 ve %5.5 head ağırlığı alıyordu. Mandibula çevresindeki deri de neck.3 ağırlığını miras alıyordu. Bir anatomik bölgeyi orta-nokta en yakın eklem hesabıyla seçmek bu geometride yanlıştı.
- `scripts/character/head_binding.py` ve `RayTrophiStudio/source/src/Animation/BodyHeadBinding.h` özel helper. `body_cage.py` ve `BodyCage.cpp` kaba gövde halkası oluştururken çağırır, mevcut lip, jaw, lid, ear üretimi ve subdivision/max4 yolu aynen yürür. Yeni pozisyon taşınmaz; kod doğrudan kas ağına uygulanmaz. Kas eşlemesi yeni deri ağırlığından yeniden kurulur. AĞ-1 hinge refit kafa dışında kaldığından yeni ağırlıklar korunur.
- Tür verilere `head_band` (enabled, neck_collar_head_share .5, throat_release 1.0, tahmin) eklendi. Kafa halkası 2 ve ilerisi, geri kalan halkalarda dorsal/lateral kafa rigid head; geçiş yalnız son boyun halkası ve ilk iki kafa halkasının ventral dört sütununda smoothstep. Ağız/mandibula ve göz/kulak detay ağırlıklarını mevcut authoring daha sonra yazar. İki deneme: ilk bütün baş halkaları rigid ve .5 son boyun, horse graze112→133, drink100→126 ters; yeni tersler gırtlakta y1.557–1.649,z.859–.888. İkinci, yalnız o ventral arkı korudu; yeni tersler sıfır.
- Baş ve göz geometrisi bit eşit, post-subdivision top4/normalize korunur. 11 türün tümünde >.99 eye/lid/ear çekirdek ağırlıklı noktaların ilgili sütunları aynen bit eşit (at 362 köşe). Komşu geçişte ağırlık normalizasyonu nedeniyle en büyük special değişim horse .01582, hare .02361 (hare pasif). Rest elle hareket ettirilmedi.

## Ağırlık ve ters yüz

Gerçek `body_cage.make` aday karşılaştırması; rest points/faces bit eşit. ROI: head joint önünde horse 5–15 cm (diğer türlerde head->tip uzunluğu oranına ölçekli), yan bölgede, facial özel payı <%1. ROI içinde ventral geçiş de olabilir; bu yüzden medyanın 1.0 olmaması tüm yanak bölgesinin mutlak rigid olduğu anlamına gelmez. Kafanın ön halkaları tamamen head/jaw ve authored facial detaydır; ölçüde kalmış küçük boyun payı korunmuş gırtlak geçişinde.

| Tür | Aktif | ROI köşe | Head+jaw P05 eski→yeni | Head+jaw medyan eski→yeni | En büyük kare ters artışı |
|---|---|---:|---:|---:|---:|
| bear | açık | 100 | 0.698→0.737 | 0.983→0.987 | 0 |
| cat | açık | 56 | 0.755→0.838 | 0.857→0.953 | 0 |
| dog | açık | 148 | 0.592→0.645 | 0.911→0.952 | 0 |
| fox | açık | 140 | 0.567→0.637 | 0.891→0.946 | 0 |
| hare | pasif | 164 | 0.844→0.960 | 0.993→0.995 | 4 |
| horse | açık | 108 | 0.621→0.956 | 0.944→0.992 | 0 |
| jackal | açık | 140 | 0.564→0.635 | 0.889→0.945 | 0 |
| lynx | açık | 76 | 0.731→0.806 | 0.903→0.946 | 0 |
| puma | açık | 118 | 0.708→0.746 | 0.889→0.940 | 0 |
| red_deer | açık | 148 | 0.888→0.989 | 0.988→0.998 | 0 |
| wolf | açık | 144 | 0.569→0.623 | 0.893→0.947 | 0 |

At dört tam klip (her gerçek kare); diğer 10 tür 15 kare/4 eylem. İstenen dört eylem horse/red_deer verisinde var. Diğer türlerde bu isimde klip bulunmadığı için kendi mevcut snap/hold_shake/lunge_bite/roll kullanıldı, yeni eylem üretilmedi. Atın graze 439, drink 301, neigh 121, head_shake 91 kare: en çok ters sırasıyla 112→0, 100→0, 8→8, 0→0. Her karede artış≤0. Geyik drink26→0; diğer 8 etkin türde de hiçbir örnek karede artış yok. Tavşan hold_shake +4 ve roll +3 izole kare, toplam/tepe iyileşse de etkinleştirilmedi; eski make çıktısı tüm points/faces/weights bit eşit doğrulandı.

Test: referans normalin pose ile ağırlıklı rijit dönüşüne karşı posed triangle normal dot≤0 sayılır; saf rijit dönüş ters yüz olarak yanlış sayılmaz. Kapsam neck.2, neck.3, head, jaw, tip, facial özel ağırlıkları baskın üçgenler. `python -B scripts/test/check_head_binding.py --full-horse --out docs/dev/.captures/onb1b_head/head_metrics.json`: PASS etkin adaylar, 85.125s, 1552 gerçek/örnek kare. Ölçüm sırasında horse yalnız active, diğer adaylar opt-in açıldı; etkinlik kararı testten sonra 10/11 tür. Hare pasif bit-eşit.

## Gerçek kafatası / mandibula

Deri kapalı üçgenlerinden iki ayrı eksen odd/even ray dışarı testi; gerçek yüzeye en yakın mesafe, merkez kd-tree ve tüm olası yakın üçgenlerde nokta-üçgen çözümü; nearest-vertex üst sınır optimizasyonu. Bu yalnız ağırlık/mesh tahmini değildir: horse_body ve wolf_body anatomik kemik ağları rigid gerçek animasyonda skin ile kıyaslandı.

At cranium 2.029/16.228, mandibula 890/7.118 örnek nokta; 11 gerçek kare her eylem. Kurt cranium 1.270/10.156, mandible 540/4.315 örnek nokta. İki tür toplam 57.92s. Aşağıdaki maksimum taşma en kötü örnek kare, mm.

| Tür/eylem | Cranium eski→yeni | Mandibula eski→yeni |
|---|---:|---:|
| horse graze | 59.487→0.000 | 6.279→6.279 |
| horse drink | 56.978→0.000 | 5.485→5.485 |
| horse neigh | 0.000→0.000 | 4.166→4.166 |
| horse head_shake | 0.000→0.000 | 2.656→2.656 |
| wolf snap | 0.000→0.000 | 2.131→2.131 |
| wolf hold_shake | 0.000→0.000 | 1.626→1.626 |
| wolf lunge_bite | 0.000→0.000 | 1.626→1.626 |
| wolf roll | 0.000→0.000 | 0.000→0.000 |

En kötü seçili at karelerinde cranium ve mandibula **bütün** köşeler tekrar ölçüldü:

| Eylem/kare | Cranium max eski→yeni (mm) | Dışta cranium köşe eski→yeni | Mandibula max eski→yeni (mm) |
|---|---:|---:|---:|
| graze f263 | 59.487→0.000 | 1612→0 | 6.702→6.702 |
| drink f120 | 57.023→0.000 | 1506→0 | 1.111→1.111 |
| neigh f60 | 0.000→0.000 | 0→0 | 0.743→0.743 |
| head_shake f45 | 0.000→0.000 | 0→0 | 3.092→3.092 |

Gerçek skull ölçüsü (≤5mm) her iki anatomik türde PASS. Mandibula at graze tam karede 6.702mm (76/7.118 köşe), drink örnek max5.485mm: önceki değerlerle bit-eşit, bu geometri işi kapsamında yeniden biçimlendirilmedi. Tam skull doğrulaması 44 örnek kare ve dört kritik karede bütün köşeler; bütün 952 karede yüz ters testi var, bütün 952 karede ayrıntılı bone raycast yok.

Diğer 9 türde anatomik kafa/mandibula dosyası mevcut değil; gerçek kemik taşması iddia edilmez. Body contact küreleri, çarpışma zarfı olarak ayrı vekil denetimdir; kemikten daha büyük olabilir. 48 yüzey örneği/küre, joint başına birleştirilmiş, her mevcut eylemde 5 gerçek kare: 9 tür/36 klip, 101.22s. Vekil maksimum taşma ve en büyük kare farkı (mm):

| Tür | Proxy max eski→yeni | En büyük kare artışı |
|---|---:|---:|
| bear | 102.806→102.806 | 0.000 |
| cat | 1.982→1.698 | 0.063 |
| dog | 15.607→15.607 | 0.000 |
| fox | 11.959→11.959 | 0.000 |
| hare | 39.953→39.953 | 0.000 |
| jackal | 12.947→12.947 | 0.000 |
| lynx | 3.305→3.305 | 0.160 |
| puma | 0.000→0.000 | 0.000 |
| red_deer | 62.338→62.338 | 0.000 |

Tüm proxy tepe değerleri aynı veya daha az. Kedi ve vaşak izole örnekte +0.063/+0.160mm, kendi proxy max değerleri <5mm. Büyük değerler taşması beklenen collision zarfına ait, kafatası denetimi değil. Kanıt: docs/dev/.captures/onb1b_head/head_proxy.json.

## Teslim

- C++ `cl /nologo /std:c++20 /EHsc /Zs /I RayTrophiStudio\source\include ...BodyCage.cpp` PASS; kaynak parity aynı matematik ve aynı veri, gerçek engine runtime build/live yapılmadı.
- Kanıtlar: `docs/dev/.captures/onb1b_head/head_metrics.json`, `head_bones.json`, `head_full_bone_peaks.json`. ÖNB-1B son canlı sayfa `docs/dev/.captures/horse_live/index.html` root tarafından yenilendi.
- 2 deneme bitmiştir, daha geniş kafa veya mandibula geometry düzenlemesi yapılmadı.
