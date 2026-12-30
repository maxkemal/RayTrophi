# AĞ-2 · KAT-2 1b Deri yüzeyinin düzeltilmesi

**KISMİ / kabul edilmedi.** İki aday, üçüncü deneme yok. KAT-2 haritası dört yumuşak gölgeli görüntü olarak hazır olduktan sonra başlandı. Harita geometrisi aynen saklı. Yalnız atın ayrı topoloji prototipinde değişiklik (body_topology.py + horse_topology.json); body_cage.py, horse.json, kas, rig, C++ ve diğer türlere dokunulmadı.

## Sonuç

| Ölçü (baş hariç, sabit anatomik kapsam) | Önce (AĞ-1) | 1. deneme | 2. / son deneme | Kabul |
|---|---:|---:|---:|---|
| Komşu açı medyanı | 4,114° | 3,785° | 4,204° | bilgi |
| Komşu açı P99 | 35,744° | 34,156° | 32,642° | bilgi |
| En büyük komşu açı | 179,338° | 153,550° | 93,398° | ≤60° FAIL |
| 20° üstündeki kenar | 416 | 415 | 660 | ≤60 FAIL |
| Bir ek Catmull–Clark P99 | 16,652° | 15,482° | 17,327° | ≤10° FAIL |
| En/boy P95, en uzun/en kısa kenar | 5,102 | 4,029 | 3,077 | ≤4 PASS |
| Karşı kenar çiftleri ortalamasından aspect P95 | 4,867 | 3,768 | 2,985 | karşıdenetim |
| Çift yönlü örneklenmiş siluet sapması | 0 | 26,146 mm | 3,9494 mm | ≤4 mm PASS |
| En büyük aynı indeksli köşe hareketi | 0 | 30,000 mm | 3,950 mm | ≤4 mm son algoritmada sürekli üst sınır |
| Kapalı gövde hacmi | 473,551684 L | 473,549855 L | 473,551684 L | son aday Δ0 (hesap hassasiyeti) |
| Geometri ayna farkı | 0 | 0 | 0 | PASS |
| Kemik ağırlığı ayna farkı, tüm köşeler | 0,24 | 0 | 0 | PASS |
| Köşe / dörtgen | 23.770 / 23.768 | aynı | aynı | ±%10, tümü dörtgen PASS |
| T-kavşağı / açık-manifold dışı / ters sarım | 0/0/0 | 0/0/0 | 0/0/0 | PASS |

**Önemli olumsuzluk:** en keskin 179° katlar yumuşarken yeni orta açılı kenarlar oluştu. 20° üstü kenar 244 arttı, CC P99 da arttı. AĞ-1 denetim yöntemiyle donmuş kapsamda dinlenme minimum iç açı **19,239° → 0,235°** ve yerel ters köşe taşıyan dörtgen sayısı **2 → 68** (tüm gövde 20 → 88). Topolojik sarımın sıfır olması dinlenme yerel katlanmasının sıfır olduğu anlamına gelmez. Omuz 3/3, kalça 6/6 dahil bütün ring sayıları değişmedi. Önceki AĞ-1 pozlu kabulü de geçmemişti; AĞ-2 için 422 pozun tekrar kabulü iddia edilmedi. **Ana gövdeye bağlanmamalı; yeni aday yalnız değerlendirme.**

## Bölge / kenar dökümü
| Bölge | >20°, önce → son | Max önce → son |
|---|---:|---:|
| groin | 176 → 258 | 150.847° → 93.398° |
| hip | 0 → 0 | 13.688° → 11.582° |
| neck_base | 10 → 0 | 28.318° → 19.656° |
| neck_head_base | 28 → 90 | 142.846° → 42.035° |
| shoulder | 116 → 170 | 179.338° → 38.152° |
| tail_base | 86 → 142 | 91.600° → 35.700° |
| trunk | 0 → 0 | 12.093° → 8.099° |

En kötü bölge kasık (93,398°); omuz max 179,338°→38,152°, boyun başı 142,846°→42,035°, kuyruk 91,600°→35,700°. Her 20° üstü kenarın ID, ortam koordinatı ve açısı yerel ag2_attempt2.json içinde (önce/sonra ayrı). Anatomik sınırları sabitlemek için bölge isimleri yalnız başlangıç alanını tarif eder; küçük konum değişiminde bölge eşiğini geçen kenarlar olabilir.

## Ölçüm tanımı
- Maskeyi düzeltmeden önce dondurdum: yüz merkezi z ≤ neck.3–head orta noktası; gövde orta z'sinin arkasında y ≥ hind.wrist (0,58 m), önünde y ≥ front.wrist (0,47 m); kuyrukta z ≥ −0,78 veya y ≥ tail.2 (1,17 m). Her iki komşu yüz kapsamda ise kenar sayılır. 10.850 dörtgen, 21.526 iç kenar. Tek CC'de her eski kapsam yüzü dört alt yüze taşınır, 86.452 iç kenar. Eşikler iki denemede de değiştirilmedi.
- Birim dörtgen normali, iki köşegenin vektörel çarpımı; komşu normalin arccos açısı. Tek CC aynı body_cage.subdivide. En/boy ölçüsü max/min kenar; ortalama karşı kenar çifti oranı da bağımsız olarak rapor. Tarifin önceki 404 kenar/P99 39° sayıları farklı yüz maskesi/aspect tanımıyla üretilmiş olabilir; bu tanım AĞ-1'de 416/35,744° verdi. Eski body_cage kontrolü aynı maskeyle 392/161,408° max, P99 36,432°.
- Kapalı yüzey hacmi yönlü üçgen determinantı. Ayna eşleme birebir (23.770 nokta, 340 orta hat); sol/sağ eş etkiler ve orta hattaki bilateral etkiler bir arada tutuldu, en çok 4 etki, toplam ağırlık hata 3,33e−16.
- İlk deneme teğetsel çevre eşitleme + Laplace ve eski üçgen yüzeyine tüp. Tek yönlü tüp, eski katlanmış yüzlerin arkasında boşluk bıraktı; 26,146 mm çift yön hata, kabul edilmedi.
- İkinci deneme: tüm dörtlü indeksleri sabit. Teğet ön-eşitleme sonrası komşu normal ve log kenar oranı amaçlarının analitik gradyanı, projekte geri-izleme; adım başına her köşeyi 3,95 mm yer değiştirme topuna, simetriye ve sabit maskeye geri projekte eder. Hacim farkı aynı top içinde alan ağırlıklı normal düzeltme ile giderilir. Her iki üçgenin karşılık gelen barycentric noktaları arasındaki mesafe, en büyük köşe hareketini aşmaz (üçgen eşlemesi birebir); sadece örneklem değil, sürekli ≤3,95 mm üst sınırı. Ölçülen çift yön örneklem 3,9494 mm. Bu limit içinde daha ileri düzeltme başarılmadı.

## Üretim ve teslim
- body_topology.make(...) ve CLI --ag1 varsayılan eski AĞ-1'i yeniden üretir; **açıkça** surface_pass=True veya CLI --ag2 ikinci AĞ-2 adayını üretir. Başarısız aday varsayılan tüketicilere verilmez. map.npz'deki float32 points, önceki mesh'imizin float32 dönüşümüyle bit-eşit; triangles birebir eşit. Böylece karşılaştırmada harita tabanı değiştirilmedi.
- Gerçek body_topology maker üzerinden bağımsız ölçüm: ilk 17,55 sn, ikinci 20,07 sn; iki ölçüm de aynı tüm yüzey ve normal denetimleri. Son CLI --ag1 ve --ag2 gerçekten çalıştırıldı, ikisi de 23.770 köşe/23.768 dörtlü, OBJ'nin 6 basamaklı yazım hatası 0,0005 mm, üçgen indeksleri ilgili NPZ ile birebir aynı. Varsayılan AĞ-1 geri korundu; görüntü NPZ'si değişmedi.
- Son iki ağın birebir karşılaştırma girdisi: docs/dev/.captures/kat2_review/skin_compare.npz (before_points, before_triangles, after_points, after_triangles). Birinci/ikinci ölçüm ve keskin kenar envanteri ag2_attempt1.json / ag2_attempt2.json; değerlendirme için aynı klasörde evaluate_ag2.py.
- Önce/sonra yumuşak gölgeli görüntü: docs/dev/.captures/kat2_review/skin_before_after.png (sol önce, sağ sonra). Siluet görsel olarak hemen hemen aynı; omuz/sağrı gölgesi az değişti, kasıkta yerel kırışık kalıyor. Baş kapsam dışında, göz çevresi değiştirilmedi. KAT-2 aşama 2 başlatılmadı.

Bağımsız son ölçüm gerçek üreticiden 18,602 sn, aynı 3 geometrik kapı FAIL ve hacim/ayna/siluet değerleri eşleşti; mevcut rapor ve NPZ değiştirilmedi.
