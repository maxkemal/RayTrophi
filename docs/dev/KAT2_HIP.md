# KAT-2 · Kalça/omuz dikiş halkası yerel düzeltmesi

**KISMİ / dış uyluk 25° kapısı geçmedi.** İki deneme yapıldı; ilk daha düzenli olan aday seçildi, üçüncü geometri denemesi yok. Reddedilen AĞ-2 tamamen söküldü (geometri yolu, CLI --ag2, konfigürasyon); eski AĞ-1 harita tabanı korunuyor. Yalnız scripts/character/body_topology.py ve bodies/horse_topology.json değişti. Baş, kuyruk dibi ve 6 cm komşuluğu dışı geometri değişmedi; C++, rig, muscle map, body_cage ve diğer türler değişmedi.

## Sabit ölçü ve uygulama

- Sol/sağ aynalı dikiş seed'leri eski AĞ-1 üzerinde gerçek komşu quad normalleri arasındaki >25° kenarlarla bulunur. Kalça seed kutusu |x|=[0,085;0,215], y=[0,93;1,015], z=[−0,455;−0,335] m; böylece kullanıcının gösterdiği dış çizgi |x|=0,12–0,19, y≈0,96, z≈−0,36…−0,39 kapsanır. Omuz seed kutusu |x|=[0,075;0,18], y=[0,81;0,915], z=[0,29;0,57] m.
- Seed'den orijinal yüzeyin paylaşılan kenar grafiğinde Dijkstra mesafesi <0,06 m. Kalça z≥−0,52, omuz z≤0,64 ile ayrıca sınırlandırılır; kuyruk/baş yönüne uzamaz. Hip 42 seed, 280 köşe; omuz 82 seed, 534 köşe (iki taraf dahil). Toplam 814/23.770 (%3,42). Maskeler eski indekslere bağlı; son adayın konumuyla tekrar sınıflandırılmadı. Dış denetim |x|≥0,12 m; kenarın iki ucu da maskede. Maskenin sadece bir ucu etkin olan sınır kenarları ayrıca ölçülür.
- 1. deneme: sabit sınır koşullu biharmonik (L.T @ L) yüzey fairing; geodezik collar ağırlığı dikişten uzaklaştıkça yükselir. Konum çözümü sonrası işaretli hacim düzeltmesi yalnız aynı yaka içinde; dış indeks veya bağlantı değişmez. Reddedilmiş global AĞ-2'nin teğetsel yayılması yok.
- 2. deneme: 20 mm köşe sınırı + gerçek komşu normal gradyanı, yerel ters köşeye ve iğne açıya geçişi engelleyen çizgi araması. Dış uylukta 8 keskin kenar kaldı, ancak kalan tepe 91,27° ve omuz minimum iç açı 18,08°'ye kötüleşti. Bu yüzden ilk aday daha temkinli seçildi. İlk adaydaki 23,504 mm köşe hareketi / 21,154 mm çift yönlü yüzey sapması yalnız yerel çukuru yuvarlatan bölgede; genelde 20 mm sınırını sağlayan global sonuç olarak sunulmaz. KAT-2 katman yüksekliği ayrı olarak düzeltilmiş gri base ve eski AĞ-1'e göre raporlanmalıdır.

## Ölçü

| Ölçü | AĞ-1 | 1 / seçilen | 2 / seçilmedi |
|---|---:|---:|---:|
| hip dış max° | 121.517 | 36.531 | 91.273 |
| hip dış >25° kenar | 20 | 12 | 8 |
| hip yaka bütün max° | 149.616 | 150.401 | 158.378 |
| hip yaka bütün >25° | 58 | 52 | 46 |
| hip yaka dış sınırı dahil max° | 149.616 | 150.401 | 158.378 |
| hip yaka dış sınırı dahil >25° | 68 | 62 | 56 |
| hip yerel minimum iç açı° | 20.820 | 30.741 | 34.273 |
| hip yerel ters yüz | 0 | 0 | 0 |
| shoulder dış max° | 100.607 | 30.644 | 30.346 |
| shoulder dış >25° kenar | 24 | 8 | 8 |
| shoulder yaka bütün max° | 179.338 | 75.470 | 79.204 |
| shoulder yaka bütün >25° | 82 | 66 | 62 |
| shoulder yaka dış sınırı dahil max° | 179.338 | 75.470 | 79.204 |
| shoulder yaka dış sınırı dahil >25° | 82 | 66 | 62 |
| shoulder yerel minimum iç açı° | 19.239 | 25.872 | 18.077 |
| shoulder yerel ters yüz | 2 | 0 | 0 |

| Köşe maksimum kayma | 0 | 23,504 mm | 19,274 mm |
| Çift yön 3B örneklenmiş siluet sapması | 0 | 21,154 mm | 18,413 mm |
| Hacim | 473,551684 L | 473,551695 L | 473,641780 L |
| Baş ve komşuluk dışı pozisyon farkı | 0 | 0 mm | 0 mm |
| Topolojik ters sarım/açık kenar/T-kavşağı | 0/0/0 | 0/0/0 | 0/0/0 |
| Geometri sol-sağ farkı | 0 | 0 mm | 0 mm |
| Ağırlık sol-sağ farkı | 0,24 | 6,245e−17 | 6,245e−17 |

Önemli: dış uylukta 20→12 (≈%40 azalma) >25° ve tepe 121,517→36,531°; dış omuzda 24→8, tepe 100,607→30,644°. **Sıfır koşulu FAIL.** Kalça iç yakanın bir kısmı hâlâ 150,401°'ye ulaşır; bütün kasık kıvrımının yuvarlak/tek olduğu iddia edilemez. İlk adayın iki bölgedeki dörtgen iç açısı minimumu iyileşti, yeni dinlenme ters yüzü yok. Geometri ayna tam, eski AĞ-1 orta-hat ağırlık asimetrisi bilateral etki çiftlerini koruyan dört-etkili projeksiyonla giderildi; kafaya geometri etkisi yok. Quads 23.768, noktalar 23.770, bağlantı ve ID'ler eskiyle birebir. Pozlu 422 hareket kabulü bu işte yeniden yapılmadı.

## Katmana aktarım

- Gerçek üretici: body_topology.make(rig, body) yerel ilk aday; legacy=True veya CLI --ag1 eski AĞ-1. Reddedilmiş --ag2 argümanı ve global algoritması kaldırıldı. --dense yalnız mevcut body_cage.subdivide.
- docs/dev/.captures/kat2_layer_review/base_fixed.npz: points, triangles, faces, weights, before_points. Bilerek ilk adayın test edilmiş verisi; ikinci aday kullanılmıyor. Bu, katman için "doğrulanmış kısmi" girdidir, görsel kabul değil.
- hip_attempt1.json / hip_attempt2.json ölçüleri ve kalan dış keskin kenarların ID, açı, metre koordinatları. Eski KAT-2 map.npz ve AĞ-2 inceleme çıktıları değişmedi. KAT-2 katman aşaması koordinatöre bırakıldı.
