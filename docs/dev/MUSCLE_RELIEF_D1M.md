# D-1M — pürüzsüz sık ağ ve kas çizgisi (2026-12-30)

> **Durum:** REFERANS — eğri bölme kabul, çizgi yaklaşımı G-2'de kabaran yamalara çevriliyor, 2026-12-30.

## Uygulama
- 01:41 güncellenen madde 1: **yeni bir bölücü yok**. `body_cage.subdivide` tüm kapalı kaba gövdeye iki kez uygulanır. Kaba yüz komşuları hesapta; yalnız seçili 4.798 dörtlünün 4×4 alt ağı tutulur, paylaşılmış indeksler ve D-1L geçiş yelpazesiyle dikilir. Kaba noktaların hareketi 1 mm ile sınırlandırıldı. 60 mm ilave bölge yakası, smoothstep ile konum ve normal farkını sıfıra indirir.
- Aynı Catmull–Clark fonksiyonundan renklendirilmiş bağımsız stencil sondalarıyla seyrek katsayılar çıkartılır. Kaba konum, deri kemik ağırlığı ve pozlu şekil farkı aynı seyrek operatörle taşınır; ayrı bir CC formülü yok. Gizli olmayan kontrol: bağımsız 3 bileşenli sinüs şekil alanı doğrudan bölücüyle ve seyrek operatörle eşleşiyor (maksimum 1,735e-18 m). C, animasyonda kaba konum farkına da 1 mm limit uygular. B/C kaba normalleri aynı dörtlü alan normali hesabını kullanır.
- Üçgenler yalnız aday kas-kas sınırı grafiğini verir. Paylaşılan kenar düğümleri ve üçlü birleşimler oluşturulur; her çiftin en uzun bağlı yoluna karar verilir, 60 mm'den kısa parçalar atılır. Eşit aralıklı filtre, yerel deri teğet yüzeyine geri izdüşüm ve kübik spline ile sürekli yol elde edilir. Mesafeye göre oluk, uçlarda 30 mm smoothstep sönümü, bölge sınırında 60 mm yaka. 10 kas çifti, 7 kas, Achilles sırtı korunuyor. Yüzeyden uzak yeni çizgi boyası yok.
- C'nin gerçek deforme sık konumlarından 5×5 yerel türevle normal çıkarılır, ortak köşelerde birleştirilir. İki oyun atlası bu normalden pişer. D-1L A/B/C, açı sürücüsü, aynı kare ve yan ışık korundu.

## Kabul — bağımsız eski/yeni ölçüm
Eski D-1L doğrusal ağın özgün 95 mm bölgesiyle ve yumuşatılmamış en-yakın-kas kesişim yollarıyla kontrol; yeni ağ 60 mm yaka ekler. Kıvrım ölçüsü her çizgide 40 mm boyunca ardışık iki 20 mm sekantın açısı, 5 mm adımla. Normal ölçümü oluktan >35 mm, tendon etkisi <0,01 ve yakadan ≥60 mm uzak iç ızgara köşeleri; bağımsız referans mevcut CC kontrol ağı üzerinden kübik B-spline limit teğetidir. Yeni ölçüm hem rest hem stress normallerinin P95 maksimumu, 23.952 örnek bölgesi. Eski kontrol iki eşikte de FAIL.

| Ölçü | D-1L | D-1M | Eşik |
|---|---:|---:|---:|
| Sık normal P95 | 4,43748° FAIL | 0,10351° PASS | ≤1° |
| Çizgi dönüş P95 / 40 mm | 43,43260° FAIL | 18,24365° PASS | ≤25° |
| Kaba köşe kayması | 0 mm | 1,00000000000034 mm (FP yuvarlama) | ≤1 mm |
| Çatlak kenar | 0 | 0 | 0 |
| Geometri/normal geçiş hatası | — | 2,22e-16 | ~0 |
| Oluk genişliği | 18,959 mm | 19,047 mm | 15–25 mm |
| Rest/stress yüksekliği | 1,500/3,864 mm | 1,500/3,864 mm | ≤1,5/4 mm |
| B/C ort. / P95 normal farkı | 0,127° / 0,204° | 0,160° / 0,274° | ort. ≤5° |
| Sık köşe | 67.766 | 95.973 | tek kaynak |
| Atlas (iki RGB8) | 605×605 | 770×770 | |
| Deri ağırlığı toplam hatası | 3,33e-16 | 6,66e-16 | <1e-8 |

`python -B scripts/test/check_muscle_relief.py --self-test`: PASS; pozitif kontrol ve hatalı ölçü kapıları.
`python -B scripts/test/check_muscle_relief.py`: PASS 24,71 sn (≤30 sn). Normal atlası >5° örnek oranı %0,0301; maksimum yerel aykırı 147,57° (az sayıdaki keskin/çökmüş yüz, gizlenmedi). Görsel kabul ayrı.

İnceleme: `docs/dev/.captures/d1m_review/viewer.html` (git dışı). A/B/C, Kalça, Yan ışık; duruş, dörtnal 23/48, tekme 13/49. Mevcut D-1L preview'ına dokunulmadı. C++/derleme/commit yok.

Başsız Chrome/SwiftShader WebGL: 41.173.760 bayt HTML; duruş, dörtnal, tekme A/B/C dokuz kontrol, 9 ayrı ekran SHA, GL hata kodu 0, JS/console hata 0. Duraklatılmış CPU gönderimi 0,1–0,4 ms, yazılım GPU frame aralığı yaklaşık 35–62 ms; gerçek zamanlı donanım FPS ölçüsü değil.
