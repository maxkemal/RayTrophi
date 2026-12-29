# D-1L — sık ağdan normal pişirme (2026-12-30)

> **Durum:** REFERANS — sık ağ ve pişmiş normal; kısmi kabul, görünüş D-1M'de, 2026-12-30.

> Yeni 01:20 tarifi uygulandı. Tek kaynak sık geometri; önceki yandan yükseklik resmi tarifi iptal. Kullanıcının A/B/C görsel kabulü bekliyor.

## Uygulama
- `muscle_relief.py`: bölgede seçili 2.920 kaba dörtgen, iki seviyede 4×4 bölünür (23 mm kenar yaklaşık 6 mm); ortak kenar köşeleri bir indeks, komşu kaba yüzler geçiş yelpazesiyle birleştirilir. Ana gövde 23.002 → 67.766 köşe; 135.528 sık üçgen, 203.292 kenarın her biri tam iki yüzce paylaşılır. Sık köşenin kaynak dört köşe/barycentric ve deri ağırlıkları taşınır; ağırlık toplam farkı 3,33e-16. Geçişte konum farkı 0.
- Bölgenin tanımı `Region` (yedi kas, tendonlar, sürücü kök/zincir ve açı limitleri); geometrik bölme, yüzey sınırı, doku pişirme aynı generic fonksiyonlar. At arka bölgesi yalnız örnek veri. En yakın 3B kas kimliğinin değiştiği kenar kesişimleri üçgen içinde birleştirilip ~1 mm örneklenir; 20 mm hedef FWHM oluğu, tendon çizgisi sırtı, geçişte yumuşak sönme. Sol ve sağ aynı aynalı sınır geometrisini kullanır.
- Sık yüzeyde gerçek konum farkı: dinlenme en çok 1,499998 mm, gerilme 3,864234 mm, ölçülen oluk genişliği 18,959 mm, tendon sırtı 1,25 mm. 8.666 köşede etki. En gergin sentetik ızgara pozunun kas boyu değişimi gerilme derinliğini sürer; aynı oluk geometrisi.
- Sık geometrinin gerçek vertex normalleri seyrek yüzün tangent çerçevesine çevrilip iki 605×605 RGB8 atlasa pişirilir (9×9 iç örnek, bir piksel gutter; yalnız bölge yüzlerinde). UV'den bağımsız sık ağ elde etme; preview kaba dörtgen başına UV üretir. Motorun mevcut atlas/bake sistemi ayrı entegrasyon. B fragmanda iki normal dokusunu karıştırır, konumu C gibi itmez.
- B ve C aynı 0–1 açı sürücüsünü bacak başına kullanır. C, B'nin şekil/edge-volume sonrası pozlu yüzeyinden sık köşe interpolasyonu yapar ve normal boyunca aynı ağırlıkta gerçek konumu değiştirir. Kaba şekil ve ince çizgi iki kez uygulanmaz. A mevcut eski bulge yolu.
- `body_viewer.py/.html`: A · Mevcut, B · Oyun, C · Sinematik, Yan ışık. Aynı zamanda aynı animasyon karesi korunur; canlı CPU gönderim ve frame aralığı, mantıksal deri köşe sayısı gösterilir. Küçük dörtgen atlası için B'de bölge köşeleri UV-seam'e göre çoğalır; mantıksal mesh 23.002. C 67.766. Pişen normal resimleri ayrı dosya veya repoya yazılmaz, HTML içinde base64 tutulur.

## Ölçüm ve kabul

| Ölçü | Sonuç |
|---|---:|
| Açık/çatlak kenar | 0 |
| Geçiş displ. / aynalama max fark | 0 / 8,57e-14 mm |
| Derinlik rest/stress | 1,499998 / 3,864234 mm |
| Oluk genişliği | 18,959 mm (15–25) |
| Rest açı ağırlığı | 0 |
| Ağırlık aralığı (gallop/sprint/kick) | 0,00491–0,83625 |
| Komşu kare farkı max | 0,17096 |
| B/C normal farkı ort. (0, .5, 1 ağırlık, ara UV noktaları) | 0,12682° (≤5°) |
| B/C P95 / >5° örnek | 0,20446° / %0,08455 |
| B/C en büyük yerel aykırı | 134,08° (az sayıdaki keskin/çıkıntılı örnek; görsel kabulde kontrol) |
| `check_muscle_relief.py` | PASS 18,74 sn, ≤30 sn |
| `--self-test` | PASS 16 hata reddi, dikiş kenarı ortak |
| `check_skin_effects.py` | PASS 55,38 sn; gallop 4,747≤8 mm, kick 8,313≤10 mm |

Yedi kasın tamamı gerçek komşuluk çizgilerinde. Özellikle gluteus medius–biceps 336, gluteus superficialis–biceps 344, biceps–semitendinosus 1.100 sürekli segment örneği. Bunlar gerçek nearest-ID yüzey sınırı örnekleri; çizginin estetiğine kullanıcı karar verecek.
Tekme sınırı yalnız paket değişikliğine göre 10 mm oldu; dörtnal 8 mm ve diğer eşikler aynı. Self-test 9,5 mm kick kabul / 9,5 mm gallop retini ayrıca doğruluyor.

## Görüntüleyici
İnceleme çıktısı (git dışı, kasıtlı teslim): `docs/dev/.captures/d1l_review/viewer.html` (25,7 MB; kapalı devre, internet gerektirmez). Aynı dosya yeniden üretilebilir:
`python -B scripts/character/body_viewer.py RayTrophiStudio/assets/characters/bodies/horse.json --out <review-dir> --muscles --clips gallop kick`

Chrome izole headless WebGL2/SwiftShader üzerinde A/B/C aynı gallop karesi, rest B/C ve kick A/B/C tıklandı; bütün GL hata kodları 0, konsol hata 0, ayrı screenshot hash'leri (dosyaya yazılmadı). Duraklatılmış gallop CPU gönderim A/B/C 0,4/0,2/0,2 ms, frame aralığı 62,5/13,9/62,5 ms; başsız yazılım GPU ve duraklatılmış cache sonucu, prod FPS karşılaştırması değildir. Viewer canlı hareket halinde güncel değerleri gösterir.

Claude/kullanıcı için üç bakılacak kare (Kalça + Yan ışık, A→B→C aynı kare):
1. Duruş (ağırlık 0; yalnız ince dinlenme oluğu).
2. Dörtnal, 23/48 (0 tabanlı 22; varsayılan duraklatılmış gallop).
3. Tekme, 13/49 (0 tabanlı 12; slider %25, açı ağırlığı iki yanda 0,675).

Visual: yan ışıkta gluteus–biceps ve biceps–semitendinosus sürekli çizgi mi, D-1K kalça/uyluk kaba biçimiyle birlikte doğal mı? Son görsel kabul Claude/kullanıcıda; B/C kalite kararını burada uydurmadım.
C++, motions/, rigs/, anatomy/horse.json değişmedi. Başka paket başlatılmadı; commit / Windows build yok.

