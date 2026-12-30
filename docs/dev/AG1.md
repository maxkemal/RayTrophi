# AĞ-1 · At deri ağının akışı ve katlanması

> **Durum:** AKTİF — KISMİ teslim; koşullu kabul, kalan sınırlar KAS-2'de

**KISMİ / kabul edilmedi. İki adayda duruldu.** Aday isteğe bağlıdır; ana gövde, diğer türler, C++, KAS-1 ve çalışma zamanı değişmedi. Commit yok.

| Ölçü | Temel | İlk aday | Son aday | Kabul |
|---|---:|---:|---:|---|
| Oyun köşe / dörtgen | 23.002 / 23.000 | 23.770 / 23.768 | 23.770 / 23.768 | ±%10, dörtgen: PASS |
| Topolojik ters sarım / T-kavşağı / açık-manifold dışı | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | PASS |
| En kötü pozlu ters dörtgen | 595 (lie:62) | 694 | 564 (lie:64) | 0: FAIL |
| Dinlenme minimum köşe | 1,127° | 9,737° | 8,393° (diğer bölge) | ≥20°: FAIL |
| Uç poz minimum köşe | 0,0153° | 0,0153° | 0,0767° (kalça, kick:9) | ≥8°: FAIL |
| Örneklenmiş siluet / yüzey sapması | 0 | İlk k-NN üst tahmini 10,276 mm; kesin maksimum değil | 3,263 mm | ≤4 mm: PASS örneklerde |
| Geometri ayna farkı / yansımayan yüz | ~0 / 0 | 0 / 0 | 0 / 0 | PASS |
| Kemik ağırlığı ayna farkı | 3,33e-16 | ölçülmedi | 0,24 (orta hat) | **FAIL**, genel sol-sağ geçmedi |
| Omuz tam halkaları, sol/sağ | 1/1 | 3/3 | 3/3 | ≥3: PASS |
| Maks. eklem-yerel kesit kaybı | %93,42, dirsek | eksik konturlar: kıyaslanmadı | %93,59, dirsek | ≤%15: FAIL |
| 422 poz denetim süresi | 40,18 sn | 32,03 sn | 57,44 sn | ≤60 sn |

## Üretim
- Yalnız yeni bodies/horse_topology.json ve scripts/character/body_topology.py. Dokunulmamış body_cage.make temel olarak önce ölçüldü. Oyun ağında sol/sağ altışar şeritte, bir dörtlünün karşı kenarından sonraki dörtlüye kadar kapanan tam çevre bölündü; iki komşu aynı yeni indeksi kullanır. Soket, dirsek arkası, diz, topuk ve ön bilek. İç/dış yönde farklı aralık; 768 yeni köşe.
- Kıvrımla giden gerçek kenar yolları: kasık 9/9, dirsek arkası 9/9 köşe. horse_surface.json yalnız doğrultu için: biceps femoris, gluteus medius, semitendinosus yolları 15/8/17 köşe, iki yanda aynı. Bunlar kaynak yönlü öneri, sanatsal kabul değil.
- İlk aday: kapalı bantlar, kıvrım yolları ve teğet açı iyileştirmesi. Omuz 3 halkaya çıktı fakat pozlu tersler arttı.
- İkinci aday: soket özel köşelerini ve komşu satırları yüzey boyunca taşıma, kaynak yüzeye geri izdüşüm ve aynı LBS içinde sınırlı ağırlık aktarımı. Aktarım, 12 bağımsız sentetik menteşe pozunda kenar diferansiyelini hedefler; animasyon kareleriyle eğitim yok, kemik başına değişim ≤0,24. Dört etki ve ağırlık toplam hatası 4,44e-16. Özel köşeler kontrol bölgelerinde 20→18; tümü çıkmadı. Ağırlık aktarımı katlanmayı iyileştirmeye yetmedi, dirsek kesiti az kötüleşti, orta hatta ağırlık aynası bozuldu.
- Sık ağ bağımsız bir deformer değil: aynı oyun ağına mevcut body_cage.subdivide bir ek seviye. Gerçek CLI ile dışa aktarıldı: 95.074 köşe, 95.072 dörtgen.

## Denetim
- scripts/test/check_skin_topology.py, gerçek yürüyüş/dörtnal/tekme/yatma örnekleri, omuz-dirsek-ön bilek-diz-topuk ve yayılma limitleri, dinlenme; 422 poz. Kas ve poz düzeltmesi kapalı: iki ağda aynı kemik LBS yolunun bağımsız katlanma testi, Studio sonucu değil.
- Dört köşe açısı, en uzun/en kısa kenar, ortak kenarda komşu normal açısı, dört kenarın poz/rest uzunluk oranı. En az bir köşe çaprazı yerel kemiklerle taşınan referans yüz normaline tersse o pozda bir ters dörtgen sayılır. Kısmi katlanma dahildir; bu, **topolojik ters sarımdan farklıdır**. 125° rijit dönüş yanlış alarm vermez, papyon reddedilir.
- Gerçek kapalı halka: 4-valanslı köşede karşı kenardan devam eden, eklem doğrultusuna enine kapalı tur; düzlemde eklem izdüşümü etrafında sarım koşulu. 3 veya ≥5 valanslıların tüm ID, XYZ (metre) ve valansları temel ve son JSON raporundadır.
- Kabul kesiti: nokta ve normal kemik-yerel uzayda sabittir. Her pozda **gerçek deri üçgenleri aynı eklem-yerel düzlemde yeniden kesilir**, eklem izdüşümünü içeren kapalı konturun alanı dinlenmedeki aynı ölçüme oranlanır. Her iki tam raporda eksik kontur 0. Kök kesitleri gövdeyle birleşebilir/ayrılabilir; özellikle dirsekte %93 tek başına malzeme kaybı anlamına gelmez. Bu nedenle aynı üç malzeme halkasının alan vektörü kaybı da ayrıca ölçülür; dirsekte %37,74→%39,52. **İki tanım birbirine karıştırılmadı.** Küp öztesti 125° dönüş+ötelemede 4, iki eksende 0,8 ölçekle 2,56 (%36 kayıp).
- Siluet ölçümü: iki yönde gerçek üçgenlerin köşeleri, kenar ortaları ve üçgen merkezlerinden karşı yüzeye en yakın mesafe. Olası maksimumlar yarıçap gruplu sınır küreleriyle yeniden hesaplanır. Bu örneklenmiş 3B yüzey sapmasıdır, sürekli Hausdorff ispatı değildir.

## Bölge karşılaştırması (temel → son)
| Bölge | Halka sol/sağ veya orta | Özel köşe | Rest min | Poz min (son poz) | Max ters (son poz) | Kemik-yerel kayıp (son poz) | Malzeme halkası kaybı |
|---|---|---:|---:|---|---|---|---|
| groin | 4/4 → 6/6 | 0 → 0 | 78.76 → 75.22° | 24.150 → 12.097° (kick:10) | 0 → 0 (—) | %72.10 → %72.31 (kick:10/L) | %19.05 → %25.16 |
| hip | 4/4 → 6/6 | 4 → 4 | 15.20 → 46.80° | 0.015 → 0.077° (kick:9) | 143 → 139 (lie:204) | %70.39 → %70.49 (kick:10/L) | %19.05 → %25.16 |
| stifle | 13/13 → 16/16 | 4 → 2 | 6.17 → 20.82° | 0.200 → 0.344° (gallop:15) | 146 → 140 (kick:10) | %6.94 → %7.64 (walk:24/R) | %20.20 → %21.49 |
| hock | 12/12 → 13/13 | 0 → 0 | 63.19 → 63.19° | 13.878 → 30.790° (limit:hind.hock:42) | 68 → 12 (limit:hind.hock:42) | %0.97 → %1.06 (gallop:20/R) | %14.68 → %24.27 |
| elbow | 7/7 → 10/10 | 4 → 4 | 1.65 → 19.24° | 0.122 → 0.184° (lie:80) | 80 → 122 (limit:front.shoulder:52) | %93.42 → %93.59 (limit:front.shoulder:168/L) | %37.74 → %39.52 |
| shoulder | 1/1 → 3/3 | 4 → 4 | 30.75 → 29.76° | 0.663 → 0.849° (lie:95) | 70 → 49 (lie:91) | %65.31 → %65.59 (limit:front.shoulder:52/L) | %37.74 → %39.52 |
| neck_base | 8 → 8 | 0 → 0 | 32.99 → 32.99° | 24.154 → 24.154° (gallop:3) | 0 → 0 (—) | %11.74 → %11.74 (gallop:45/C) | %7.10 → %7.76 |
| under_jaw | 6 → 6 | 4 → 4 | 1.99 → 15.70° | 1.214 → 3.439° (walk:35) | 8 → 10 (walk:9) | %1.13 → %1.12 (walk:35/C) | %9.40 → %9.40 |
| carpus | 11/11 → 12/12 | 0 → 0 | 82.34 → 82.34° | 3.634 → 5.370° (lie:187) | 100 → 88 (lie:60) | %25.87 → %28.65 (limit:front.wrist:20/L) | %54.46 → %39.82 |
| other | — → — | 110 → 112 | 1.13 → 8.39° | 0.464 → 3.380° (kick:15) | 154 → 212 (kick:12) | — → — (—) | — → — |

## Son ağ, diğer ölçümler
| Bölge | En/boy maks. (poz) | Komşu açı maks. (poz) | Kenar uzunluk oranı min–maks. (pozlar) |
| --- | --- | --- | --- |
| groin | 4.41 (limit:hind.spread:34) | 131.34° (kick:10) | 0.4838–1.3473 (kick:10, kick:17) |
| hip | 30.93 (limit:hind.spread:-18) | 179.35° (kick:15) | 0.0335–7.6767 (limit:hind.spread:-18, kick:13) |
| stifle | 50.19 (lie:195) | 178.95° (gallop:45) | 0.0452–3.3985 (limit:hind.spread:-18, limit:hind.spread:34) |
| hock | 8.84 (limit:hind.hock:42) | 172.65° (limit:hind.hock:42) | 0.1083–1.4790 (limit:hind.hock:42, limit:hind.hock:42) |
| elbow | 143.66 (walk:13) | 179.59° (gallop:29) | 0.0216–6.7613 (lie:29, limit:front.shoulder:168) |
| shoulder | 18.93 (gallop:23) | 147.70° (lie:123) | 0.1291–3.5406 (lie:29, gallop:25) |
| neck_base | 3.67 (gallop:3) | 41.40° (gallop:24) | 0.6480–2.1612 (gallop:29, limit:front.shoulder:168) |
| under_jaw | 25.35 (walk:47) | 174.69° (lie:123) | 0.1526–4.8696 (walk:47, walk:35) |
| carpus | 12.08 (limit:front.wrist:20) | 179.11° (gallop:45) | 0.0894–1.5053 (lie:29, lie:61) |
| other | 29.56 (limit:hind.spread:-18) | 179.30° (lie:63) | 0.0333–4.8696 (lie:64, walk:35) |

## Tekrar üretim
    python -B scripts/test/check_skin_topology.py --self-test
    python -B scripts/test/check_skin_topology.py --baseline --json docs/dev/.captures/ag1_baseline.json
    python -B scripts/test/check_skin_topology.py --json docs/dev/.captures/ag1_final.json
    python -B scripts/character/body_topology.py --out docs/dev/.captures/ag1_review/game.obj
    python -B scripts/character/body_topology.py --dense --out docs/dev/.captures/ag1_review/dense.obj

Öztest PASS. Gerçek iki ağ denetimi kabul dışı olduğu için çıkış 1 doğrudur. Tam bölge/poz, yüz ID ve özel köşe konumları yerel JSON dosyalarındadır. İki OBJ inceleme çıktısıdır, ürün varlığı değildir. İki deneme sınırında duruldu; entegrasyon yok.
