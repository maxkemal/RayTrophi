# ÖNB-1B / 1–2 — kaba kafes ön bacak bağlantısı

**KISMİ; pürüz iyileşmesi güçlü, sayısal mesafe hedefi tam değil.** ÖNB-1'in bölünmüş ağdaki bireysel sıkıştırma `front_attachment_shape` ve `attachment_normal_guard` kodu ve veri anahtarı kaldırıldı. `abdominal_motion`, göğüs askısı, deri kıvrımı verileri, hareket/temas ve KAVAL eklem bandı korunuyor. ÖNB-1 eski yakalamaları tarihsel denemedir; eski `onb1_review.py` aktif yeniden üretim yolu değildir. Yeni denetim `scripts/character/onb1b_fore_review.py`.

## Biçim

- `RayTrophiStudio/assets/characters/bodies/horse.json`: `legs.front.faces=[9,13]` aynı; `seam_m` ön, dış beş, arka, iç beş sırasındaki mevcut 12 kaba kontrol köşesini yumuşakça şekillendirir. İlk 5 ön kol halkası daraldı, arkadaki olecranon bölgesi korunuyor, üst iç dikiş yükseliyor. `ring_front_x_m` halka ön ucunun lateraldeki gerçek ekstansör kas kütlesine doğru kaymasıdır. Arka uç ve göğüs alt orta hattı korunur. 12 ring; yeni kontrol köşesi yok. Halka şekli kemik ve gerçek donmuş kas kabuğunun kesitlerinden tahmin, diseksiyon ölçümü değil. `front_attachment_shape` kaldırıldı.
- `body_cage.py::build` ve `BodyCage.cpp::limbRoot/leg` aynı veri ve aynı kaba köşe sırasını uygular; değişiklik bölme/soft ağırlıklardan önce, kesin bir kapatma/seam bağlantısı. Bölünmüş nokta başına çekme/normal tamiri kaldırıldı. C++ MSVC /Zs PASS (tam Studio derleme/link yok).
- Kaba halka/topoloji sayısı aynı. Fresh AĞ-1 üretimi 23.770/47.536 → dense 95.074/190.144 sayıları aynı olsa da eski KAVAL üçgen dizileri birebir aynı DEĞİL. Bu nedenle eski indeksli kayıt yeni ağa zorlanmaz. KAS-2 son tek fiziksel çözüm kendi fresh mesh ve haritasını oluşturmalı; diğer ajan bu gereksinimle bilgilendirildi. ÖNB-1B head bandı ayrı ajanda, bu rapor baş öncesi yakalamadır.

## Bağımsız denetim

`python -B scripts/character/onb1b_fore_review.py`: **14.46 s** yakalama + 5.88 s iki yönlü dış mesafe/ek kesit analizi. Eşikler değişmedi. Kenar normal açısı için her tarafta ayrı, iki komşu üçgen paylaşan kenarların orta noktası: y .60–.95, signed x .08–.29, z .24–.65, ortalama ilgili front ağırlığı >.50, inner (x<.172) veya posterior (z<.36+(.93-y)/.46*.08). Aynı ROI eski ve yeni.

| Ölçü | KAVAL | Yeni kaba kafes | Kapı |
|---|---:|---:|---|
| Sol 30° üstü kırık kenar | 35 | **0** | PASS ≤35 |
| Sağ 30° üstü kırık kenar | 35 | **0** | PASS |
| Her yan P95 | 6.871° | 7.357° | FAIL ≤7° (0.357° fark) |
| Maksimum kenar açısı | 43.10° | 24.81° | iyileşme |
| Kafes dışındaki uzak yüzeyler | — | **2.918 mm** | PASS ≤3 mm |

Dış maske (ön bağlantı/kol bölgesi haricinde y>1.19, y<.45, z<.12 veya z>.76), iki yönlü 81.255 köşe için KD en yakın köşe üst sınırı; yeni üçgen dizisi farklı olduğundan indeks farkı kullanılmadı. Yüzey mesafesi bu değerden büyük olamaz. P95 ~0.00017 mm; göğüs/karın ve diğer vücut silueti korunur.

Kesitler: y=.60,.65,.70,.75,.80,.85 m. Gerçek skin ve frozen radius/ulna/humerus + deltoid/triceps/extensor/flexor kapalı kas üçgenleri düzlemlerle kesilir. Deri kesit parça uçları ve orta noktaları gerçek kas/kemik kesit segmentine 2B en yakın mesafe. Geniş birleşik yarı-düzlem (dış veya arka, iç) denetimi ve ek olarak tam 90° anatomik yön sektörleri birlikte kaydedildi; böylece eksik iç/ön kas bölgeleri gizlenmez.

| Yüzey ölçüsü (maksimum) | KAVAL | ÖNB-1B | Kapı |
|---|---:|---:|---|
| Geniş dış/arka sol | 82.97 | 39.46 mm | FAIL ≤20 |
| Geniş dış/arka sağ | 82.97 | 40.75 mm | FAIL ≤20 |
| Geniş iç sol | 113.21 | 43.98 mm | FAIL ≤35 |
| Geniş iç sağ | 114.87 | 43.52 mm | FAIL ≤35 |
| Gerçek lateral 90° sektör | — | 26.18 mm | FAIL ≤20 |
| Gerçek posterior 90° sektör | — | 27.07 mm | FAIL ≤20 |
| Gerçek medial 90° sektör | — | 18.89 mm | PASS ≤35 |
| Cranial/ön 90° sektör | — | 43.98 mm | bilgi; önceki geniş sektörde de var |

Örnek gerçek y=.75 kesitinde anterior-açılı deri x,z=(178.2,478.24) mm, en yakın gerçek kas/kemik (205.02,449.30) mm, mesafe39.46 mm; y=.85 iç/ön deri (154.50,443.74) ile mevcut kabuk (166.77,401.50) arasında43.98 mm. Kası olmayan anterior-medial hacimde gerçek kas haritasının desteği sınırlı; deri tamamen bu eksik referansa bastırılırsa önceki kırışık geri gelir. Bu nedenle pürüzsüz kaba kafes tercih edilip mutlak mesafe başarısızlığı açık bırakıldı; yeni harita ve fiziksel damar/deri solve sonucu ayrı kontrol edilecek.

## Görseller / artefaktlar

`docs/dev/.captures/onb1b_fore_review/`:
- `rest_front_under_old_new.png` — gerçek yeni/önceki rest deri, aynı ölçek (sol KAVAL, sağ yeni); iç ön kol ve göğüs bağlantısı pürüzsüz, önceki ÖNB sert kırışıklar görülmüyor. Hafif doğal bağlantı oluğu var. Gerçek görsel incelendi.
- `rest_side_old_new.png` — yan, ön kol daralmış; KAVAL siluetinin kalan kısmı korunmuş.
- `base.npz`, `dense_reference.npz`, `metrics.json`: fresh AĞ-1 ve dense baş öncesi yakalama; KAS/baş güncel kaynakla yeniden oluşturacak. Baş ajanına ortak dosya sahipliği devredildi; bu paket dışında kod/board/Studio yok.
