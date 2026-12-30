# HIZ-2 / 5 · Daha koyu, dar parlama ve incelen yele uçları

30 Aralık 2026. Yalnız atın varsayılan uzun saç malzemesi ve üreticisi değiştirildi. SİN-1 / SAÇ-1 C kökleri, doğal dalgaları, tel ve çocuk sayıları, kök ayrımı, fizik sistemi korunuyor. Kaydedilmiş kullanıcı malzemesini/düzenlenmiş saç geometrisini geriye dönük değiştirmiyoruz. Shader/SPV yok.

## Malzeme

| Uzun saç varsayılanı | SAÇ-1 C | HIZ-2 |
|---|---:|---:|
| Melanin | .31 | .39 |
| Melanin kızıllığı | .12 | .12 |
| Roughness | .16 | .13 |
| Radial roughness | .22 | .18 |
| Specular tint | .10 | .84 |
| IOR, tint, randomValue, randomHue | 1.46 / 0 / .035 / .018 | aynı |
| Cinema hair devam sekmesi | 3 | 3 |

Neden roughness tek başına düşürülmedi: lobe daraldığında aynı enerji daha parlak ve beyaz bir pik yapabilirdi. Mevcut `hair_transport.glsl` formülündeki `spec=mix(1,exp(-sigma*.5),specularTint)` fiziksel melanin rengine daha çok ağırlık verir. R lobu normal gelişte göreli hesap:

- Sigma RGB: (1,032 / 1,744 / 3,506) → (1,299 / 2,194 / 4,411).
- Entegre R parlaklığı Y: 0,03300 → 0,01610 (%48,8'i); analitik tepe Y: 0,08658 → 0,06355 (%73,4'ü).
- Boyuna tam yarı-tepe genişliği 26,20° → 21,22°; azimut 40,00° → 32,72°. Bu bir piksel ölçümü değil; aynı mevcut R transport lobunun parametrik referansı. Canlı görsel karşılaştırmayı ana HIZ-2 teslimi yapar.

Kısa tüyün daha önce seçilmiş .34/.36/.76 ve sıcak tint varsayılanına, diğer türlere, bütün saç materyallerinin global varsayılanına dokunulmadı.

## Tutam ucu

`HorseLongGroom.h`: C'nin tasarlanmış mevcut dalgalı eğrisinden çıkmadan, yalnız son %65'inde düzgün parametrik kısaltma. Çoğu tel daha erken biter; doğal ayrı uzun teller eski uçlarına yakın kalır. Başlangıç parametresi, ilk 6 kontrol/16 (kök dahil), kılavuz saç yarıçapı tabanı ve bind yüzleri **bit eşit**. Kök sayıları ve yoğunluk aynı, yeni bir saç katı yok. Üretici ucu yarıçap oranı .065–.110 yerine .034–.059. Native render-time restyle uç yarıçapı 7→4 µm. Kılavuz boyu yeniden gerçek eğriden toplanır; uzunluk ve noktaların birbirleriyle uyumu korunur.

| Ölçü | C | HIZ-2 |
|---|---:|---:|
| Yele boy P05/P50/P95 (cm) | 23,8 / 33,8 / 43,7 | 17,2 / 27,6 / 39,2 |
| Yele en yakın 9 kılavuz boyu std medyanı (mm) | 26,75 | 46,39 |
| Perçem en yakın 9 kılavuz std medyanı (mm) | 15,49 | 23,33 |
| Kuyruk en yakın 9 kılavuz std medyanı (mm) | 39,22 | 60,94 |
| Yele üretici uç yarıçapı medyanı (µm) | 6,94 | 3,69 |
| Yele/kuyruk orta kesit genişliği | %100 | %99,16 / %99,34 |
| Yele serbest tel boyu, C'ye oran medyanı | %100 | %97,19 |

Ortak C kıvrım/başlangıç korundu. Kısalan teller daha geniş eski eğri bölgelerinde bitince uç genişliği doğal olarak farklıdır; kıl sayısı azaltılmamıştır. 2.432 kılavuz ve 109.440 çocuk: **111.872** uzun. Çocuk politikası .33, 12 mm sınır, t² aynı; tüm PCG/alan örnekleme ve kök/çekim özeti C ile **tam eşit**. 109.440 ayrı kök. Yele çocuk kök şeridi 39,45 mm; maksimum çocuk bind hata **0,000211 mm**.

## Dörtnal ve doğrulama

- Üretici native C++ `python -B scripts/test/check_horse_long_groom.py` PASS. Fixture: `docs/dev/.captures/hiz2/look/{Sin1Mane,Sin1Forelock,Sin1Tail}.{bin,json}`. Yeni kaynak üretiminden, eski C kanonik at yüzeyi ve aynı barycentrik kökler. Kısa tüy/deri/kamera/animasyon verileri fixture üretiminde değişmiyor.
- `python -B scripts/test/check_horse_long_children.py docs/dev/.captures/hiz2/look` PASS. `python -B scripts/test/check_hiz2_horse_look.py` PASS. Analitik ve geometri karşılaştırması `look_checks.json`, çocuk ve bağ denetim JSON'ları yanında.
- `python -B scripts/test/check_horse_long_motion.py ../hiz2/look --full --all-ticks`: gerçek arşivlenmiş dörtnal pozları, aynı C++ 60 Hz kılavuz çözücü, kapsüller ve mevcut deriye temas. Yelenin 1.312 kılavuzu × 61 örnek × 30 düğüm/segment ortası = **2.400.960** gerçek deri kontrolünde **0** içeride. Maks kılavuz kök hatası 0,000084 mm; uç gecikme RMS **11,59 mm**, farklı tutamlar arasındaki gecikme dağılımı medyanı **9,69 mm**. Daha kısa tellerin salınımı önceki uzunlara göre doğal olarak azalıyor; tek ortak rijit hareket yok. Canlı GPU çocukların her anki tam eğri temasının ayrı kabulü bu testten çıkmaz.
- BodyMane.cpp gerçek VS2022 Release seçeneklerinde C++20 `/Y- /Zs`: Studio 29,34 s / Player 28,37 s PASS. Tam proje derlemesi çalıştırılmadı. Diğer HIZ-2 maddelerinin hız/işlev kabulü bu raporun kapsamı değil.
