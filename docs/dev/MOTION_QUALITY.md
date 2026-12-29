# Hareket kalite denetçisi (Q-1)

> **Durum:** REFERANS — çevrimdışı kabul, 2026-12-30. C++ / Studio canlı kabulü yapılmadı.

`python -B scripts/test/check_motion_quality.py` tüm `plan=quadruped` iskeletleri, kendi `rig.motions["gaits"]` kümeleriyle tarar.
Varsayılan 48 kare/döngü, 11 tür × 5 klip = 55 klip, 220 bacak-klip. Kuşlar ve isteğe bağlı eylemler kapsam dışı.
`--json` bütün ölçüleri, kareleri, birimleri ve boy normalizasyonunu verir; `--save FILE` saklar.
`--head --save old.json` git HEAD dosyalarını geçici dizine açar, ölçer ve siler; `--compare old.json` eşit kare sayısında klipleri karşılaştırır.
`--self-test` bozuk pozlarla kayma, temas, havada penetrasyon, NaN, ROM, sınır, açı sıçraması, ivme, korelasyon, simetri ve karşılaştırmayı sınar.
Normal koşu 0: kesin fizik kapısı geçti; 1: en az bir kapı kaldı. REPORT sonuçları biyolojik kalite kabulü değildir.

## Ölçüm sözleşmesi
- Basma kayması: peş peşe basılan kareler arası ayak dünya hareketi (kökün ilerleme hızı eklenir); hedef sapması gerçek çözücü hedefinden.
- Zemine girme: ayak ucu ve tarak taban yüksekliğinin minimumu; hava ve basma ayrımı. Basma/kayma/penetrasyon eşiği 1 mm (H-1 motor toleransı).
- Kalça: ebeveyn uzayındaki signed pitch; diz/topuk 3B iç açı Pearson r. Sabit seri r=N/A. Limitler rig tanımından, yalnız REPORT.
- Eklem adımı SO(3) geodezik; local açı ikinci farkı ve eklem konum ivmesi döngü birleşimini dahil eder. 180°/kare adım belirsizlik/fizik kapısı; küçük açı/ivme sıçramaları raporlanır, uydurma biyolojik eşik yok.
- Simetri: sağ bacak yansıtılıp touchdown fazına göre periyodik interpolasyonla hizalanır, proksimal ekleme göre uç konumları kıyaslanır.
- Mm/metre bağımlı değerler kalça yüksekliğine bölünür; JSON her ölçüyü saklar. Sıralama FAIL önce, sonra fizik kapısı oranı / boy veya açı ölçeği / ivme-g oranı; farklı birimler için mühendislik önceliklendirmesi, anatomik standard değil.
- Klip karşılaştırması çözücünün ear post işlemi öncesi tüm poz konumları ve local rotasyon matrislerinin SHA-256'sıdır.

## Sonuçlar (HEAD 0cc351c948ed / yerel H-1)
HEAD 12,80 sn; güncel 9,84 sn (sınır 60 sn). Her ikisi 11 tür, 55 klip; sırasıyla 2698 / 2674 sıralanmış ölçü. Öz sınama PASS.
47 klip bit-eşit, 8 değişmiş (horse ve red_deer walk/trot/gallop/sprint); yeni/silinen 0. Köpek, kedi, kurt bütün 5 klipte eşit.
Güncel basma kayması ve hedef sapması < 0,000001 mm, penetrasyon 0 mm; 0 kesin fizik FAIL. Bu, tüm animasyonlar kaliteli demek değildir.

| At sol arka | HEAD kalça ROM ° | HEAD diz–topuk r | Güncel ROM ° | Güncel r |
|---|---:|---:|---:|---:|
| walk | 64,014 | 0,085 | 43,357 | 0,864 |
| trot | 74,801 | -0,066 | 48,746 | 0,804 |
| gallop | 125,175 | -0,140 | 82,577 | 0,938 |
| sprint | 170,128 | -0,412 | 91,376 | 0,929 |

Q-1 HEAD kabulü: tırıs 75±2°, dörtnal 126±2°, r < 0,2 yeniden üretildi.
Güncel ek rapor: bear sprint left_hind kalça ROM 130,72° (kare 10); horse stalk left_hind diz/topuk r=-0,292.
En büyük dönüş adımı cat sprint right_front 33,14° (25); faz hizalı en büyük mutlak asimetri horse sprint left_front 58,28 mm (15; 0,0429 kalça boyu). Bunlar inceleme adaylarıdır, ret eşiği değildir.

## Güncel ilk 15 (ölçüm sıralaması)
| Hayvan | Klip | Bacak | Kare | Ölçü | Değer |
|---|---|---|---:|---|---:|
| cat | sprint | right_front | 25 | konum ivmesi | 758,9843 m/s² |
| horse | sprint | right_hind | 12 | konum ivmesi | 744,7084 m/s² |
| red_deer | sprint | right_hind | 12 | konum ivmesi | 744,6825 m/s² |
| horse | sprint | left_hind | 7 | konum ivmesi | 710,1339 m/s² |
| red_deer | sprint | left_hind | 7 | konum ivmesi | 710,1189 m/s² |
| bear | sprint | right_front | 27 | konum ivmesi | 667,3927 m/s² |
| bear | sprint | right_hind | 11 | konum ivmesi | 626,7032 m/s² |
| bear | sprint | left_front | 30 | konum ivmesi | 581,2762 m/s² |
| bear | sprint | left_hind | 5 | konum ivmesi | 566,6083 m/s² |
| cat | sprint | left_front | 30 | konum ivmesi | 563,9775 m/s² |
| red_deer | sprint | left_front | 32 | konum ivmesi | 544,4266 m/s² |
| horse | sprint | left_front | 32 | konum ivmesi | 544,3854 m/s² |
| fox | sprint | right_hind | 11 | konum ivmesi | 534,6215 m/s² |
| wolf | sprint | right_hind | 11 | konum ivmesi | 518,5273 m/s² |
| dog | sprint | right_hind | 11 | konum ivmesi | 518,2454 m/s² |

H-1 öncesi at/geyik arka bacak ivmeleri en yüksek 892,15/892,12 m/s² iken düştü; güncel en yüksek artık kedi.
Sıralamanın ivme ağırlığı bilinçli olarak eşik değil; diğer şüpheli açı/korelasyon adayları yukarıda ve tam JSON'da.
Kaynak pozları veya H-1 dosyaları değiştirilmedi. C++ derlenmedi, commit yapılmadı.

## H-2 — veriyle düzeltme (2026-12-30, Q-1 karşılaştırması)

Denetçi artık ölçü başına ilk 3'ü hem metinde hem `top3_by_measure` JSON alanında verir (31 ölçü, geçerli sıfırlar dahil); global ilk 15 korunur.
At/geyik stalk: H-1 anahtarları (0°/-30°, lift ×0,6). Ayı gallop/sprint: -10°/-40°, lift ×0,6, adım boyu/süresi aynı.
Kedi walk/gallop/sprint: fold=55°, hind=0°/-30°, stride ×0,95/0,86/0,90, walk duty=0,60; diğer süre/fazlar aynı.
Kedi ve ayı ayrı motion kimliğine geçti. C++ yükleyicisi iç içe base kabul etmediği için cat.json feline override'larını (eylemler dahil) aynen koruyarak quadruped'e dayanır; bear yalnız iki klibi override eder.

| Tür / klip | En kötü arka kalça ROM ° | En düşük diz/topuk r | Sağ ön dirsek sınır dışı ° | Sağ ön dönme adımı ° |
|---|---:|---:|---:|---:|
| horse stalk | 74,68→51,52 | -0,292→0,756 | 0→0 | 25,76→25,28 |
| red_deer stalk | 74,91→51,51 | -0,288→0,756 | 0→0 | 25,77→25,28 |
| bear gallop | 118,30→80,05 | 0,004→0,938 | 0→0 | 10,82→10,65 |
| bear sprint | 130,72→98,28 | 0,001→0,941 | 0→0 | 12,66→12,66 |
| cat walk | 64,25→53,28 | 0,728→0,921 | 6,35→0 | 24,47→14,25 |
| cat gallop | 89,45→71,22 | 0,492→0,904 | 6,35→0 | 28,73→14,06 |
| cat sprint | 101,20→84,94 | 0,184→0,919 | 6,35→0 | 33,14→20,54 |

H-2: önce 9,14 sn, sonra 9,56 sn; 11 tür/55 klip, 0 fizik FAIL, max basma kayması 1,99e-12 mm/kare. Öz sınama PASS (ölçü başına üçlü/sıfır raporu da sınandı).
`--compare` tam 7 hedef klip değişti, 48 bit-eşit; köpek/kurt, diğer kedi türleri, at/geyik diğer klipleri değişmedi. C++/Studio build/canlı test yok, varlıklar normal build kopyalamasını bekler.

