# H-3 — Eylem denetimi ve kalan türlerin hareket düzeltmesi

> **Durum:** REFERANS — eylem denetimi ve tür düzeltmeleri; kabul, 2026-12-30.

> 2026-12-30. Çevrimdışı kaynak teslimi; yürüme koşu hedefleri PASS, iki yatış klibi kısmi (kalan kök neden aşağıda). C++/canlı Studio/commit yok.

## Denetçi
`python -B scripts/test/check_motion_quality.py` artık 11 tür, 55 gait + 114 action = 169 klip. Eylemler gerçek `rig_actions.solve()` ile doğal 60 Hz'de; gait 48 kare/döngü. 8 yerel sayısal Python worker, tür başına bağımsız; yerel AI ajanı yok. `--workers 1` seri, `--action-fps 30` isteğe bağlı, `--gaits-only` eski kapsam. `--head` solver ve action kaynaklarını git HEAD'den geçici dizine taşır, sonra siler. `--compare` aynı schema/kare/action FPS ister.
Eylemleri `action:NAME` kimliğiyle ayırır, tüm poz ve dönüşleri hash'ler. Gait'in döngü dikişi korunur; action farkları açık aralıkta, son→ilk bağlantısı yok. Action açılarında rig_actions.leg_angles (3B dünya/eklem çerçevesi) kullanılır.
Basma kayması yalnız art arda basan ve hedefi sabit ayaklar; hedef sapması bütün basmalar. `body_contacts` ve `limb_contacts` dönüşmüş küre merkezinden zemin mesafesi, ayrı en derin küre ve kare. Uçuşta göğüs/pelvis orta noktası yerçekimi proxy'si; sadece tanımlı iç uçuş örnekleri 9,81 m/s² ile kıyaslanır; ortalama g ve en büyük sapma, havada basılı paw sayısı, kalkışa göre yükseklik raporlanır. Yerçekimi sapması eşik uydurmadan REPORT; NaN, 1 mm temas sapma/penetrasyon ve uçuşta basılı paw kesin fizik kapıları.
Hem eski hem yeni öz sınama PASS (bozuk body/limb küresi, açık uç, bozuk dönme/sıçrama, yanlış g ve havada basma). Gait eşiği değişmedi.

## Veri ve hareket sonuçları
`wild_feline.json` doğrudan quadruped base, eski feline tamamını koruyup walk/gallop/sprint ayarlarını değiştirir; lynx/puma yalnız motions kimliğiyle bağlanır. İç içe base motor tarafından desteklenmez. `small_canid.json` quadruped base, fox/jackal gallop fold=65 ve lie; bear.json mevcut gallop/sprint ve eylemlerini koruyup walk/recoil ekler. İskelet ölçüleri, çözüm kodu ve at/geyik/ungulate dosyaları değişmedi.

| Tür / klip | Hedef önce→sonra | Arka kalça ROM ° | Diz/topuk en düşük r | Max dönme °/kare |
|---|---|---:|---:|---:|
| lynx walk | topuk sınır aşımı 2,835→0° | 65,97→57,57 | 0,711→0,929 | 16,91→13,40 |
| lynx gallop | sınır aşımı 0→0 | 93,21→80,40 | 0,445→0,948 | 15,31→10,82 |
| lynx sprint | sınır aşımı 0→0 | 104,18→90,67 | 0,131→0,939 | 18,10→15,65 |
| puma walk | sınır aşımı 0→0 | 64,42→56,93 | 0,726→0,934 | 16,76→13,49 |
| puma gallop | sınır aşımı 0→0 | 89,86→77,99 | 0,485→0,951 | 13,71→10,67 |
| puma sprint | sınır aşımı 0→0 | 101,53→88,84 | 0,177→0,944 | 17,88→16,16 |
| fox gallop | ön bilek 4,278→0° | 98,10→98,10 | 0,674→0,674 | 12,19→10,35 |
| jackal gallop | ön bilek 1,203→0° | 99,74→99,74 | 0,735→0,735 | 12,06→10,27 |
| bear walk | diz ROM 82,77→72,64°, adım 15,05→14,06° | 68,50→53,00 | 0,735→0,903 | 17,11→16,59 |

Hareketi küçülterek sonuç alma kontrolü (değerler ölçülen tür ölçeğinde):
| Klip | Adım m önce→sonra | Hız m/s önce→sonra | Gait lift m önce→sonra |
|---|---:|---:|---:|
| lynx walk | 0,779→0,779 | 0,749→0,749 | 0,0464→0,0464 |
| lynx gallop | 2,2258→2,1145 | 5,0245→4,7732 | 0,0788→0,0788 |
| lynx sprint | 3,4314→3,2599 | 9,3768→8,9080 | 0,0603→0,0603 |
| puma walk | 0,840→0,840 | 0,7778→0,7778 | 0,0500→0,0500 |
| puma gallop | 2,400→2,280 | 5,2174→4,9565 | 0,0850→0,0850 |
| puma sprint | 3,700→3,515 | 9,7368→9,2500 | 0,0650→0,0650 |
| fox gallop | 1,1025→1,1025 | 3,4582→3,4582 | 0,0683→0,0683 |
| jackal gallop | 1,3125→1,3125 | 3,7732→3,7732 | 0,0813→0,0813 |
| bear walk | 1,0698→1,0698 | 1,0055→1,0055 | 0,0735→0,0441 |

Sadece lynx/puma gallop/sprint adım ve hız %5 azalır; bear lift %40 düşer, hızı aynı. Bütün 14 uçuşlu eylem poz hash'i eşit; kalkışa göre sıçrama yüksekliği 54,60–323,01 mm önce ve sonra aynı: ör. fox 79,16 mm, jackal 104,73 mm, lynx 137,01 mm, puma 158,66 mm, bear 205,01 mm.

## Eylemler: en kötü bulgular ve çözüm denemeleri
İlk üç global fizik bulgusu fox lie sağ/sol ayak hedefi 121,92/121,03 mm ve horse roll sağ arka bilek küresi 110,00 mm. Horse ve red_deer (90,73 mm roll) D-1 korumasında; dokunulmadı. Köpek/kurt kapsam dışında. En kötü üç **yetkili benzersiz klip**: fox lie, jackal lie, bear recoil. 30 Hz çoklu aday araması, ardından aşağıda tam 60 Hz doğrulama. Hiçbir basma etiketi değiştirilmedi; yatış süresi, ana yatış derinliği ve recoil z hareketi aynı.
Fox/jackal lie: geçiş pitch×0,5, ara y -0,08 m (referans ölçekte), ön aşırı lean×0,5. Bear recoil: pitch×0,7, recoil anında y -0,03 m; z=-0,18 ve süre aynı.
| Klip | Hedef sapma mm | Basma kayması mm/kare | Gövde / uzuv penetrasyon mm | Sınır aşımı max ° | Fizik FAIL |
|---|---:|---:|---:|---:|---:|
| fox lie | 121,92→29,50 | 7,64→2,77 | 8,27→8,27 / 4,25→0 | 52,75→8,84 | 8→6 |
| jackal lie | 77,14→23,90 | 5,45→1,37 | 3,77→3,77 / 0→0 | 51,55→9,16 | 7→6 |
| bear recoil | 58,03→0 | 18,74→0 | 0→0 / 0→0 | 0→0 | 4→0 |

Yatışlar **kısmi**: çözücü hedefi uzanma mesafesine/eklem limitine kısıyor (`rig_motion.py:193–201,232–233`); denenen 30 Hz adayda fox/jackal kalan erişim oranı 1,146/1,105. `rig_actions.py:172–190` hedefi üretir, :192–195 yalnız dikey ayak yüksekliğini düzeltir, yatay erişimi / eklem sınırındaki hedef kaybını çözmez. :145–156 gövde temasını leg çözümünden önce alır ve :196–198 nihai küreleri yeni düzeltme olmadan raporlar; sol arka bilek gövde küresi kalıyor. Bu sınır çözücü/temas-IK iyileştirmesi gerektiriyor; veriyle sahte basma etiketi veya limit gevşetilmedi. At/geyik roll ve dog lie kapsam dışı rapor olarak kaldı.

## Yan ölçümlerde kötüleşme / değişen ROM (rapor, yeni ret eşiği değil)
| Klip | Diğer ölçü önce→sonra |
|---|---|
| bear walk | arka topuk ROM 38,80→75,59°, max adım 7,81→11,56°; limit 0 |
| bear recoil | arka diz/topuk r -0,072→-0,483 (döngü olmayan recoil için gözlem), kontakt ve dönme iyileşti |
| fox lie | sol/sağ diz-topuk r -0,076→-0,381 / 0,069→-0,259; ön omuz ROM max 30,09→51,46°, dirsek ROM max 28,00→51,21° |
| jackal lie | sol/sağ r 0,238→-0,269 / 0,287→-0,207; ön omuz ROM max 26,86→53,81°, dirsek 23,39→54,43°, sol arka açısal ivme 7940→10477°/s² |
| lynx walk/gallop | topuk ROM max 35,81→53,41° / 31,58→47,10°; limit 0 |
| puma walk/gallop/sprint | topuk ROM max 35,15→54,62° / 31,45→48,36° / sağ 34,53→43,22°; limit 0 |
Topuk ROM artışı, diz-topuk ilişkisinin düzelmesiyle birlikte, tek başına fizik arızası değildir; oturma hareketleri farklı temas dizileri gösterebilir.

## Tam koşu ve kabul durumu
169 klip başlangıç 28,17 sn, son 39,32 sn (60 sn sınırı altında). 12 hedef klip değişti; kalan 157 bit-eşit, yeni/silinen 0. At/geyik tüm gait+action, köpek/kurt ve ev kedisi bit-eşit. 55 gait: 0 FAIL, hedeflenen gait sınır aşımı 0; eylemlerle birlikte toplam 141→134 fizik ölçütü FAIL. Bu yeni açığa çıkan hataların tamamının çözüldüğü anlamına gelmez.
`check_horse_gait.py` eski kedi hash satırı çıkarıldı; köpek 895734f239e970ae, kurt a2626ca1a9804852 aynı, H-1 bekçi PASS. Değişen dosyalar veri + iki test + bu belge; C++ derleme yok. Asset kopyaları normal build ile taşınacak.
