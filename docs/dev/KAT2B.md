# KAT-2B — Kasın kabarma biçimi (tek aday, KISMİ)

KAT-2B tarifine göre yalnız dış deri biçimi değişti. Mevcut 35.398 üçgenli fiziksel kas çekirdeği, ortak duvarlar, imzalı eğriler, AĞ-1 düzeltilmiş taban, gerçek deri üçgen indeksleri ve NPZ referansları değişmedi. Yeni hacim çözümü, harita, C++/shader veya GÖZ-1 değişikliği yok. KAS-2 başlatılmadı.

## Uygulama

- `muscle_bulge_profile.py`: 20 bilateral mevcut bölgenin imzalı eğrisinden CC örnekleme, gerçek yüzey grafiğinde kontur uzaklığı, iki tutunma ucuna sin² sönüm; 25 mm fiziksel ısı filtresi ve sıfır eğimli rim. Dışta tam 0; açıkta ayrı negatif çizgi uygulanmaz. 20/20 tepe veride (zar ve diğer dış deri önlemleri öncesi); kontura 1 mm içindeki en büyük değer 0,007014 mm, ayna 0.
- `horse_muscle_map.json`: yalnız görünüş parametreleri, grup başına tepe tahmini. Eski kapalı eğriler ve hacim verisi aynı.
- `muscle_lower_relief.py`: gerçek carpus/talus/calcaneus ve metacarpus/metatarsus eksenleri, splint kemikleri ile tahmini arka kiriş yönü; eklem 5,4 mm, şaft/kiriş 5,2 mm ve kanal 4,20 mm (kısıtlama öncesi); distal kas 0 mm.
- `muscle_kat2b.py`: latissimus posterior eğrisiyle kaburga alanını sınırla (4,328 mm tepe), fasciayı koru, KAT-2 efor 0,25 dış derisini yalnız alt bacak/kaburga ve güvenlik düzeltmeleriyle güncelle (medyan değişim 0; P95 3,84/3,85 mm, en büyük 11,94 mm). Efor 1 yeni kubbe alanı; iki pozun tam yer değiştirme tepesi 19 mm. Üç gradient geçişinde kemik düzeltmesi ve 14 yerel düzenleme geçişi tek adayın içinde gerçekleştirilir; ikinci aday yok.
- `make_kat2b_skin.py`: donmuş KAT-2 arşivinden yeni ayrı NPZ; `check_kat2b_skin.py`: yerel ajanın bağımsız denetimi; sentetik hata enjeksiyonları PASS. Dış yüzeyde gerçek vertex/kenar orta nokta/üçgen ağırlık merkezi SDF ölçümü. Girdi fiziksel geometri hash aynı, baz ve indeksler bit-eşit; üretim 27,30 sn.

## Tepe tablosu (zar/kısıt öncesi)

| Grup | Hedef mm | Ölçülen mm | Kontur 1mm tepe mm |
|---|---:|---:|---:|
| semimembranosus | 12.0 | 12.000 | 0.000237 |
| semitendinosus | 12.0 | 12.000 | 0.000593 |
| masseter_group | 12.0 | 12.000 | 0.000822 |
| back_long_group | 3.0 | 3.000 | 0.000043 |
| trapezius_group | 5.0 | 5.000 | 0.000004 |
| brachiocephalicus_group | 8.0 | 8.000 | 0.001026 |
| deltoid_scapula_group | 10.0 | 10.000 | 0.000447 |
| neck_side_group | 11.0 | 11.000 | 0.000096 |
| triceps_group | 19.0 | 19.000 | 0.001601 |
| pectoral_group | 12.0 | 12.000 | 0.000059 |
| gluteus_medius | 19.0 | 19.000 | 0.000278 |
| gluteus_tfl | 11.0 | 11.000 | 0.007014 |
| latissimus_group | 5.0 | 5.000 | 0.000002 |
| quadriceps | 12.0 | 12.000 | 0.000013 |
| abdomen_side_group | 3.0 | 3.000 | 0.000034 |
| biceps_femoris | 18.0 | 18.000 | 0.000871 |
| gastrocnemius | 9.0 | 9.000 | 0.000289 |
| forearm_cranial_group | 9.0 | 9.000 | 0.001703 |
| calf_front | 9.0 | 9.000 | 0.001828 |
| forearm_caudal_group | 9.0 | 9.000 | 0.003391 |

## Dış deri, gerçek son NPZ (KISMİ; gate FAIL)

| Poz / efor | Ters üçgen | Yeni >25° | Kemik girişi mm | Ayna mm |
|---|---:|---:|---:|---:|
| rest/base | 0 | 0 | 11.0220 | 0.000000 |
| rest/effort025 | 0 | 1115 | 10.6475 | 0.000000 |
| rest/effort1 | 0 | 14 | 11.1643 | 0.000000 |
| gallop/base | 0 | 0 | 11.3442 | poz asimetrik |
| gallop/effort025 | 5 | 1212 | 10.6475 | poz asimetrik |
| gallop/effort1 | 0 | 15 | 11.2550 | poz asimetrik |

Önceki KAT-2 dış deri aynı bağımsız ölçümde efor1 ters üçgen 20/40, yeni keskin kenar 558/672 ve kemik 11,02/11,54 mm. Yeni adayda efor1 ters yüz 0/0; keskin kenar 14/15 (FAIL, hedef 0), ayna PASS. Efor 0,25 dörtnal 5 ters üçgen (FAIL). Efor1 kemik 11,16/11,25 mm (FAIL); en kötü rest baş bölgesi centroid, gallop arka eklem. Bunlar tabanda da mevcuttur, adayın yerel düzeltmesi ile tamamen giderilmedi. Diğer iç hacim eski dört ölçüm (quad iki parça, iç ayna, gri aralık 183,87 mm, iç kemik 8,05 mm) kayıt olarak durur; yeni hacim çözümü yapılmadı, iç duvar kırpması uygulanmadı. Yeni kabul kapıları iç taraftan bağımsızdır.

## Görsel

Aynı iki poz / üç kamera / üç sütun tamam. Efor 1 önceki kare levha ve sert çerçevenin çoğunu kaybetti; daha yuvarlak fakat kasların bir kısmı dinlenmeden daha az belirgin, bazı tırtıklar/omuz çizgileri ve tarsal halkalar kalıyor. Alt bacakta uzun kiriş kanalı okunur; doğal anatomik görünüş henüz kesin kabul değil. Kullanıcı değerlendirmesi beklenir.

- Altı PNG: `docs/dev/.captures/kat2b_review/{rest,gallop}_{side,oblique_front,oblique_rear}.png`.
- Kanıt: `profile_measured.json`, `skin_measured.json`, `layer_compare.npz` aynı klasör. Önceki KAT-2 görselleri ayrı klasörde korunur.

## Yeniden üretim

```powershell
python -B scripts/test/make_kat2b_skin.py
python -B scripts/test/check_kat2b_skin.py --self-test
python -B scripts/test/check_kat2b_skin.py --skin docs/dev/.captures/kat2b_review/layer_compare.npz
```

Renderer önceki `kat2_layer_review/render_layer.py` modülünün `comparisons(data,pose)` fonksiyonu ile aynı kamerayla çalıştı. Her iki poz ayrı KAT-2B NPZ üzerinden okunur. Sonuç tek adaydır; yeni deneme yok, sonraki paket yok.
