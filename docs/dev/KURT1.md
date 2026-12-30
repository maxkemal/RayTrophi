# KURT-1 — kurt iskeleti ve kas haritası

**Durum: Kas haritası PASS; iskelet KISMİ (aşağıdaki altı hata).** İkinci türün veri paketi, iki JSON ve dört gerçek ortografik çıktı mevcut. `muscle_layer.py`, C++ ve Studio değiştirilmedi. H-5 rig/poz verisine dokunulmadı.

## Veri

- `RayTrophiStudio/assets/characters/anatomy/wolf_body.json`: at ile aynı `raytrophi.osteology.v1` şeması, bölge kimlikleri, 53 kemik/kemik kümesi tanımı (89 merkez/bilateral örnek), 48 kas, 20 kontraktil + 5 dolgu grubu. Serbest scapula (synsarcosis), uzun ve tam radius/ulna, yüksek calcaneus, dört yük taşıyan parmak, uzun bel, temporalis çiğneme grubu içinde, arka uyluk kasları ayrık; at toynağı/kayığı kurt verisine kopyalanmadı. Pati ve kuyruk kemikleri mevcut toplu rig rollerini kullanıyor.
- `RayTrophiStudio/assets/characters/anatomy/wolf_muscle_map.json`: 20 ortak grup, 8 çıplak alan, 4 kontraktil olmayan fasya, kurt için elle tanımlı kapalı eğriler; her grubun `kat2b_peak_mm` tam olarak at değerinin 0.5 katı. Fasya eğrileri de 0 öz-kesişim. Harita deri kafesinin renk alanı, yeni kas hacmi veya kabuk üretimi değil.
- Türe göre dosya seçimi, orijinal kurt quad kafesi, projeksiyon limitleri ve isteğe bağlı derinlik sınırı `muscle_map.py`'ye parametre olarak eklendi; iki checker `--species wolf` alıyor, at varsayılanı ve eşikler korunuyor. Kurt, ata özel çene istisnasını almıyor.

## Kaynak ve güven

1. [Specialization for aggression in sexually dimorphic skeletal morphology in grey wolves (Canis lupus), Tables 2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC4089341/): C. l. lupus femoral epicondylar width/femur length dişi/erkek 0.179/0.183; distal radius-ulna styloid width/radius length 0.196/0.203; olecranon/process length oranı 0.176/0.179. JSON'daki karaktere uyarlanmış mm hedefleri yayınlanmış oran ortalaması × mevcut kurt rig uzunluklarıdır, doğrudan kurt bireyi ölçümü değildir.
2. [Williams et al., greyhound pelvic limb, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2644771/): n=6, kas kütleleri; cm³ hedefi g/1.06 dönüşümü. [Williams et al., greyhound thoracic limb, Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC2644772/): n=7, ön kol/omuz/göğüs kas ölçümleri; serbest scapula açıklaması. 23 kasın köpek referans kütlesi ayrıca işaretlendi. Köpekten kurda aktarımın tamamı `tahmin`, kalan kas hacimleri at verisinin 0.07 kütle oranlı tasarım tahmini. Kemik proxy formları ve tutunma çizgileri de `tahmin`; ölçülü klinik diseksiyon olarak sunulmuyor.

## Kontroller

Komut: `python -B scripts/test/check_muscle_map.py --species wolf --npz docs/dev/.captures/kurt1_review/map.npz --reference docs/dev/.captures/kurt1_review/reference.npz`

**PASS KAT-2 MAP**, 24.314 nokta / 48.624 üçgen, 20/20 dolu ve tek bağlı destek; 6.010 boyalı nokta, %54,45 en az bir boyalı köşesi olan yüzey, %40,77 ağırlıklı alan. 0 çakışan nokta, 0 eğri öz-kesişimi, 0 ayna hatası, 0 boyalı karın yüzü (442 karın yüzü), 0 boyalı çıplak işaret (50 nokta), 0 yan görünüş semimembranosus noktası. Göz açıklığı 8,90 mm, mesh ve bağımsız reference birebir, ağırlık/renk export hatası 0. `check_muscle_map.py --self-test` PASS (17 bozulma enjeksiyonu). 3,42 s.

At regresyonu: KAS-2 sonrasındaki mevcut at `MuscleMap.bake()` ve `layer_fields()` çıktıları değişiklik öncesi/sonrası SHA-256 **8/8 birebir** (`points`, `triangles`, `colors`, `groups`, `weights`, `owner`, signed field, belly mask). Mevcut canlı at kafesinde önceden bulunan quadriceps kopukluğu aynı kaldı; yeni fark oluşturulmadı. Örnek hash weights: `6adc852dc57474b1bb87d4e68d3b2412e8af97d0956fde952d7eb8bec464dd70`; field: `7d5babe29716a7c0ebd9516bb62d44f07570a3dfd14f81bb738e945b3f3739ea`.

Komut: `python -B scripts/test/check_body_skeleton.py --species wolf`

**FAIL (6)**. Adayda 20 ihlalden sonra tek yerel veri düzeltmesi uygulandı: distal metatarsus başlangıcı gerçek tarsal düzeye alındı, çene kapalı kafese göre kısaltıldı/yükseltildi, dewclaw içeri alındı, parmak boyutları ve lumbar ekseni düzeltildi. Aşağıdakiler son checker'ın gerçek çıktısıdır:

```text
FAIL skin fore_p3/left: protrudes 3.50mm > 2.0mm (49 pts)
FAIL skin fore_p3/right: protrudes 3.50mm > 2.0mm (49 pts)
FAIL skin p3/left: protrudes 3.10mm > 2.0mm (27 pts)
FAIL skin p3/right: protrudes 3.10mm > 2.0mm (27 pts)
FAIL overlap lie femur/left<->lumbar/center: 8.90mm > 5.0mm
FAIL overlap lie patella/left<->lumbar/center: 10.26mm > 5.0mm
```

Ad/hat/ayna/boyun-temas ve gallop bölümünde hata raporlanmadı. Lie sırasında diz bölgeleri bel eksenine yaklaşıyor; geometrik ve poz uyumu daha sonra anatomik olarak gözden geçirilmeli. Son iki poz çakışması ile distal uçların yerel biçimi geçici açık kalmıştır; eşikler gevşetilmedi, başarısızlık gizlenmedi. Bu teslim tam iskelet onayı değildir.

## Görseller ve tekrar üretim

Orijinal quad kafesten `reference.npz` (float32 saklanmış orijinal koordinatlar / paired quad triangles) ve aynı kafesten `map.npz`. Gerçek vertex renkleri mevcut `docs/dev/.captures/kat2_review/render_map.py` yazılım rasterizer ile 1000×1000 PNG olarak aynı ölçek ve kadrajda çizildi, dört görüntü incelendi:

- `docs/dev/.captures/kurt1_review/map_side.png` — yan
- `docs/dev/.captures/kurt1_review/map_front.png` — ön
- `docs/dev/.captures/kurt1_review/map_rear.png` — arka
- `docs/dev/.captures/kurt1_review/map_bottom.png` — alt

Harita üretim komutu: `python -B scripts/character/muscle_map.py --species wolf --reference docs/dev/.captures/kurt1_review/reference.npz --out docs/dev/.captures/kurt1_review/map.npz`. Alt görünüş için düşey kamera yönünde tekil Y-up çapraz çarpımı yerine sağ/ekran yukarı/bakış eksenleri `[1,0,0]`, `[0,0,1]`, `[0,-1,0]` kullanıldı. Render yalnız gerçek NPZ renklerini gösterir; tüy ve kas relief üretimi KURT-1 kapsamında değildir.

Bağımsız son doğrulama: gerçek `check_muscle_map --species wolf` 2,50 s PASS, `check_body_skeleton --species wolf` aynı 6 FAIL. Yan ve alt PNG ayrıca incelendi; bölgeler okunabilir, sınırların örnekleme basamakları sonraki görsel aşamaya ait.
