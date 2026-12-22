# Antigravity · Vegetation Studio · Parti 34–45

22 Aralık 2026 · Göreve hazır. Önce 34'ü sabitle. 35, 36, 38, 39 ve 43'ü
paralel başlat. İlk paketleri hemen bildir. Ardından kalan partileri de
ayrı onay beklemeden tamamla. Kod üretimi ve motor entegrasyonu Codex'te.

## Kapsam ve sıra

ProcThreeTree v2.20.0, MIT, SamG-Coder ve katkıcılar, sabit kaynak
`3f0e5cf63ac037567bad71b8d886efa21f92c377`. Yerel kaynak
`tests/vegetation_fixtures/local/upstream/ptt`. Tarihsel 24–33 paketlerini
yeniden üretme. Ağaçların profilleri ve üç tohum özetleri zaten mevcut.

| Parti | Adet | İş |
|---|---:|---|
| 34 | 1 döküm | Ana listeyi sabitle, kimlik çakışmalarını ve üretici eşlemesini denetle. |
| 35 | 127 | Çim ve otlar. Yaprak şeridi, başak, öbek, eğilme, rüzgâr kökü ve örtücülük. ground.js alan önayarlarını tür sayısına katma. |
| 36 | 188 | Çiçekler, katalog ID sırasındaki ilk yarı. Taç yaprak, merkez, sap, yaprak ve renk maskeleri. |
| 37 | 188 | Çiçekler, ikinci yarı. Salkım, çok başlı çiçek, asimetri, mevsim ve değişken renkler. |
| 38 | 223 | Çalılar. Çok gövdeli ve odunsu yapı, taç genişliği, çit, iğne yapraklı, çiçekli ve meyveli alt gruplar. |
| 39 | 61 | 19 eğrelti ve 42 tarım bitkisi. Yaprakçık sırası, kıvrılma, boğum, başak ve gelişim evreleri. |
| 40 | 114 | Kaktüs, sukulent, bambu ve tropik bitkiler. Rozet, kamış, diken, etli gövde, büyük yaprak üretimi. |
| 41 | 83 | Su, deniz ve bataklık bitkileri, yosun, ciğerotu, sarmaşık ve epifitler. Su çizgisi, yüzey veya taşıyıcı gereksinimi. |
| 42 | 68 | Bodur çalı, otsu, plantasyon, süs, etçil ve üzümsü meyve grupları. Eksik üreticileri ayır. |
| 43 | 66 | Kalan Avustralya taçları. Önce Parti 30'daki 37 ağaç. Sonra diğer 29. |
| 44 | 445 | Diğer ağaçlar. Eski referansları bugünkü C++ yetenekleriyle tekrar sınıflandır. Aile başına yeni açılacak tür sayısını hesapla. |
| 45 | 1 denetim | Birleşim, tekrar üretilebilirlik, gerçek teslim sayıları, eksikler ve entegrasyon sırası. |

Sayımda `speciesCatalog.kind` ve `isTree` kullan. `plantKind` içinde bulunmayan
bir türü varsayılan ağaç sayma. Yerel 14 bitkiyi ayrı tut. Daisy ve Lady Fern
için aynı ada sahip iki kaydı koru. Botanik ad, büyüme biçimi ve tarif
eşdeğerliğini araştır. Yeni anahtar önerisini yaz. Mevcut RTP adını değiştirme.

## İlk teslim ve ortak sözleşme

1. `node scripts/vegetation/plan34_45.mjs` ile dağılımı denetle.
   `--json` çıktısını UTF-8 olarak `ag34_45/34/manifest.json` altında sabitle.
   Bu yol aşağıdaki fixture köküne göre verildi. 195 ağaçlık kaynak tabanı
   değiştikten sonra kaydedilen ilk listeyi kullan. Her çalışan yalnız kendi
   parti dizinine yazsın. Birleştirmeyi tek sorumlu yapsın.
2. İlk teslimde **20 çim, 24 çiçek, 20 çalı ve 8 eğrelti** hedefle.
   Yerel GrassTuft, FlowerGenerator, ShrubGenerator ve FernGenerator
   parametrelerine eşlenebilenlerden başla. Karşılanamayan sayıyı ve nedeni
   bildir. Eksik organları başka türün görünümüyle doldurma.
3. Her tür için kaynak ID, değişmeden ad, botanik ad, kind, etiketler,
   kaynak dosya ve üretici fonksiyon, birim, gerçek desteklenen varyantlar,
   gereken özellikler, yerel karşılık ve engelleri kaydet. Kart, prosedürel
   geometri ve özel materyal yollarını ayır. src/plants ve src/nature
   dağıtım kodunu izle. Tür adı metin araması tek başına yeterli değil.
4. Mevcut üreticiyle ifade edilebilenler için **kullanılabilir veri paketi**
   oluştur. `presets.jsonl` içinde her satırda sourceId, displayName,
   baseSpecies, parameters, mapping ve limitations olsun. Gerçek yerel
   alan adlarını, sayı sınırlarını ve seçimleri PlantCatalog.cpp ve ilgili
   üretici doğrulayıcısından kontrol et. Her pakete çevrimdışı doğrulayıcı
   ekle. Tam eşleme, yaklaşık eşleme ve motor desteği bekleyenleri ayır.
   Yaklaşık eşlemeler ayrı dosyaya. Kaynak anahtarı dışında sabit değerleri
   kopyalayan, yalnızca rengi değişen kopyaları hazır tür sayma.
5. Yeni türlerde upstream'in kendi üretim yoluyla önce 1 sonra 7 ve 42
   tohumlarını ölç. Tarif, sınırlar, geometri/organ sayısı, malzeme ve
   UV, varsa alfa kapsamı, doku boyutu ve özet değerlerini kaydet. Tohumsuz
   üreticide tek ölçüm ve neden yeterli. Desteklenmeyen ölçümü null ve
   açıklamayla bırak. Bir aileden en az bir örneği tekrar üretip kıyasla.
   İlk teslimde aile başına bir örnekte LOD, rüzgâr ağırlıkları, kış/yaz ve
   varsa kar/yağmur yüzey desteğini kontrol et. Destek ile öneriyi ayır.
6. Parti 43 için australianCrowns, scaffold, gumScaffold, boleRadius,
   gumSkin ve yaprak yönelimini birlikte incele. Blackwood'u denetim
   örneği olarak kullan, 66'ya katma. Her ayrı taç modeli için bir türde
   1/7/42 lider, bağlanma oranı, ana dal ve RNG sırası çıkar. Geometri
   referanslarına bağla. 44'te eski engel etiketlerini güncel PttBark,
   PttGrow, PttMaps, PttLeaves ve TreeProfiles ile kontrol et. Yeni
   referans üretimini yalnız eksik veya çelişkili verilerle sınırla.
7. Parti 45'te 35–42 toplam 1.052, 43–44 toplam 511, birleşim 1.563
   benzersiz kaynak ID. Tekrarlı, atlanan, engelli, ölçülemeyen ve geçerli
   yerel önayar adetlerini ayrı raporla. En çok tür açan ilk on motor işini
   örnek tür, bağımlılık, test komutu ve kazanımla sırala. Bir türü birden
   fazla işin toplam kazancına ekleme.

## Dosya sahipliği

- Betikler `scripts/vegetation/ag34_45/`, veriler
  `tests/vegetation_fixtures/ag34_45/<parti>/`, rapor
  `docs/dev/VEG_AG34_45.md`. Kısa JSONL ve önceki referanslara göreli
  yollar kullan. Ham mesh, büyük doku, ekran görüntüsü ve ikili dosya bırakma.
- Başlamadan AJAN_KOORDINASYON.md §1'e kaydol. §4'te görevin altında
  ilk teslimi ve parti sonuçlarını yaz. Bittiğinde §1 satırını kaldır.
- C++, shader, UI, mevcut katalog, ortak üreticiler ve tarihsel fixture'lar
  salt okunur. Studio açma, Windows derlemesi yapma. Bulduğun TreeGen
  iyileştirmelerini güncel upstream kanıtı ile rapora ekle. Dış yayın veya
  temas yok. Codex entegrasyonu, katkı kaydını ve canlı kabulü yürütür.
