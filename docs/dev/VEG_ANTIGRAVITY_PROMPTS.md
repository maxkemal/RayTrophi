# Antigravity için Vegetation Studio görevleri

## Güncel görevler · 22 Aralık · önce P1

Pano §4 üzerinden atandı. Ortak talimat üç görev için de geçerli.
Parti 58 / P1 → 59 / P2 → 60 / E1 sırasıyla, ara onay beklemeden ilerle. Eski çam ve çim görevleri arşivdir.

```text
AGENTS.md, docs/dev/AJAN_KOORDINASYON.md, VEG_HANDOFF.md, VEG_PALM_PILOT.md
ve VEG_ANTIGRAVITY_PROMPTS.md ortak kurallarını oku. Belgeler docs/dev altında.
§1'e dosyalarını yaz ve bitince satırını kaldır. Yalnız görevde belirtilen
dosyaları üret. C++, UI, shader, katalog, yerel modeller, sabit checkout,
katkı ve devir kayıtlarına dokunma. Derleme, Studio, commit, PR ve dış
gönderim yok. Sonuçta komutları, commit kimliklerini, gözlenen ve ölçülemeyen
alanları, TreeGen'de mevcut çözümü ve varsa tekrarlanabilir sorunu bildir.
```

### P1 · İki taç yapısı

```text
scripts/vegetation/export_palm_crowns.mjs ve docs/dev/VEG_PALM_CROWNS.md üret.
3f0e5cf ve three 0.187.0 ile Canary Island Date Palm ve California Fan Palm,
seed 1, 7, 42. check_palm_profiles.mjs çıktısını kontrol olarak kullan.
JSON'u stdout'a ver. Gövde tabanı ve tepe merkezleri, taç çapı, sap sayısı,
sap başlangıç ve uç yükseklikleri, teleksi yaprakçık veya yelpaze dilim
sayısını kaynak fonksiyonu ve ölçü birimiyle raporla. Kurumuş eteği ayır.
Sayaçlardan çıkarılamayan değeri null ve gerekçeyle bildir. leaves değerini
sap sayma. İki koşunun JSON'u aynı olmalı. Geometri ve RNG akışını değiştirme.
```

### P2 · Kökler ve gövde tabanı

```text
Yalnız docs/dev/VEG_PALM_BASE_DIFF.md üret. İki pilotun src/grow.js ve ilişkili
kök kodunu 3f0e5cf ile 219c834 arasında salt okunur karşılaştır. Normal ve
uprooted yollarında taban, ince kök, halka UV ve RNG tüketimini ayrı izle.
Her bulguya sürüm ve fonksiyon ekle. Rüzgârda sabit kalması gereken noktaları
ve eski referansı bozmadan yeni tabanı sınayacak kabul adımlarını belirt.
```

### E1 · Editör ve yerel boyama

```text
Yalnız docs/dev/VEG_EDITOR_PAINT_AUDIT.md üret. VEG_EDITOR_PARITY.md,
test_vegetation_editor_chain.py ve test_vegetation_surface_paint.py ile başla.
219c834 editor/paint ve RayTrophi PlantTexturePaint, Mesh Paint yollarını
incele. Aynı UV'li iki ayrı yüzeyde tek vuruş için hedef kimliği, dikiş,
alfa, renk, roughness, normal, Undo ve RTP kalıcılığını tabloya koy.
UI, Python ve IPC'de mevcut işlemleri kaynakla göster. Ölçülmeyeni açık bırak.
Yerel vuruşun ikinci yüzeyi değiştirmediğini sınayan en küçük örneği tarif et.
```

## Arşiv · Halep çamı uyumluluk analizi

```text
RayTrophi deposunda docs/dev/VEG_ANTIGRAVITY_PROMPTS.md ortak kurallarını,
AGENTS.md, docs/dev/AJAN_KOORDINASYON.md ve docs/dev/VEG_HANDOFF.md içindeki
29 adaylık ölçümü oku. Koordinasyon panosunda dosyalarını belirt.

Amaç, mevcut ProcThreeTree modellerini ortak üretim özelliklerine göre gruplamak.
İlk pilot Aleppo Pine ve kontrolü Scots Pine. Yeni ağaç tasarlama. Kataloğa tür
ekleme. Hiçbir C++ dosyasını, gerçek asset'i veya üretilmiş inl dosyasını değiştirme.
Yalnızca docs/dev/VEG_PINE_COMPATIBILITY.md ve gerekirse
scripts/vegetation/compare_pine_profiles.mjs oluştur.

node scripts/vegetation/group_catalog.mjs --json ile pine/plate grubundaki
21 adayı al. Her birinin upstream kod yolunu, dal ve sürgün kurallarını, iğne
demetini, iğne uzunluğunu, kabuk ve materyal ihtiyaçlarını incele. Ortak kod
yollarına göre alt gruplar oluştur. Sadece görünüş veya ad benzerliğine güvenme.

Aleppo Pine için 1, 7 ve 42 seed değerlerinde fixture.mjs ile referans üret.
Yalnız tests/vegetation_fixtures/local altındaki benzersiz geçici --out dizinlerini
kullan. Mevcut fixture'ların üstüne yazma. İlk olarak Scots Pine kontrolünü doğrula.
Aleppo parametreleri Scots Pine üzerinden çalıştırıldığında sayılar aynı kalırken
sınırlar neden farklı? Referanstaki pine.js reach değerlerini, shoot-layout ve
PttGrow, PttLeaves, PttWood, PttMaps yollarını karşılaştır. Gövde ve yaprak
sınırlarını ayrı ölç. İlk farklılaşmayı kanıtla. Kanıtlanamayanı hipotez diye işaretle.

Raporunda her alt grup için yalnız veri, ortak üretici değişikliği veya farklı
topoloji gereksinimini ve kanıtını ver. Önce bir türü doğrulamak için gerekli en
küçük ortak parametreleri, varsayılanları, kaynak konumlarını ve kabul testlerini
yaz. Kod entegrasyonunu Codex yapacak. Windows derlemesi veya Studio çalıştırma.
```

## Ortak kurallar

- AGENTS.md ve docs/dev/AJAN_KOORDINASYON.md ile başla. §1'e dosyalarını kaydet,
  başka ajanın çalıştığı dosyalara dokunma. Devirde kendi satırını kaldır.
- docs/dev/VEG_HANDOFF.md ve VEG_PORT_LEDGER.md üzerinden mevcut akışı doğrula.
  Referans SHA 3f0e5cf63ac037567bad71b8d886efa21f92c377. Lisans ve atıfları koru.
- Studio, Player, Windows C++ derlemesi veya APK çalıştırma. Statik kontroller ve
  mevcut Python/Node veri testleri uygundur. Çalıştırmadığın testi geçti diye yazma.
- Kod ve veriler platformdan bağımsız olsun. Geometri düz TriangleMesh / DNA SoA
  yoluna uygun olmalı. Global rastgelelik, saate bağlı seed ve yüz başına Triangle
  koleksiyonları kullanma.
- RayTrophiStudio/assets/vegetation/trees/ içindeki yerel modelleri değiştirme,
  silme veya git'e ekleme. RoadValley.rtp dosyasını değiştirme. Commit ve push yapma.
- UI, IPC, Python binding, RTP, shader, çekirdek entegrasyonu, Scatter, Terrain ve
  Biome Codex'te. Yalnızca görevde belirtilen dosyalarda çalış.

## Prompt 1 — Üç ağaç için dokuz hazır reçete

```text
RayTrophi deposunda çalış. docs/dev/VEG_ANTIGRAVITY_PROMPTS.md içindeki ortak
kuralları ve AGENTS.md'yi oku. docs/dev/AJAN_KOORDINASYON.md §1'e çalışacağın
dosyaları yaz ve bittiğinde kendi satırını kaldır. Codex çekirdek, UI, IPC,
Scatter, Terrain ve Biome üzerinde çalışıyor. Bu alanlara dokunma.

Şimdi English Oak, Scots Pine ve Weeping Willow için üçer adet özgün JSON reçetesi
üret. Her türde genç, olgun ve açık arazide büyümüş asimetrik görünüm hedefle.
Türün karakterini koru. Sadece seed veya renk değiştirerek dokuz dosya doldurma.
Boy, gövde oranı, taç genişliği, dal ve yaprak yoğunluğu gibi gerçekten desteklenen
alanları kullan. PttRecipeFields.inl ile türlerin varsayılanlarını, Recipe.cpp ve
unportedFeature denetimlerini oku. Desteklenmeyen habit veya biçim seçme.

Çıktı dizini RayTrophiStudio/assets/vegetation/presets/ olsun. Dosya biçimi
plant-Oak_Young.json gibi plant-<ad>.json. Ad 1–64 ASCII harf, rakam, alt çizgi
veya tire içerir. Her dosya en fazla 64 KiB. Mevcut dosyaları ezme.
Yalnızca şu dört üst alanı kullan. Örnek bir biçim gösterimidir.

{"version":1,"generator":"3f0e5cf63ac037567bad71b8d886efa21f92c377","species":"English Oak","parameters":{"seed":42,"height":8}}

Parametreleri gerçek sayısal sınırlar, tipler ve seçeneklerle çevrimdışı doğrula.
Kaynak tablosunu değiştirme. Dokuz dosya için tür, görünüm, seed ve değiştirilen
alanları raporla. Studio'yu açma, Windows derlemesi yapma. Görsel kabulü Codex'e
bırak. Kütüphanede Refresh ile bulunacak dosyaları gerçekten oluştur.
```

## Prompt 2 — Yeni bir referans ağaç türü

```text
RayTrophi deposunda docs/dev/VEG_ANTIGRAVITY_PROMPTS.md ortak kurallarını,
AGENTS.md ve docs/dev/VEG_PORT_LEDGER.md'yi oku. Koordinasyon panosu §1'e
dosyalarını yaz. Codex UI, ortak çekirdek, Scatter, Biome ve IPC'yi yönetiyor.

Mevcut üç ağaçtan farklı, sabit upstream sürümünde bulunan bir tür seç ve port et.
Öncelik mevcut dallanma ve yaprak üreticilerine uyan, görsel olarak ayırt edilebilir
bir tür. En az üç adayı karşılaştır. Desteklenmeyen davranışa takılırsan uyumlu
adaya geç. Aynı ağacı yalnızca yeniden adlandırma. Uygun tür yoksa eksik davranışın
kaynak referansını ve küçük bir referans fixture'ını teslim et.

scripts/vegetation/recipe_table.mjs, fixture.mjs ve check_species.py akışını kullan.
Mevcut üç türü varsayılan listeden çıkarma. Üretilmiş inl dosyalarını elle
değiştirme. Yeni türe ait veri tablosu, seed 1 referans reçetesi ve özeti, lisans
kaydı ve test eşlemesini hazırla. İkinci bir seed ile tekrarlanabilirliği incele.
Yalnızca referans verisini, tür listesi araçlarını ve türe özel modülleri değiştir.
Ortak Recipe.cpp ve üretici dağıtımına gereken kayıt satırlarını teslim notunda
göster. Codex native doğrulamadan sonra türü kataloğa açacak. Her tür için ayrı
C++ sınıfı yazma. Şema, mevcut türlerin sonuçları ve RNG sırası korunmalı.

node scripts/vegetation/recipe_table.mjs --check ve python -B scripts/vegetation/check_species.py
ile mevcut veri denetimlerini çalıştır. Bunlar referans kontrolüdür. C++ paritesi
için gereken komutları listele. Windows build, Studio, Player veya shader çalıştırma.
Teslimde türü, kaynak SHA'sını, ölçüleri, dal/yaprak/üçgen sayılarını, değişen
dosyaları ve eksik kabul adımlarını yaz. §1 satırını kaldır.
```

## Prompt 3 — Çim tutamı üreticisi

```text
RayTrophi deposunda AGENTS.md, docs/dev/VEG_ANTIGRAVITY_PROMPTS.md ortak kuralları
ve VegetationBuild.h dosyasını oku. Koordinasyon panosu §1'e dosyalarını yaz.
Codex Studio UI, ortak çekirdek bağlantısı, Scatter, Terrain, Biome, API ve IPC'yi
üstlendi. Bu görevde bağımsız ve taşınabilir bir C++ çim üreticisi gerçekleştir.

RayTrophiStudio/source/include/Vegetation/GrassTuft.h ve
RayTrophiStudio/source/src/Vegetation/GrassTuft.cpp içinde tek tutamı yerel uzayda
üret. Mevcut Vegetation::BuildResult ve Part sözleşmesini incele. Onları değiştirmeden
kullan. Kök tabanı orijinde, Y yukarı, metre ölçeğinde olsun. Her yaprağın kök
konumu, boyu, genişliği, bükümü, açısı, uca doğru incelmesi ve UV'si olsun.
Düz, kısa çayır ve seyrek uzun çim örnekleri hazırla. Aynı seed ve bıçak sırası
aynı geometriyi üretsin. Örnekleme sırası iş parçacığı sayısından etkilenmesin.
Parametre üst sınırları ve sonlu sayı denetimi koy. Silueti koruyan düşük ve
yüksek ayrıntı ayarı sun. Tek bir tutamın çoğaltılması Scatter'a ait.

Paylaşılan başlık, proje dosyası, mevcut ağaç şeması, shader, RTP, UI ve binding
değiştirme. Çimi ağaç türü olarak kaydetme. Renderer veya Python bağımlılığı ekleme.
Mevcut malzeme yolları yetersizse sınırlamayı açıkça bildir. Yeni bir sistem kurma.
tests/vegetation_grass_tuft_test.cpp içinde seed tekrarı, farklı seed, indeks
sınırları, dejenere yüzler, normaller, kök, UV ve kalite başına üçgen sayısını
sınayan bağımsız test yaz. Windows C++ build ve uygulama çalıştırma.
Statik kontrolleri yap. Dosyaları, çağrı örneğini, parametre varsayılanlarını,
geçerli aralıkları ve Codex'in eklemesi gereken kayıt noktalarını teslim et.
Panoda §1 satırını kaldır ve derleme bekleyen işi §3'e yaz.
```
