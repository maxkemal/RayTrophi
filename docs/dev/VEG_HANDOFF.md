# Vegetation Studio — devir notu (2026-12-20)

> **Durum:** CANLI — yeni sohbet buradan başlar.

## Güncel devir · 22 Aralık · Yaşayan Dünya

[Ekosistem yol haritası](LIVING_WORLD_ROADMAP.md) taslak olarak kaydedildi.
İlk öneri ortak konum sorgusu ve beş noktalı bağımsız vadi testi. Uygulama başlamadı.
Q1.1 derlendi. 21.26 Player 1080p Performance geçirgenlik açık tek meşe 2,73 ms,
15 meşe 3,25 ms. Gölgeli taç RayFusion’da RT’den koyu. Studio 128 örnek kontrolü açık.

## Güncel devir · 22 Aralık · Q1.1

VEG_Q1_TRANSLUCENCY.md ölçümlerine bak. Ters ışıkta sert beyazlar azaldı.
Gölgeli taç RF'de hâlâ koyu. SPV dağıtıldı. Studio ve Player x64 Release
derlemesi bekleniyor. Önce soğuk RT geçişinde Player yanıtı ve HUD, sonra
single0/1 ve grove0/1 GPU süresi, özellikle T=0. Profil kapatması kullanma.
Studio'da 128 örnekle tekrar karşılaştır. TreeGen katkı kaydı güncel.
Kullanıcının açık RoadValley sahnesine dokunma.

## 22 Aralık · Q1 canlı test

[Ölçüm](VEG_Q1_TRANSLUCENCY.md) 19.43 Release üzerinde yapıldı. IPC malzeme ve
RTP geçti. Geçirgenlik çalışıyor. Gölgeli RayFusion'da ortanca karardı, RT'de
açıldı. Fark gölgesiz ve T=0 durumunda da var. Player 1080p Performance
yakın +0,70 ms, 15 meşe +0,48 ms. Sırada gölge alıcısı ve ortam katkısını
ayırarak görüntüyü ve ana geçiş maliyetini iyileştirme var. Özelliği kapatma.
Test Player kapatıldı, Studio tek ağaçta bırakıldı. Ekran görüntüleri geçici.
TreeGen HEAD 92e229d. Katkı kararı kaydedildi.

## Önceki devir · 22 Aralık · Q1 ilk uygulama

[Q1](VEG_Q1_TRANSLUCENCY.md) sahne aktarımı, önbellek ve RayFusion/Vulkan RT
ışığı uygulandı. C++ /Zs, 48 analitik örnek ve bitki kartı geçti. 10 PC ve
3 Android SPV doğrulandı ve kopyalandı. Dört genel denetim açık, rapora bak.
Kullanıcının yeni x64 Release derlemesi sonrası boş Studio'da dış terminalden
test_vegetation_translucency.py --disposable. Eski bitkiyi yeniden uygula.
Player ortanca ve p95 GPU süreleri, canlı ters ışık ve RTP kabulü bekleniyor.
Studio'yu kendin başlatma. Antigravity 61–66 yanıtları geldi, 63 kontrol edildi.
Paint ve ek editör kapsamı bekliyor. TreeGen kaydı güncel.

## Önceki devir · 22 Aralık · Q1 yaprak ışığı, Game ve sinematik kalite

Player da iki yüzlü yaprak ışığı ve ters ışık alacak. Kaliteye göre örnekleme
ve detay maliyetini yönet. RayFusion ve RT için yoğun koru ve yapraksız kontrol
dahil GPU ortanca ve p95 farkını ölç. Kullanıcı özellik kapatılmasını istemiyor.

[Q1 raporu](VEG_Q1_TRANSLUCENCY.md) kaynak ve önizleme incelemesidir. Üretim kodu
değişmedi. Önce VegetationScene malzeme aktarımı ve paylaşım anahtarı, ardından
Vulkan RT doğrudan ışık ve örnek ağırlıkları. Açık Studio 344 tür döndürdü.
Dört önizleme aynı çıktı. Gerçek RayFusion ve RT görüntü kabulü bekliyor.
Paint ve ek editör eşitlemesi beklemede. Studio'nun mevcut araçları öncelikli.
Pano §4 Antigravity 61–66 sıralı görevleri içeriyor. Çıktıları geldiğinde
VEG_TREEGEN_CONTRIBUTIONS dosyasına işle. Q1 kararı kaydedildi.

## Önceki devir · 22 Aralık · budama hacminde Edit tutamakları

PlantBranchStroke, PlantGrowthVolume, VegetationUI ve RtApiVegetation güncellendi.
[Editör kabulü](VEG_EDITOR_PARITY.md) için yeni x64 Release bekleniyor. İki birim
MSVC /Zs ve API include kontrolü geçti. Python hesabında 12.012 ters dönüşüm
örneği geçti. Sahte IPC eski yerleşimi yakaladı. Canlı Studio ve fare denenmedi.
Önce önceki kök ve katalog kuyruğu, sonra ayrı boş oturumlarda dal ve RTP testleri.
Studio'yu kendin başlatma. Draw, graft ve Shape hareketlerini ayrıca incele.

Antigravity 58–60 yanıtladı. 58 tekrar çalıştı. 59 ve 60 yerel sürüm engeli
nedeniyle kısmi. 219c834 kök ve boya kaynağı uzaktan okundu. Sayısal kök
karşılaştırması ve çift yüzey boya deneyi açık. TreeGen HEAD 92e229d,
[okuma ve katkı kararı](VEG_TREEGEN_CONTRIBUTIONS.md) kaydedildi.

## Önceki devir · 22 Aralık · palmiye ölçümü ve editör kabulü

[İki pilot](VEG_PALM_PILOT.md) için altı örnek iki kez geçti. 3f0e5cf
kataloğunda type Palm 40 kayıt, 32 frond ve 8 pleated. Önceki 10 sayısı
hatalıydı. C++ palmiye üretimi henüz başlamadı. [Antigravity görevleri](VEG_ANTIGRAVITY_PROMPTS.md)
panoya (§4) Parti 58–60 olarak yazıldı. Yanıtlar üstte değerlendirildi. [Katkı kaydı](VEG_TREEGEN_CONTRIBUTIONS.md)
219c834 sürümüne göre güncellendi. PR #71 açık taslak. Yeni gönderim için onay al.

Studio kapalıydı. 18.39 Release dosyası var, içeriği canlı doğrulanmadı.
Studio'yu başlatma. Kullanıcı açınca aşağıdaki kök, peyzaj ve 344 katalog
kontrolünden devam et. Sonra [editör kabulü](VEG_EDITOR_PARITY.md) için ayrı
boş oturumda test_vegetation_editor_chain.py --disposable çalıştır.
Bu test yeni RTP açar. Fare, tekrarlı UV ve PBR kabulü ayrıca bekliyor.

## Önceki devir · 22 Aralık · TreeGen, editör ve palmiye önerisi

RayTrophi main 50ef5945 gönderildi. TreeGen [PR #71](https://github.com/SamG-Coder/ProcThreeTree/pull/71)
maxkemal adına açık taslak, 0ae6744, 7/7 test geçti. Yeniden PR açma.
Katkı kaydı ve yama açıklaması yerelde güncellendi. Her aşamada güncel upstream'i
kontrol et ve VEG_TREEGEN_CONTRIBUTIONS.md dosyasına sonucu yaz. Yeni dış
gönderim için ayrıca onay al.

Önerilen sıra (henüz uygulanmadı)

1. Yeni x64 Release hazırsa aşağıdaki kök, peyzaj ve katalog kabulünden başla.
   Studio'yu kendin başlatma. Derleme ertelendiyse palmiye incelemesiyle ilerle.
2. VEG_EDITOR_PARITY.md üzerinden dal düzenleme, büyüme, budama, Undo ve RTP
   kaydet/aç zincirini aynı bitkide dene. Mesh Paint için tekrarlanan UV'lerde
   yalnız hedef bölgeye boyama ve PBR kanallarını değerlendir. IPC ve betik
   işlemlerini aynı çekirdekte tut.
3. Sabit TreeGen 3f0e5cf kataloğunda 40 Palm var. Yerel Vegetation kaynaklarında
   ayrı palmiye üreticisi bulunamadı. Önce Canary Island Date Palm ve California
   Fan Palm ile teleksi ve yelpaze yaprakları karşılaştır. Gövde eğimi, halka
   izleri, taç, yaprak sarkması, rüzgâr, ters ışık ve uzak kartı doğrula.
   Sonra Date Palm, Coconut Palm ve Windmill Palm adaylarını değerlendir.
   Antigravity için olası iş iki pilotun referans ve ölçümlerini hazırlamak.

## Önceki devir · 22 Aralık · Yüzey kökü rüzgârı ve peyzaj

Ek kontrol. Studio'da 401 nesne kar dörtgeniyle küpün üstü gölgeler
kapatıldığında da siyahtı. Ortak malzeme shader'ına eklenen vPlantTint
kar vertex aşamasında eksikti. snow_patch.vert location 12 artık vec3(1).
Kaynak ve x64 Release SPV doğrulandı. Kullanıcı Studio'yu yeniden açtıktan
sonra katı cisimlerin üzerindeki siyah kar sorununun düzeldiğini doğruladı.
Bulut saatine ve kaliteye dokunulmadı.

Derleme ertelendi. 344 kaynak kaydı, son canlı 337. Landscape altında Follow
mesh sarmaşık kılavuzu, Privet Hedgerow, Wild Rose Hedgerow ve Mixed Border var.
PlantPathRow.cpp projeye eklendi. Geometri ve arayüz henüz canlı denenmedi.

Surface Roots gözlemi üzerine FoliageWindBake yakın ve LOD için düz tabanlı
zemin temasını önce kontrol ediyor. Mevcut vertex sözcüğünde seviye 3 sabit
kök. Yalnız assetOrigin ile boyu en az 1,2 m olan kaynaklarda geometrik
çıkarım yapılıyor. Kök etiketi taşınmıyor. CPU rüzgârı ve uzak kart ayrı.
Altı SPV derlendi, spirv-val ve kaynak/x64 Release hash eşleşmesi geçti.
MSVC /Zs, IPC tanımları, API include haritası, katalog üretimi ve iki
revizyonda node scripts/vegetation/check_surface_root_wind.mjs geçti.

Sonraki x64 Release sonrası önce açık Studio'da Surface Roots 1 ve yüksek
rüzgârla Silver Birch, West Himalayan Spruce ve English Oak yakın/LOD/gölge
kontrolü yap. Üst dalların hareketini, köklerin zeminde kalmasını ve çim ile
çalıların etkilenmemesini kontrol et. Sonra scripts/test/test_vegetation_path.py,
test_vegetation_catalog.py, VEG_PLANT_PATH.md ve önceki bahçe kuyruğu.
TreeGen çit testi için yukarıdaki PR kaydı geçerli.

## Önceki devir · 22 Aralık · Sarmaşık ve çit

Kaynakta 341 kayıt, son canlı 337. Landscape içinde Climbing Ivy ve Boxwood Hedge
eklendi. Bitki tarifinde sabit yerel yol saklanır. Spline değişikliğinde tekrar örnekle.
Panel, rt.vegetation.path ve vegetation.path ortak servise bağlı. Parti 52–54
çevrimdışı doğrulaması geçti. Metin tabanlı yetenek etiketleri kesin kabul edilmedi.
Yeni iş 55–57 AJAN_KOORDINASYON §4 içinde. TreeGen katkı kaydı güncel.

MSVC /Zs sekiz birim, katalog, API include haritası, IPC tanım üretimi ve Python
sözdizimi geçti. Derleme ertelendi. Kullanıcı x64 Release sonrasında Studio açıkken
önce python -B scripts/test/test_vegetation_path.py ve test_vegetation_catalog.py,
ardından VEG_PLANT_PATH.md görsel kabulü ve önceki bahçe kontrolleri yapılacak.
Gerçek duvar ve terrain, keskin virajlar, Undo, RTP ve uzak kart henüz doğrulanmadı.

## Önceki devir · 22 Aralık · Bahçe seçkisi ve teslim denetimi

Derleme ertelendi. Kaynakta 235 ağaç, 14 temel bitki, 90 yaklaşık önayar
ile 339 kayıt var. Son canlı katalog 337. Ortanca ve biberiye yeni. Kaynak
kimlikleri 106 ve 107. Yerel parametreler scripts/vegetation/garden_presets.json
içinde. Eski 88 seçimin listesi ve Antigravity'nin dosyaları korundu.

Bigleaf Hydrangea (Approx) yuvarlak mavi çiçek kümeleri, Rosemary (Approx)
çiçeksiz dik sürgünler kullanır. tipColor ortancada çiçek, biberiyede genç
yaprak rengidir. Poppy ve Common Poppy (Approx) dalgalı geniş taç yaprak,
Daisy ve Oxeye Daisy (Approx) çentikli yaprak ve kabartmalı merkez kullanır.
Fountain Grass, Chinese Silver Grass, Pink Muhly, Common Reed ve Pampas Grass
başakları ayrı yükseklik, yay ve genişlik profilleriyle aynı gövdeye bağlı.
Mevcut seasonDay tonlaması ve tipColor geçerli. Sürüm değişen önayarlar ve
varlık tarifleri v1'den okunur. Eski sahne nesnesini ayrı kopyada yükselt.

[Antigravity teslimi](VEG_SELECTION.md) 9 ağaç ve 9 bitki için incelendi.
`node scripts/vegetation/check_garden_delivery.mjs` ile 51/51 geçerli
tohum ölçümü eşleşti. Lavender adı English Oak'a düştü. English Lavender
534 ile 1, 7 ve 42 yeniden ölçüldü. 36 mevsim satırında takvim etkin değil.
Scatter maliyeti yakın modelden kopyalanmış, kart maliyeti sabit varsayım.
Dokuz ağaç için bu turda yeni katalog kaydı açılmadı.

MSVC /Zs /W4 dört dosyada ve catalog_expansion.py --check geçti.
Kullanıcı x64 Release derleyip Studio açınca önce alttaki dört ağaç ve
leylak/lavanta kontrolü, sonra `python -B scripts/test/test_vegetation_garden.py`
ve tam katalog testi çalıştırılacak. Üç tohum, renk değişimi, tarif tekrarı,
yakın/scatter maliyeti ve kart yönü otomatik. Yandan, üstten ve rüzgârda
dal bağlantısı, salkım hacmi, başak titreşimi ve kart geçişi gözle kontrol edilecek.

Sarmaşık yüzey takibi ile hat boyunca bitkisel çit düzenleme açık. Arazi,
scatter ve yüzey boyama altyapısını kullan. İklimde STUDIO_ATMOSPHERE.md
içindeki RoadValley karşılaştırmasının ışık ve yerel yağış farkları açık.

## Önceki devir · 22 Aralık · Dört ağaç, leylak ve lavanta

Kullanıcı derlemeyi erteledi. Son canlı sonuçlar aşağıdaki 337 öğelik
derlemeye ait. Yeni kaynakta sayı değişmedi. Mountain Cabbage Tree'nin
dokuz kökü yüzey kökü yerine dal kesitleriyle üretiliyor. Polylepis incana,
pauta ve reticulata alçak çatallı iki yan gövde, eğrilik, gövde kesiti,
ana dal yükselişi ve çatal başlangıcı kullanıyor. Önceki soyulma düzeltmesi
aynı derlemede sınanmalı. 30 türün tamamı canlı karşılaştırma bekliyor.

Common Lilac (Approx) karşılıklı yaprak ve konik salkım, Lavender dar
yaprak ve başak kullanıyor. Mevcut parametreler korunuyor. Leylakta
leafSize, leafDensity ve tipColor yaprak boyu, yoğunluk ve salkım rengini
kontrol eder. Lavantada petalsPerHead, headRadius, petalWidth, petalCup,
petalColor ve centerColor sırasıyla halka yoğunluğu, başak boyutu, çiçek
genişliği, açısı, çiçek ve uç tomurcuk rengini etkiler. Sadece bu iki
kayıtta yeni üretici kimliği var. Eski önayar ve varlık tarifleri okunabilir.
v1 sahne nesnesine v2 geometriyi doğrudan yazma koruması devam ediyor.
Eski nesneyi koruyup ayrı bir bitki olarak üret. Otomatik yükseltme yok.

MSVC /Zs altı birimde geçti. `node scripts/vegetation/check_selection.mjs`
12 sabit TreeGen referansını ve kök kesitlerini doğruladı.
`python -B scripts/vegetation/catalog_expansion.py --check` geçti.
Kullanıcı x64 Release derleyip Studio'yu açınca harici terminalde sırayla

1. `python -B scripts/test/test_vegetation_selection.py` ile 4 × 3 ağaç,
   iki çiçekli bitki, renk, tekrar üretim, scatter ve önizleme.
2. `python -B scripts/test/test_vegetation_catalog.py --peeling`, ardından
   --blackwood-bark30, --ag48 ve bayraksız tam katalog.
3. `python -B scripts/test/test_vegetation_approx.py` ile 88 eşleme.
4. Leylak ve lavantayı tohum 1, 7, 42 ile yandan ve üstten incele.
   Dal bağlantıları, çiçek rengi, salkım ve başak okunurluğu, uzak kart,
   rüzgâr ve yakın/uzak siluet tutarlılığını denetle. Eski tariften yeniden
   üretim ve sahnedeki v1 nesnesini koruma ayrıca sınanmalı.

## Önceki devir · 22 Aralık · 337 öğe canlı test ve seçici katalog

Kullanıcının x64 Release derlemesinde harici IPC ile 337/337 önizleme
üretildi. Projeye ekleme veya kayıt yapılmadı. 88/88 yaklaşık önayar,
AG44 102/102, Blackwood ve Lombardy 3/3 geçti. Blackwood dahil Parti 30
99/183, AG48 12/18. Tam testin üç tohum karşılaştırmasında 232 ağacın
606/696 koşusu geçti. English Oak, Scots Pine ve Weeping Willow ayrı
önizleme testinde. Tam test farklar nedeniyle başarısız.

Kaynakta PttWood.cpp soyulan kabuklar için genişletildi. /Zs geçti.
26 türde 78 koşunun eksik üçgen ve köşe sayılarıyla şerit hesabı tam
örtüşüyor. Polylepis incana, pauta, reticulata özel gövde ve taç davranışını
ayrıca incele. Mountain Cabbage Tree üç tohumda 864 üçgen ve 486 köşe eksik.
Derleme sonrası sırayla `python -B scripts/test/test_vegetation_catalog.py`
komutuna --peeling, --blackwood-bark30, --ag48 ekle, ardından bayraksız çalıştır.
Eski seçenek engeli kaldırıldı. --peeling mevcut ikilide paper için geçti,
scroll, shaggy ve fibrous için sıfır fark üreterek sorunu doğruladı.

### Tür öncelikleri

Türkiye'de yol, kırsal alan, bahçe ve park sahneleri için seçki önerisi.
Kullanım sıklığı telemetrisi yok. Kalan 471 tür bir aktarım hedefi değil.

1. Kavak aramasında Populus kullan. Lombardy (Populus nigra) sütun biçimli,
   Balsam Poplar geniş taçlı. Fremont Cottonwood ve Eastern Cottonwood da
   mevcut. Eksikler White Poplar (maple) ve European Aspen (round).
2. İlk bahçe paketi Apple Tree, Pear Tree, Sweet Cherry Tree, Peach Tree,
   Apricot Tree ve Almond Tree. Ortak apple formu, elmaya özel dallanma,
   meyve bağları ve mevsim geçişleri birlikte doğrulansın. Tibetan Cherry
   başka bir tür. Mediterranean Olive ayrı bir gövde ve taç işi.
3. Blue Fescue, Common Reed ve Fountain Grass. Yakında dolgun tutam,
   başak gereken türlerde başak ve uzakta rüzgârlı siluet aranacak.
4. Çalıda Common Lilac önizlemesi neredeyse çıplak. Önce yaprak yoğunluğu,
   çiçek salkımı, ardından Rosemary ve Bigleaf Hydrangea. Çiçekte Lavender
   başak geometrisi, Common Poppy taç yaprakları ve Daisy öncelikli.

Her seçki için 1/7/42, yakın model, scatter ve uzak kart, dört yönde renk,
mevsim, rüzgâr ve sahne maliyeti denetlensin. IPC önizlemeleri bu turda
örnek olarak incelendi. Viewport ve LOD görsel kabulü açık.

## Önceki devir · 22 Aralık · Parti 46–48 ve Avustralya taçları

[Teslim](VEG_AG46_48.md) doğrulayıcısı geçti. Rapordaki 229, teslim anındaki
kaynak tabanı. Güncel kaynakta 235/706 ağaç, 14 temel bitki, 88 yaklaşık önayar,
toplam 337 öğe var. 471 ağaç bekliyor. Son canlı sayım 149.

Blackwood için özel sabitler yerine upstream'den üretilen taç profilleri
kullanılıyor. Dipten çatallanma ve seyrek taç eklendi. Broad-leaved Paperbark,
Mulga, Narrow-leaved Paperbark, Old Man Banksia, Queensland Kauri ve Swamp
Paperbark eklendi. Banksia özel yaprak konturunu kullanıyor. Kalan 10
ready_to_wire adayında adultLength ayrı gumScaffold yolunu açıyor. Bu yolu,
gumRadius, özel sürgünleri ve gereken gumSkin desenlerini tamamlamadan ekleme.

`node scripts/vegetation/check_bark30.mjs --ag48` sabit JS üreticisinde
18 reçete/geometri ve 18 kabuk haritasını doğruladı. recipe_table ve
growth_table --check geçti. Kullanıcı x64 Release derleyip Studio açınca
aşağıdaki Blackwood testinden sonra `python -B scripts/test/test_vegetation_catalog.py --ag48`
çalıştır. Ardından AG44, yaklaşık önayarlar ve tam katalog sırasını koru.
Görsel kontrolde dip çatallarını, Kauri'nin seyrek tacını, Banksia yapraklarını
ve rüzgâr/LOD geçişlerini incele. Parti 46'nın 964 kaydı tek tohumlu.
Yeni ölçüm görevleri AJAN_KOORDINASYON §4 içinde.

## Önceki devir · 22 Aralık · Parti 34–45 teslim incelemesi

[Teslim](VEG_AG34_45.md) ile sabit 34 manifestindeki 1.563 ID ve ad eşleşti.
Kaynakta 229/706 ağaç, 14 temel bitki ve 88 yaklaşık önayar var. Toplam 331.
477 ağaç bekliyor. Son canlı sayım 149. Planlayıcı 195 ağaca sabit, yeniden
üretme. Parti 44'teki 41 adaydan 34'ü trees44.json listesinde. Bur Oak,
Shagbark Hickory, Lancewood, Hungarian Oak, Pyrenean Oak, Japanese Emperor Oak
ve Chilean Hazelnut özel yaprak özelliklerini bekliyor.

Çevrimdışı kontroller geçti. `python -B scripts/vegetation/catalog_expansion.py --check`
kimlikleri, referans dosyalarını, renkten bağımsız parametre farklarını ve sınırları
denetler. recipe_table.mjs ve growth_table.mjs --check geçti.
`node scripts/vegetation/check_bark30.mjs --ag44` sabit TreeGen sürümünde
102/102 reçete ve geometri eşleşmesi verdi. Bu koşuda kabuk haritası ölçülmedi.
MSVC /Zs geçti. Kullanıcı x64 Release derlemesini yapınca açık Studio üzerinde
harici IPC sırası şöyle.

1. `python -B scripts/test/test_vegetation_catalog.py --blackwood-bark30`
2. `python -B scripts/test/test_vegetation_catalog.py --ag44`
3. `python -B scripts/test/test_vegetation_approx.py`
4. Tam katalog testini bayraksız çalıştır. Dar ve geniş panelde farklı UI
   ölçeklerinde klavye ve fareyle kart, liste, ad, araç ipucu ve aramayı dene.
   Blue Fescue, California Poppy, bir çalı ve eğrelti için yakın/uzak siluet,
   rüzgâr ve renkleri incele. Yaklaşık kayıtları birebir eşleşme sayma.

[Görev sözleşmesindeki](VEG_AG34_45_TASK.md) eksik ölçümler ve yeni işler
AJAN_KOORDINASYON §4 Parti 46–48 altında. Blackwood ve önceki açıklar aşağıda.

## Önceki devir · 22 Aralık · Blackwood ve Parti 30

Kaynakta 195/706 ağaç, 14 yerel bitki, toplam 209 öğe. 511 ağaç kaldı.
Son canlı sayım 149. Windows derlemesi kullanıcı tarafından ertelendi.
Blackwood önceki üç tohumda da başarısızdı. AustralianCrown.h şimdi dense
taç için beş ana dalı, bağlanma sırasını ve gövde yarıçapını sağlıyor.
PttGrow ve PttWood dal eğriliğini, açıyı ve kalınlığı uyguluyor.
Kesilmiş ağaç mevcut yeniden sürgün yolunda kalıyor.

[Parti 30 listesi](../../scripts/vegetation/bark30.json) 60 tür.
Shaggy 18, fine 9, scroll 8, cork 7, block 5, mottled 4, diamond 3,
satin 3, lenticel 2, fibrous 1. Block zaten vardı. Gövde kabartması
yalnız coarse grubunda. 37 aday farklı Avustralya taçlarına bağlı.
Bur Oak, Japanese Emperor Oak ve Lancewood için özel yaprak biçimleri
bekliyor. TreeGen'in tür adına göre dışarıdan aldığı tabloları da kontrol et.
Blackwood desteği diğer Avustralya taçlarını açmıyor.

Yerel referans tekrarı `node scripts/vegetation/check_bark30.mjs` geçti.
61 × 3 tarif/geometri, ayrıca seed 1 için 61 × 3 kabuk dokusu SHA-256.
MSVC /Zs, üretici --check kontrolleri, mevsim ve API kontrolleri geçti.
C++ canlı kabulü açık. Kullanıcı x64 Release derledikten sonra açık Studio
ile harici terminalde önce şu iki testi çalıştır.

```powershell
python -B scripts/test/test_vegetation_catalog.py --blackwood-bark30
python -B scripts/test/test_vegetation_catalog.py
```

İlk test 183 üretimi, seed 1 için albedo, normal ve ORM'nin dörder
RGBA örneğini karşılaştırır. Blackwood için önceki ölçümler aşağıda.
İkinci test tüm katalog ve önceki grupları kapsar. Kabuk dikişleri, dal
birleşimleri ve eski Blackwood elle düzenlemeleri ayrıca gözle sınanmalı.

## Önceki devir · 22 Aralık · Canlı IPC, katmanlar ve 30 yeni ağaç

Studio 149 benzersiz öğe döndürdü. 135 ağaç ve 14 yerel bitki. Harici
rt_ipc.py üzerinden save=false ile çalışıldı. Sahne ve taslak değiştirilmedi.
`python -B scripts/test/test_vegetation_surface_paint.py` geçti. English Oak
seed 7, 441 noktada 9 kabuk ve 56 yaprak isabeti. Ek IPC denemesinde beş
karışım modu her iki hedefte farklı JPEG üretti, yüzey isabetleri korundu.
8 katman ve 512 iz kabul edildi. Fare, Undo, RTP ve GLB kabulü açık.

AG29_ORDER 69/72, AG31_ORDER 18/18. Yalnız bu 30 tür sınandı.
1, 7 ve 42 için tarif alanları ve yaprak sayıları eşleşti. 29 türde
üçgen, köşe sayısı ve sınırlar da geçti. Blackwood üç tohumda da farklı.

| Tohum | Studio / referans üçgen | Studio / referans köşe |
|---|---|---|
| 1 | 156672 / 156992 | 189504 / 189759 |
| 7 | 155160 / 155800 | 187391 / 187816 |
| 42 | 155824 / 156624 | 188542 / 189052 |

Öncelik Blackwood. Sabit 3f0e5cf src/plants/australian-trees.js içinde
dense ve scaffold (506), grow.js içinde form, boleRadius ve fork yolları
incelenmeli. Yerel genel taç bu beş ana dalı üretmiyor. Parti taramasında
yalnız grow.js içinde tür adını aramak ithal edilen tabloları kaçırıyor.
Üretici değişmedi. Sonraki kabulde üç tohumu yeniden karşılaştır.

## Önceki devir · 22 Aralık · Katmanlı 3B boyama ve Parti 29–33

Kaynakta 135/706 ağaç ve 14 yerel bitki, toplam 149 öğe. Kalan 571 ağaç.
Canlı son sayım 108. [Teslim raporundaki](VEG_AG29_33.md) beş pakette
476 farklı ad ve 1/7/42 için 1.428 tarif/özet eşleşmesi ayrıca doğrulandı.
Parti 29'dan 24 ve Parti 31'den 6 tür kaydedildi. Listeler
`scripts/test/test_vegetation_catalog.py` içindeki AG29_ORDER ve AG31_ORDER.
Portföyün tamamı için geometri eşleşmesi henüz onaylanmadı. Parti 29'da
özel okaliptüs yaprakları, ikincil loblar, uç yaprak dişleri, farklı yaprak
biçimleri ve taç profili olmayan Mulga bekliyor. Sonraki toplu adaylar
Parti 30 kabuk aileleri. Özel büyüme ve çiçek gereksinimini atlama.

[Boyama akışı ve API](VEG_EDITOR_PARITY.md) ve [TreeGen kaydı](VEG_TREEGEN_CONTRIBUTIONS.md)
güncel. Mesh Paint renk katmanları 3B B önizlemesi ve 2B atlas arasında ortak.
UV tekrar eder. Tek yaprağa özgü projeksiyon, farklı PBR kanalları ve
ana sahne viewport'unda doğrudan boyama bu kapsamda yok.

Derleme ertelendi. MSVC /Zs, katalog ve büyüme tabloları, kayıt sırası,
mevsim, API başlıkları ve IPC tanımları geçti. Shader değişmedi.
Kullanıcı x64 Release Studio derledikten sonra açık oturumda harici terminalde
`python -B scripts/test/test_vegetation_surface_paint.py`, ardından aşağıdaki
önceki devirdeki testler. Katalog testi yeni 90 tür/tohum karşılaştırmasını
da içerir. Görsel kabul için A sabitken B'de kabuk ve yaprak, Shift ile
döndürme, Esc, Undo, katman sırası, alfa, RTP ve GLB, dar/geniş panel ve
klavye/fare ile UI ölçeklerini kontrol et.

## Önceki devir · 22 Aralık · Editör ve Parti 23–28

Kaynakta 105/706 ağaç ve 14 yerel bitki var. Toplam 119, eksik 601 ağaç.
Son canlı sayım 108. Parti 22 ve aşağıdaki sekiz ekleme henüz canlı sınanmadı.
Chir Pine, Rocky Mountain Bristlecone Pine, Cashew, Durian, Mexican White Oak,
Ombu, Roble Beech ve Sandpaper Tree eklendi. 133 tür için tarif ve referans
özetlerinin 399 ad/tohum çifti kontrol edildi. C++ geometri eşleşmesi açık.
[Koordinasyon §4](AJAN_KOORDINASYON.md) Parti 29–33 görevini Antigravity aldı.
Önce 35 aday, toplam 476 referans hedefi. Referans teslimi katalog kabulü sayılmaz.

[Editör notları](VEG_EDITOR_PARITY.md) ve [katkı kaydı](VEG_TREEGEN_CONTRIBUTIONS.md)
güncel. Favoriler, kalıcı görünüm, alt tutamak, yeniden sürgün, Mesh Paint
fırçasıyla 2B boyama ve A/B süreleri kaynakta. Windows derlemesi ertelendi.
Recipe.h nedeniyle birden fazla Vegetation birimi yeniden derlenebilir.
Shader değişmedi. MSVC sözdizimi kontrolü geçti.

Kullanıcının x64 Release derlemesi sonrası Studio açıkken harici terminalde
sırayla çalıştır. Tercih testi geçici değişiklik yapar ve ayarları geri yükler.

```powershell
python -B scripts/test/test_vegetation_catalog.py
python -B scripts/test/test_plant_growth.py
python -B scripts/test/rt_plant_editor.py --preferences
python -B scripts/test/test_vegetation_compare.py
```

Rüzgâr için yalnız geçici, duraklatılmış Material oturumunda
`python -B scripts/test/rt_plant_season_wind.py --wind`. Dar/geniş panel,
DPI, klavye ve fare, yeniden başlatma, kesim yüzeyi, boya dikişi ve alfa,
RTP/GLB ve West Himalayan Spruce ters ışık/LOD görsel kabulü hâlâ açık.

## Önceki devir · 22 Aralık · Katalog ve Parti 22

Kullanıcı Edit Mesh çalışması sırasında derlemeyi erteledi. Kaynakta
97 ağaç ve 14 yerel bitki var. Son canlı sürümde 108 tür vardı.
v2.20.0 tabanında 609 ağaç kaldı. Giant Yellow Fig, Wild Fig ve Cariniana
legalis mevcut destek kökü yoluyla eklendi. scripts/vegetation/export_oval_buttress.mjs
üç tür için 1/7/42 tohumlarıyla dokuz referans çifti üretti. Her eklemede
recipe_table.mjs ve growth_table.mjs sırasıyla çalışır. İkisinin de
--check kontrolü geçti. Şimdi recipe_table ayrıca PlantCatalogData.inl üretir.

Antigravity görevi [ajan panosu §4](AJAN_KOORDINASYON.md#4-fikir--soru--iş-bölümü)
Parti 22 / compound_wave6. Beş furrowed ve dört plate adayını denetleyecek.
Katalogdaki tür sayısını sonuç gelmeden artırma. Sonraki derlemede harici
`python -B scripts/test/test_vegetation_catalog.py` ile 111 kartı, üç yeni
türün geometri paritesini, Lombardy düzeltmesini ve sorguları doğrula.
Ardından aşağıdaki tek bitki rüzgâr testine geç. Yeni UI kabulü açık.

## Güncel devir · 22 Aralık · Tek bitkide rüzgâr

Studio ve Player x64 Release derlemesi bekliyor. Son açık sahnede kaydedilmemiş
English Oak ve eski bağlı kopyası vardı. Otomatik silme veya taşıma yok.
Eski Studio'da sabit kamerada frames_submitted iki saniye boyunca 3456 kaldı.
Vulkan yeni rüzgâr pozunda artık önbellekteki kareyi kullanmıyor.

Real-time wind → Enable wind seçili bitkinin kendi geometrisini kullanır.
GPU wind açıksa 60 saniyelik önizlemeyi başlatır. Play wind tekrar başlatır.
Follow atmosphere varsayılan olarak kapalı. Yerel yön ve şiddet tanımlanabilir.
RTP bitki kaydındaki isteğe bağlı wind alanı Player tarafından da okunur.
GPU culling veya raster GPU rüzgârı yoksa bitki durağan kalır. Rendered/CUDA
için yeni deformasyon yolu eklenmedi. Bağlı scatter grupları bağımsızdır.

IPC ve Python için vegetation.scene_get sonucundaki source_id başına plant:
ekle. Bu değeri scatter.get_wind, scatter.set_wind ve hiyerarşik bitkilerde
scatter.wind_probe (instance=0) çağrılarına group olarak ver. Negatif GPU
kimlikleri geçicidir. Otomasyonlarda source_id kullan. Artık wind_copy yok.

Kabul için yalnızca boş, geçici, duraklatılmış Material sahnesinde GPU wind
açıkken harici terminalden `python -B scripts/test/rt_plant_season_wind.py --wind`.
Meşe, ladin, şimşir ve çimde sabit kamera, Undo/Redo, oluşan nesne sayısı,
konum ve ayarları denetler. Ayrıca dar/geniş panel, klavye/fare, gölge,
Stop, zaman çizelgesi, RTP yeniden açma ve Player hareketini canlı doğrula.

## Güncel devir · 22 Aralık · RoadValley ve ladin canlı kabul

Kullanıcı iki x64 Release hedefini derledi. [Atmosfer ölçümleri](STUDIO_ATMOSPHERE.md)
yağmur, kar ve rüzgâr tepkisinin yakın olduğunu gösterdi. Player görüntüsü daha
koyu. Pozlama, ton eşleme, sis ve kamera sonrası işlemleri karşılaştır. Studio
geçici docs/dev/.captures/veg-atm22/RoadValley.rtp üzerinde açık bırakıldı.
Player test sonunda artık çalışmıyordu. Kapanış nedeni doğrulanmadı.

West Himalayan Spruce, seed 1, tek bağlı kopya, rüzgâr kapalı, 1680×945,
40° FOV, kamera +Z, hedef yükseklik 14 m, Nishita güneş yüksekliği 15°.
Otomatik yolda 75/200/500/2600 m sırasıyla 160528/81802/38934/2 üçgen.
2550 m LOD2 ve 2600 m kart, dönüşte aynı eşik. 410 m sabit zorlamada
170° ve 350° için ortalama ekran parlaklığı LOD2 → kart sırasıyla
62,5 → 61,5 ve 42,7 → 54,1. Eski beyaz parlama gözlenmedi.

Gerçek geçiş ölçeğinde görsel kabul açık. Her mesafede önce nesneyi
ele, ardından LOD2 ve kartı zorla. Merkez kırpmasında BT.709 ağırlıklı
8 bit arka plan eksi nesne parlaklığı 30'u geçen pikselleri say.
2600 m / 170° ortak 26 pikselde 80,2 → 78,9, alan 28 → 36 piksel.
350° ortak 22 pikselde 124,7 → 85,0, alan 22 → 35. 2550 m / 350°
ortak 18 pikselde 112,2 → 86,3, alan 18 → 32. Sonraki iş uzak mip
alfa kapsamı, atmosfer ve arka ışık katkısını ayrı ölçmek. Tek bir genel
parlaklık çarpanı yakın ve uzak sonuçları ters yönde etkiler.

## Güncel devir · 22 Aralık · Ortak atmosfer

Kullanıcı derlemeyi erteledi. Studio ve Player x64 Release derlemesi
bekleniyor. Önce [ortak atmosfer kabulünü](STUDIO_ATMOSPHERE.md) uygula.
Aşağıdaki eski manuel yüzey kısıtı kaldırıldı. Studio artık Player'ın
aynı otomatik birikim ve döngü kodunu, hava panelini ve hazır ayarlarını
kullanıyor. Yeni Studio IPC komutu `world.atmosphere`. Açık eski sürüm
salt okuma denemesinde unknown method döndü. Yeni UI, gerçek kare süreleri,
RTP açılışı ve iki uygulama arasındaki görsel eşitlik henüz doğrulanmadı.
Sonra ladin, mevsimler ve rüzgâr kabulüne devam et.

## Güncel devir · 22 Aralık · Kart ışığı, mevsim, GPU rüzgârı ve hava

Kullanıcı x64 Release derleyip Studio'yu yeniden açacak. Codex uygulamayı
başlatmasın. Değişiklikler için canlı kabul henüz yapılmadı. Açık eski sürümde
West Himalayan Spruce için 410 m'de iki kart üçgeni, rüzgâr açıldığında bir
bitki, 24 sentetik dal ve 18.622 yaprak adası görüldü. Grup ve test nesneleri
kaldırıldı. Kamera, dünya, taslak, nesne listesi ve gölgeleme profili eşleşti.

1. Material görünümünde önce aynı kamera ve fiziksel gökyüzünde 170° / 350° /
   170° azimut dizisini tekrarla. LOD2 ile kartı sabit uzaklıkta zorlayarak
   silüet, yaprak tonu ve parlaklık farkını karşılaştır. Ardından otomatik
   2000–2600 m geçişini iki yönde izle. Kartta düz GGX, ortam ve RayFusion
   yansıma ağırlığı kapalı. Tepe yüksekliğine göre gök ve yayınık ışık
   değişiyor. Mevcut örnek başına LOD eşiği korunuyor, çift çizim yok.
   Altı SPV glslc ve spirv-val ile geçti. Kaynak, Release shaders ve
   shaders_vk11 kopyaları eşleşti. RTX 3060 cull testi geçti.
2. Harici terminalde `python -B scripts/test/rt_plant_season_wind.py`.
   Boş, duraklatılmış Material sahnede `--wind` ekle. Scene görünümünde
   Real-time wind → Enable wind seçili bitkiye doğrudan uygulanır.
   `wind_play`, `wind_status`, `wind_stop` için group olarak "*" ver.
   Tüm etkin raster gruplarının saati 60 saniye boyunca önizlenir.
   `viewport.set_gpu_wind` ve `scatter.set_wind` ortak ayar yollarıdır.
   Duraklatılmış karede hareketi, duruşu, yeniden oynatmayı, atmosfer yönünü,
   çim ve ağaç gölgelerini, Undo/Redo ve dar/geniş paneli ayrıca gözle.
3. Compare → Live preview → Shape → Season → Play year, 1/7/30 günlük
   adımlar. `seasonDay` 0 kapalı, 1–365 etkin. American Beech birebir
   takvim, diğer ağaçlar yaklaşık profiller, çimler ılıman iklim eğrisi.
   Silver Birch kışında sıfır yaprak, ladinde iğne korunumu, yaş ve hacim
   ayarlarıyla birlikte üretim, klavye, fare, ölçek ve Undo denenmeli.
4. Studio ve Player atmosferi ortak bulut paketini kullanıyor. Player
   gerçek zamanla, Studio sahne karesiyle ilerliyor. Studio artık elle
   verilen yüzey örtüsünde ortak WeatherSurfaceField adımını çalıştırıyor.
   Player auto_surface ve saat döngüsü Studio'ya taşınmadı. Yağış için
   ilk katman, kaplama, mm/h, yere ulaşma oranı ve sıcaklığı eşleştir.
   `python -B scripts/test/rt_studio_weather_surface.py` salt okur.
   `--exercise` yalnızca boş sahnede ıslaklık ve karı dener, ayarları geri alır.
   `world.get_weather_effects.surface_field` salt okunur. Aynı RTP'de
   kamera hareketi, zaman atlama, nesne karı ve yüzey performansı bekliyor.

## Güncel devir · 22 Aralık · Studio canlı IPC sonuçları

West Himalayan Spruce uzak kartı artık çiziliyor. Otomatik geçişte
2000 m'de LOD2, 2600 m'de kart seçildi. Fiziksel gökyüzünde kamera +Z
2600 m sabitken yalnız güneş azimutunu 170° → 350° → 170° değiştirince
siluet belirgin → soluk → belirgin oldu. Renk kabulü açık. Sonraki iş
[ölçümü](NEXT_BUILD_CHECKS.md) kullanarak kartın speküler ışığını,
atmosferi ve gölgesini ayırmak. Shader değiştirilmedi.

108 türün önizlemesi çalıştı. Parti 20 30/30, Parti 21 30/33.
İkinci tam testte de yalnız Lombardy 1/7/42 ayrıştı. PttGrow.cpp içinde
meşe yerine genel oval erişimi geri getirildi. /Zs geçti. Sonraki kullanıcı
derlemesinde katalog testini tekrarla. Büyüme, hacim ve geçersiz girdi
testleri geçti. Silver Birch 35 yaşta 6 × 3 × 3 m sınırlarıyla gerçek
boy 5,80 m ve genişlik 2,90 m. Taslak, ışıklar, dünya, kamera ve görünüm
geri doğrulandı. Geçici test nesneleri kaldırıldı. UI ve Player ayrı kabul.

## Güncel devir · 22 Aralık · Parti 20–21, hacim budama ve büyüme

Önce AGENTS.md ve ajan panosunu oku. Kullanıcı Claude'un çalışması nedeniyle
derlemeyi erteledi. Studio başlatılmadı. Yeni kaynak kataloğu 94 ağaç ve
14 yerel bitki. v2.20.0'daki 706 ağaçtan 612'si eksik. Son canlı katalog 87.
Antigravity'nin iki paketinden 21 tür eklendi. Giant Yellow Fig, Wild Fig
ve Cariniana legalis destek kökleri nedeniyle ayrıldı.

Üretim tablolarını her tür eklemesinde önce recipe_table.mjs, sonra
growth_table.mjs ile yenile. İki betikte de --check var. 63 referans çifti
ve tablo sırası doğrulandı. Bu kontrol C++ parite çalışmasının yerini tutmaz.
Yaş ve hacim alanları kapalıyken eski reçeteler korunur. Yeni arayüz ve
IPC için [editör raporuna](VEG_EDITOR_PARITY.md) bak. TreeGen takibi güncel.

Yeni x64 Release açılınca [kontrol listesi](NEXT_BUILD_CHECKS.md) ile devam et.
Önce West Himalayan Spruce gerçek kart görünürlüğü ve ışık yönü. Ardından
katalog, yaş, hacim, sahne ve Player. Önceki geçici test sahnesi kaldırıldı.
Mevcut sahneyi kontrol et. Yeni çalışmayı kullanıcının taslağına yazma.

## Güncel devir · Parti 19 canlı kabulü ve uzak kart · 21 Aralık

Studio'da 87 tür ve 21 huş/tohum karşılaştırması geçti. Yedi önizleme,
Silver Birch değişiklikleri ve ilk görüntünün yeniden üretilmesi doğrulandı.
Kullanıcının fiziksel gökyüzü korundu. Geçici grup ve iki nesne silindi.
Kamera ve taslak aynı. Antigravity Parti 20 için 10 tür teslim etti.

Önce yeni x64 Release ile NEXT_BUILD_CHECKS.md başındaki piksel testini
tekrarla. Vulkan malzeme yenilemesi kart işaretini ve renk bitlerini
siliyordu. Kaynak düzeltildi, canlı kabul açık. LOD kararmasını kart
görünür olduktan sonra güneşe karşı ve güneş arkadayken karşılaştır.

## Yeni sohbet için başlangıç · Parti 19 · 21 Aralık gecesi

Silver Birch, Paper Birch, Downy Birch, River Birch, Gray Birch,
Erman’s Birch ve Heart-leaved Paper Birch önceki sıranın sonuna eklendi.
73 ağaç ve 14 yerel bitkiyle 87 tür. ProcThreeTree v2.20.0'daki 706
ağaçtan 633'ü eksik. Parti 19 taraması entegrasyon öncesini gösteriyor.
Antigravity'ye §4'te Parti 20 için 12 oval/smooth adayı iletildi.
Bağımsız parite 227/227 geçti. Önceki 204 örneğe 21 huş/tohum çifti
ve düzenlenmiş Silver ve River Birch reçeteleri eklendi. Komut
`scripts/vegetation/run_asset_test.ps1 -PineParity -BroadleafParity -OvalParity -CompoundParity -SpruceParity`.
Studio kataloğu geçti. Player ve sahne kayıt/aç kabulü bekliyor.

## Açık hata · Uzak kart kayboluyor

Önce AGENTS.md, ajan panosu ve NEXT_BUILD_CHECKS.md başındaki ölçümü oku.
West Himalayan Spruce gerçek Studio Material Preview'da LOD1 ve LOD2'de
hafif koyulaşıyor. Uzakta iki üçgen sayılıyor ama kart görünmüyor.
Öncelik kartın gerçekten piksel ürettiğini doğrulamak. Önizleme atlası
ve cull komutu testleri tek başına yeterli değil. Player doğrulanmadı.
Kullanıcının White Willow sahnesindeki izinli test bitti. Geçici nesneler
kaldırıldı, kamera ve taslak geri doğrulandı. Oturum üzerinde yeni bir
test başlatmadan güncel kullanıcı durumunu kontrol et.

## Parti 16–18 entegre · 21 Aralık 2026

66 ağaç ve 14 yerel bitki, toplam 80. Önceki ağaç sırası korundu.
Beş ladin ve dokuz bileşik yapraklı ağaç eklendi. Standart compound/plate
ve compound/furrowed grubunda 23/23 tamamlandı. Antigravity'nin üç
manifestindeki 42 reçete ve geometri özeti yeniden üretilen referanslarla
eşleşti. Dört destek kökü profili ve Loxopterygium'un 0.1 sap oranı korunuyor.

ProcThreeTree v2.20.0 (3f0e5cf) ile bağımsız test 204/204 geçti.
`scripts/vegetation/run_asset_test.ps1 -PineParity -BroadleafParity -OvalParity -CompoundParity -SpruceParity`
önceki 158 örneği, 42 yeni tür/tohum çiftini ve dört ek düzenlemeyi kapsıyor.
Güncel upstream incelemesi VEG_TREEGEN_CONTRIBUTIONS.md içinde.

Kullanıcı derledi. Açık Studio'da harici IPC ile test_vegetation_catalog,
orbit, compare, quality ve branches.check_build geçti. 80 tür doğrulandı.
14 yeni türün seed 1 önizlemeleri incelendi. West Himalayan Spruce için
needleBundle=2 görüntüyü değiştirdi, undo ilk JPEG'i birebir geri getirdi.
İkinci undo ile taslak tekrar English Oak, parametreler boş, iki redo var.
Sahneye veya kütüphaneye yazılmadı. 17 türde 816 kartın hiçbiri boş değildi.

Studio Untitled Project durumundaydı. Masaüstü erişimi Windows hata 3
verdi. Studio'yu kendin açma. Ana sahnede NEXT_BUILD_CHECKS.md içindeki
panel, yakın kabuk, nokta düzenleme, rüzgâr, ara LOD, uzak kart ve Player
görsel kontrollerini sürdür. Önce AGENTS.md ve ajan panosunu oku.

## Önceki devir · 21 Aralık 2026 akşamı

GLB ve Vulkan performans çalışmasından Vegetation Studio'ya dönüyoruz.
Önce AGENTS.md, AJAN_KOORDINASYON.md §1–4, VEGETATION_STUDIO_ROADMAP.md,
NEXT_BUILD_CHECKS.md ve VEG_TREEGEN_CONTRIBUTIONS.md oku. Eski başlıklar
tarihçedir. Antigravity referans ve içerik, Codex çekirdek, katalog, UI,
Python/IPC, test ve entegrasyon işlerini yürütüyor.

**Mevcut durum** · 52 ağaç ve 14 yerel bitki, toplam 66. Son entegre paket
Parti 15. Önceki çevrimdışı parite kaydı 158/158. Bugün recipe_table.mjs
--check 97 alan ve 52 tür doğruladı. Studio yeniden açılınca harici terminalde
`python -B scripts/test/test_vegetation_catalog.py` tam geçti (VEGETATION
CATALOG IPC PASSED). Sonraki türler eklenince yeniden çalıştır. save=False,
proje değişmez. Windows C++ derlemesini kullanıcı yapar. Kullanıcı o turda
istemeden Studio başlatma. Bu devir için yeni derleme gerekmiyor.

**Son teslimler** · tests/vegetation_fixtures altında üç manifest, 14 ayrı
profil ve atlas referansı ile 42 reçete/özet çifti kontrol edildi. Tür, seed,
üretici, yaprak ve iki geometri bölümünün köşe ve üçgen sayıları tutarlı.
Bu kontrol C++ paritesi sağlamaz. Henüz bu 14 türü katalogda açık sayma.

1. Parti 16 · spruce_wave2 · West Himalayan, Red, Engelmann, Serbian ve
   Oriental Spruce. VEG_SPRUCE_WAVE2_BATCH.md içindeki iğne uzunluğu,
   kalınlığı, yassılık ve türe özel kabuk önceliğini denetle.
2. Parti 17 · compound_wave4 · Myracrodruon urundeuva, Tonka Bean Tree,
   African Mahogany, Bigleaf Mahogany, Andean Cedar ve Longan.
3. Parti 18 · compound_wave5 · Spanish Cedar, South American Cedar ve
   Loxopterygium huasango. Son iki paket için VEG_COMPOUND_WAVE4_BATCH.md
   ve VEG_COMPOUND_WAVE5_BATCH.md oku. Dört destek köklü türün buttress
   alanını koru. Bole ve özel yaprakçık alanlarını üreticide denetle.

**Sıradaki uygulama** · İlk olarak Parti 16, ardından 17–18 için ortak
profil üreticilerini ve testleri genişlet. Mevcut tür sırasını koru. 1/7/42
tohumlarında reçete, geometri, sınırlar, yaprak, doku ve alfa eşiklerini
ProcThreeTree v2.20.0 ile karşılaştır. Eski örnekleri de çalıştır.
Pariteyi geçen türleri sırayla aç. Tümü geçerse 66 ağaç + 14 yerel bitki
olacak. Antigravity Parti 18'i bitirdi. Yeni görev vermeden panoyu oku.

**Diğer açık işler** · Ana sahneyi kullan. VEG7b kayıt/aç kullanıcı kabulü
geçti. Edit artık en çok 9 nokta gösteriyor ve Show all control points var.
Yakın kabuk seçimi, nokta düzenleme, katalog, rüzgâr, ara LOD renkleri,
uzak kart ve Player görsel kabulünü NEXT_BUILD_CHECKS ile sürdür.
TreeGen katkı adaylarını her aşamada güncelle. Yayın için açık onay al.

## Parti 15 · Bileşik yapraklar · 21 Aralık

Honey Locust, Magonia pubescens, Crabwood, Tamarind, Schinopsis brasiliensis
ve Mockernut Hickory önceki sırayı koruyarak kataloğa eklendi. 52 ağaç,
14 diğer bitki. Crabwood profilindeki buttress alanı gövdenin alt %29'unda
destek köklerini etkinleştiriyor. Altı türün 1, 7 ve 42 tohumlarında reçete,
geometri, sınır ve doku karşılaştırmaları geçti.

`scripts/vegetation/run_asset_test.ps1 -PineParity -BroadleafParity -OvalParity -CompoundParity -SpruceParity`
158/158 geçti. Önceki 138 örneğe 18 tür/tohum ve 2 düzenlenmiş reçete eklendi.
Studio ve Player derlenmedi. Canlı kabul NEXT_BUILD_CHECKS içinde bekliyor.
Parti 16 beş ladinin referanslarını teslim etti. Parti 17 panoya yazıldı.

## Ladinler · 21 Aralık

Sitka Spruce ve White Spruce ortak katalogda. Toplam 46 ağaç, 14 diğer
bitki. Sitka katmanları seed + 2639 akışından, White katmanları mevcut
15 katlı taç profilinden üretilir. PttSpruce.h iğne atlasını oluşturur.
Kabuk için tür deseninin önceliği VEG_SPRUCE_PORT.md içinde düzeltildi.

`scripts/vegetation/run_asset_test.ps1 -PineParity -BroadleafParity -OvalParity -CompoundParity -SpruceParity`
138/138 geçti. Önceki 130 örneğe iki ladin × üç tohum ve iki düzenlenmiş
reçete eklendi. Studio ve Player derlenmedi. NEXT_BUILD_CHECKS içinde
canlı kabul bekliyor. Parti 15'te altı bileşik yapraklı aday teslim edildi.
Parti 16 ek ladin referansları için panoya yazıldı.

## Bileşik yapraklar · 21 Aralık

Carob, Neem, African Blackwood, Chinese Pistache, Mopane, Sweet Thorn,
Indian Rosewood ve Wild Plum ortak kataloğa eklendi. 44 ağaç ve 14 diğer
bitki var. Standart ve bileşik yaprakçık örneklemesi PttCompound.h içinde.
Mevcut Leaves, Python ve IPC şemasında leafPairs, terminalLeaf ve pinnae
kullanılır. needleRise yalnızca yükselişi kullanan profillerde açık.

`scripts/vegetation/run_asset_test.ps1 -PineParity -BroadleafParity -OvalParity -CompoundParity`
130/130 geçti. Önceki 102 örnek, 8 × 3 yeni referans ve 4 düzenlenmiş
reçete karşılaştırıldı. Studio ve Player derlenmedi. Canlı kontroller
NEXT_BUILD_CHECKS içinde. Parti 14 ladin raporu teslim edildi, Parti 15
için ek bileşik yaprak adayları panoya yazıldı.

## Ara LOD ve 18 yeni ağaç · 21 Aralık

Katalog 36 ağaç ve 14 diğer bitki içeriyor. Yeni ağaçlar Gray Pine,
Two-needle Pinyon, American Basswood, Siberian Elm, Chestnut Oak, Kermes Oak,
Portuguese Oak, Southern Live Oak, Japanese Beech, American Beech, Sawtooth Oak,
Fiddle-leaf Fig, Balsam Poplar, Wych Elm, English Holly, Red Alder,
American Hornbeam ve Sacred Fig. ProcThreeTree v2.20.0 paritesi
`scripts/vegetation/run_asset_test.ps1 -PineParity -BroadleafParity -OvalParity`
ile 102/102 geçti (3 kontrol, 33 tür × 3 tohum). Genel forkStart yedeği
0.17. American Beech ve Sacred Fig oluklu doku kullanıyor. Bu dalgadaki
pürüzsüz kabuklarda gövde geometrisine kabartma uygulanmıyor.

Scatter LOD1/2, kaynak düz ağdaki Cd renklerini LOD0 ile aynı biçimde taşıyor.
English Oak yapraklarında 0.55 ve 0.22 oranlarında 125958 ve 50442 köşe,
renk değişiminde önbellek yenileme, tekrar okuma ve QEM testi geçti.
Studio ve Player canlı kabulü NEXT_BUILD_CHECKS'te bekliyor.
Antigravity Parti 13 bileşik yaprak referanslarını teslim etti. Bu dört
aday henüz katalogda yok. Parti 14 ladin incelemesi panoya yazıldı.

## Geniş yapraklar ve Material Variation · 21 Aralık

Black Oak, Mongolian Oak, Southern Red Oak, Turkey Oak, Humboldt Willow,
Sweet Chestnut, White Willow ve Pin Oak ortak katalogda. 18 ağaç, 14 diğer
bitki. Yeni söğütlerin dallanması yayvan. Pin Oak 11 katmanlı sivri taç
kullanıyor. Sweet Chestnut için woodlandCrowns ile broadleaves.crown birlikte
uygulanmalı. Bağımsız scripts/vegetation/run_asset_test.ps1 -PineParity
-BroadleafParity 48/48 geçti. Üç kontrol ağacı, yedi çam ve sekiz geniş
yapraklıyı kapsıyor. Sonraki aileler için oval ve bileşik yaprak pilotları
referans verisi olarak bekliyor. Katalog kabulü için yine üç seed gerekli.

Variation aynı ağacın yapraklarını Leaf ve Tips arasında renklendiriyor.
English Oak seed 1 değerinde 0 ve 1 karşılaştırması aynı geometri ve albedo
ile 228.786 köşenin 228.754'ünde farklı paketlenmiş renk üretti. Object Info
Random ayrı bir nesne girdisi. Base Color yazan graph çıkışı önceliklidir.
Vulkan Material kaynak mesh yolunda PlantVertexTint.h, bağlı ve Cd içeren
bitkilerin GPU ID akışına 4/5/4 bit köşe çarpanını ekler. CPU ID korunur.
Kartın atlası rengi zaten içerir. Sadeleştirilmiş ara mesh LOD renk aktarımı
bu değişikliğin kapsamı dışında. 14 SPV doğrulandı ve 22 kopya eşleşti.

Son x64 Release sonrası scripts/test/test_vegetation_catalog.py çalıştır.
Material görünümünde Leaf ve Tips renklerini ayır, Variation 0/1 karşılaştır.
Önizleme, Apply, undo, RTP açılışı, yakın scatter, ara LOD ve kart arasındaki
renk farklarını kontrol et. Shadow/depth ve kullanıcı graph'ı da görsel kabul
bekliyor. Android için SPV doğrulaması var, cihaz testi yapılmadı.

## Player ve uzak kartlar · 21 Aralık

English Oak, treegen.rtp'nin tek örnekli düz arazi kopyası, 1920×1080 Player.
Kartın kamera normaline bağlı kararması ve 180° çapraz öz gölgesi düzeltildi.
plant_card_lighting.glsl kart merkezini UV türevlerinden çıkarıyor. Taç ışığı
yaklaşıktır. Harici gölge ve zemin gölgesi yolunu korur. Geçiş maskesi daha ince.
Sekiz ana ve sekiz ara açı Auto ile denendi. 52.042 üçgenlik LOD'dan iki
üçgene geçiş görüldü. Yakına zorlanan 80 piksellik kartta yaprak boşlukları
azalıyor ve ara açıda desen seçiliyor. Yakın LOD eşiğini genişletme.
Vulkan 1.2 ve 1.1 SPV doğrulandı ve dağıtıldı. Android cihaz testi yapılmadı.

Parti 11 · Aleppo, Chinese, Slash, Japanese Red, Japanese White, Limber ve
Virginia Pine ortak katalogda. İlk üç ağacın sırası korundu. Bağımsız C++
testinde ilk tur 21/24 geçti. Aleppo kabuk çatlakları için tür profili
uygulandıktan sonra 24/24 geçti. Katalog açıldıktan sonra aday bayrağı
olmadan scripts/vegetation/run_asset_test.ps1 -PineParity tekrar 24/24 geçti.
Yedi çam için seed 1, 7, 42 ve üç kontrol ağacı için seed 1 kullanıldı.
recipe_table.mjs --check 97 alan ve 10 türü doğruladı. Sonraki x64 Release
Studio'da python -B scripts/test/test_vegetation_catalog.py çalıştır.

treegen.rtp açılışında ilk raster karesinden önce hidrolik erozyon sırasında
Vulkan write_invalid 0 görüldü. 566 eski çit bekleme etiketi. Hatalı GPU
komutu kesinleşmedi. Player uygun kayıtlı arazi çıktısını kullanıyor, eksik
çıktıda hidrolik erozyonu CPU ile çalıştırıyor. Yeni Player'da treegen.rtp
kayıtlı araziyle açıldı, ilk kare ve 128 örnek doğrulandı. Kayıtlı çıktıyı kullanırken grafiğin
geçici analiz alanları yeniden üretilmez.

Player 1920×1080 sabit kamera, özel eşik 440/640/4096 px ile 10/79/128
kart ve 20/158/256 üçgen. Diğer örnekler mesh olarak kaldı. Studio'da
Material → Solid → Matcap → Material sırasıyla 128/0/0/128 kart,
Solid ve Matcap'te 128 mesh. Kamera, grup ve zaman çizelgesi geri alındı.

Rüzgârı kapalı yüklenen bağlı grupta yalnızca enabled değişince sıfır GPU
bitkisi kaldı. Ayrı geometri yenilemesi sonrası 128 etkin bitki ve 8 örnekte
5/25 güçte en yüksek 1,35°/7,28° eğim, sıfır güçte sıfır yük ölçüldü.
21 Aralık 17:59 Release Studio'da rt_plant_card_wind.py kontrolü geçti.
BiomeGrass_bdfe828f grubunda elle geometri yenilemeden 0 → 128 → 0 GPU
bitkisi görüldü. Kamera, rüzgâr ve LOD geri yükleme kontrolleri geçti.
Kök sabitliğinin görsel kontrolü açık. Studio boş projeye döndü.

test_vegetation_catalog.py ve test_vegetation_quality.py geçti. Üç etkin
ağaç × seed 1, 7, 42 için vegetation.build(save=False) ile fixture.mjs
üçgen, köşe, yaprak ve dal sayılarında eşleşti. Altı sınır koordinatının
en büyük mutlak farkı 0. Bu canlı test Parti 11 katalog açılımından önceydi.

Solid/Matcap uzak yönlü kart yerine mevcut mesh seviyesine döner.
raster_cull ve raster_cull_regions Vulkan 1.2 ve 1.1 çıktılarının altı
kopyası SHA-256 ve spirv-val ile doğrulandı. check_plant_card_cull.py
RTX 3060 üzerinde dört varyantta toplam 28 senaryo geçti.

## Draw · yakın kabuk seçimi, artımlı derleme bekliyor

PlantDrawSurface yalnız Draw için taslak revizyonunda üretilen odun yüzeyini
saklar. Gövde ve dal halkalarında en yakın pozitif ışın temasını seçer.
Kök, sürgün, yaprak, birleşim yakası ve kesik uç diski seçim dışıdır.
İnce dallarda doğrudan isabet yoksa eski piksel toleransı geçerlidir.
Reçetede merkezden sıfır ofset korunur ve ikinci nokta yüzey temasıdır.
Önceki çizimler yeniden yazılmaz. API ve RTP biçimi değişmedi.

MSVC /Zs içinde beş sabit değerlendirme geçti. Üç ağaçta iki yönde
32 noktalı tarifler mevcut Studio IPC ile doğrulandı. Yeni UI için kalın
gövdeye iki taraftan ve eğik açıdan çiz, 90 derece dönüp çıkış yönünü kontrol
et. Ortografik, perspektif, ölçekli ağaç ve üst üste dalları dene. İlk seçim
gecikmesini, Esc, geri al ve RTP dönüşünü kontrol et.

## 21 Aralık · Studio x64 Release canlı ölçümleri

Katalog, dokuz hazır reçete, orbit, karşılaştırma, kalite, dal üretimi, GLB
kurtarma, sahne ve scatter RTP malzeme dönüşü geçti. Geçici VEG2b_A grubunda
zorlanmış proxy ile rüzgâr kapalı ve açıkken 4 örnek / 8 üçgen gözlendi.
İki ayar grubu geri okunarak doğrulandı. Bu sayaçlar hareketi, renkleri,
gölgeyi veya açılar arası geçişin görsel kalitesini kanıtlamıyor.

Seed 42 referans atlasında 8 yönde alfa ≥128 kaplamasının mip 0'a göre
en büyük mutlak farkı 5 px seviyesinde meşe 1,977, çam 1,367, söğüt 1,305
yüzde puan. bench_vegetation_lod.py ile scatter ortalama siluet IoU değerleri
sırasıyla 0,91 / 0,84 / 0,83. Sword Fern 0,65 ve Compact Boxwood 0,79
için yaprak azaltımını ayrı incele.

Canlı sahne testi bağımsız English Oak deneme taslağını otomatik seçimle
değiştirdi. Kullanıcı kurtarma istemedi. Yeni test koruması dolu taslakta
duruyor. PlantSelection.h değişikliği için sonraki artımlı Studio derlemesinde
test_vegetation_branches.py --scene ve --selection ayrı temiz oturumlarda
denenmeli. Taslak geçmişi testi temiz oturum bekliyor. Kullanıcının deneme
taslağı izinle yedeklendi. Aynı anlık kopya doğrulanarak varyant RTP ve
128 örnekli dağıtım testleri geçti. Oturumda geçici dağıtım projesi açık.

Galeri için 17 varsayılan reçete 30 derece önizleme IPC testini geçti.
Sonraki artımlı derlemede dar ve geniş rayda, %100 ve %150 ölçekte fare ve
klavye ile Grid/List, tür filtresi, kaydırma, uzun ad, seçim ve iptali dene.
Katalog kayarken filtreler sabit kalmalı. Önizleme hazırlanırken paneli kapatıp
yeniden aç. Compare geri almayı, Scene konumunu ve düzenleme uyarısını kontrol et.

## Scatter LOD ve renk aktarımı · shader dağıtıldı, görsel kabul bekliyor

12 masaüstü ve 8 Android SPV doğrulandı. Android paketleme kuralı _pages64
varyantlarını dışarıda bırakır. 32 dağıtım kopyası doğrulandı. RTX 3060
üzerinde scatter compute testinin 12 senaryosu ve kart yardımcılarının
1.440 açılık ayrı GPU denemesi geçti. Sentetik veriyle en büyük ağırlık
farkı 0,000978 altında kaldı. Gerçek atlas, RTP, rüzgâr ve görsel kabul
[derleme kontrollerinde](NEXT_BUILD_CHECKS.md). Studio veya Player açılmadı.

LOD1 ve LOD2 aynı kaynak özetini paylaşır. Önbellek sürümü 4, ilk kullanımda
eski .rtlod yerine yeni kayıt oluşur. Bileşen seyreltme, tepe zarfı ve genişlik
sınırını hesaplarken aynı indeksi tekrar işlemez. Çıktı sırası, UV dikişleri ve
üçgen seçimi korunmalıdır. LOD0 ağaç üretimine müdahale edilmedi.

Yerel üreticilerin köşe renkleri 64×64 sRGB albedo atlasına ve UV'ye çevrilir.
Çiçek organlarının renkleri ayrı şeritlerdedir. Bu işlem yalnızca ortak build
adaptöründe gerçekleşir. Bağımsız üreticilerin verileri değişmez. Doğrusal renk
aralığı ve filtreleme nedeniyle yaklaşımın görsel hata ölçümü gerekiyor.
Uzak profil proxy'sinde src/Viewport/ScatterProxyUV.h, seçili malzemenin
yükseklik dilimindeki örneklerini kullanır. Eksik dilim aynı malzemeden en
yakın dolu dilimi alır. Çiçek atlasında organ şeritleri ayrı tutulur. Eksik
kaynak verisinde mevcut yedek çizim yolu korunur. VulkanViewportBackend.cpp
yalnızca başlığı ekler ve profil kurulurken bir kez çağırır. Ekran boyutu
geçişinde proxy son etkin LOD'dan daha ucuz değilse mevcut mesh korunur.
Bütçe nedeniyle zorunlu geçiş ayrı kalır. Shader arayüzü değişmedi.

View → Impostor preview → Show 4 x 2 atlas aynı bitkinin sekiz yönünü gösterir.
Tek yön ve atlas aynı kart önbelleğini kullanır. Atlası kapatmak eski açıya
döner. Python örneği aşağıdadır.

```python
result = rt.vegetation.build("English Oak", {"seed": 42}, save=False,
                             preview={"impostor": True, "atlas": True, "yaw": 90})
sheet = result["impostor"]["atlas"]
rgba_png = bytes.fromhex(sheet["png_hex"])
```

IPC vegetation.build aynı preview nesnesini alır. atlas yalnızca boolean,
impostor=true ve save=false gerektirir. Karşılaştırma, perspektif, sıfır
dışında pitch ve birim dışı zoom reddedilir. Seçili kart impostor.png_hex
konumunda kalır. impostor.atlas.png_hex varsayılan olarak 640×320 RGBA PNG verir. Sol üstten
itibaren satır sırasıyla 0°, 45°, …, 315°. columns, rows, tile_px, yaw_step ve
center_m atlasın içindedir. impostor.span_m tek kartın fiziksel kenarıdır.
View → Card mip veya preview.mip (0–5 tamsayı, yalnız impostor=true)
her yönü ayrı ayrı 160, 80, 40, 20, 10 veya 5 piksele indirir. Fiziksel
boyut sabittir. Her seviye orijinalden doğrusal ışıkta alfa ağırlığıyla
hesaplanır. 0,5 kesiminde kapsam hatası en düşük olacak eşik aranır.
Alfa artışı 2 katla sınırlıdır. Çok küçük kartlarda kapsam kaybı mümkündür.
Özel LOD modunda proxy sınırı son etkin mesh eşiğine bağlıdır. Auto için
kutu artık kaynak anahtarından okunur, her sahip için tüm mesh'ler taranmaz.
Önizleme diske yazmaz. Sahneye ekleme, reçete uygulama ve varyant üretimi
ayrıca aydınlatmasız bir çalışma zamanı atlası hazırlar. UI, Python ve IPC
aynı vegetationPrepareScene yolunu kullanır. vegetation.scene_apply ve
vegetation.scene_get sonuçlarında isteğe bağlı card_material ortak malzeme
adıdır. RTP bu adı vegetation kaydında, dokuyu ortak malzemelerde saklar.
Player reçete üretmeden adı yeniden çözer. Kaynak başına sekiz çekimin
ek hazırlama maliyeti ölçülmedi. Aynı atlas örnekler arasında paylaşılır.

Bağlı scatter kaynakları için Material Preview ve Player raster yolunda
uzak LOD tek bir quad kullanır. 384×192 atlas, 4×2 hücre, 80×80 içerik ve
her kenarda 8 piksel boşluk vardır. Yerel +Z yönü 0°, +X yönü 90°.
Kart kameraya döner. Her 45° aralığın ortasındaki 22,5° boyunca komşu
yönler yumuşak geçişle karışır. Diğer açılarda tek yön örneklenir.
Ortak yüzeylerde renkler karışır, farklı siluetlerde kart üzerinde sabit
bir desen alfa kapsamını kademeli değiştirir. İki ayrı UV kullanılır.
Ortografik görünüm paralel ışın kullanır. Gölge atlasında kart çiziliyorsa
ışık görünümü esas alınır. Hareket vektörü önceki görünümden ve aynı
bitkinin önceki GPU yayından hesaplanır. [GPU rüzgârı](FOLIAGE_HIERARCHICAL_WIND.md)
kaydı yoksa kart sabit kalır. CPU sinüs yedeği rasterda devre dışıdır.
Solid/Matcap albedo ve alfa örneklemez.
Bağımsız sahne nesnesi ve RT geometri yolu değişmedi. Kütüphane GLB'leri,
eski veya eksik kart malzemeleri profil proxy'sine döner. Eski düzenlenebilir
bitkiye reçetesini yeniden uygulamak atlas üretir.

Antigravity Parti 7 ve 8 tamamlandı. [Parti 8](VEG_LOD_MEASUREMENTS_BATCH.md)
upstream geometrik siluet girdileri sağlar. Yerel alfa maskeli önizleme IoU
ile karşılaştırırken aynı projeksiyon, kadraj, örnekleme ve eşik kullanılmalı.

## Reçete yedekleme ve kurtarma · kaynakta, canlı kabul bekliyor

Studio menüsünden Vegetation Studio açıldığında arka plan taraması başlar.
Saved plants içinde Repair missing files yeniden tarar. Cancel scan tamamlanmış
onarımı korur. Backup location kullanıcıya özel SDL tercih dizinindeki
VegetationBackups yolunu gösterir. Her asset kökü ayrı bir alt dizin kullanır.
İlk tarama eski, geçerli üretilmiş reçeteleri ve plant-*.json önayarlarını
yedekler. Yeni kayıtlar hemen yedeklenir. Açıkça üzerine kaydedilen farklı
reçetenin bir önceki hali .previous uzantısıyla saklanır.

Generated içindeki eksik GLB, JPG, .asset.json ve .recipe.json yeniden oluşturulur.
Bu davranış elle silinen dosyaları da kapsar. Mevcut dosya otomatik değiştirilmez.
Hatalı veya çelişen JSON, üretici sürümü farkı ve yeniden üretim sırasında farklı
GLB saptanırsa errors alanını inceleyin. Sağlam görünen tüm GLB'ler tarama sırasında
bayt bayt denetlenmez. Bu mekanizma harici modelleri, tüm assets kökünü veya
disk kaybını kapsamaz. Kök taşınırsa eski yedek dizini otomatik seçilmez.

IPC `vegetation.repair` ve Python `rt.vegetation.repair(asset="Daisy_42", dry_run=True)`
aynı servisi çağırır. asset uzantısız dosya adıdır. Boş bırakılırsa tüm Generated
ve önayarlar taranır. dry_run eksikleri pending ile bildirir. Normal işlem
repaired, backed_up, writes, errors, cancelled ve backup_directory döndürür.
Tek öğe hatası diğer onarımları durdurmaz. Script ile draft açmak tarama başlatmaz.
vegetation.build kayıt yanıtı asset_path ve backup_path içerir. Kaydedilmiş
projelerin ve Player'ın bu klasöre bağımlılığı yoktur.

Antigravity Parti 5 ve 6 pilotları panoda. Parite öncesi katalog açılmayacak.
LOD ölçümü scripts/test/bench_vegetation_lod.py ile seed 42 ve sekiz yön kullanır.
Alfa maskeleri fiziksel ölçek ve bitki kökü korunarak hizalanır. En kötü yön,
ortalama ve yön başına IoU raporlanır. Bu ölçüm tarif kalite seviyelerini
karşılaştırır. GPU scatter seviyelerinin doğrudan ölçümü ayrı yapılmalıdır.
Çalışma zamanı geçişi, çok yönlü hata ölçümü ve GPU maliyeti henüz doğrulanmadı.

## Parti 1–4 ve Edit · kaynakta hazır, x64 Release ve canlı kabul bekliyor

21 Aralık · Antigravity'nin 3 çim, 4 çalı, 4 çiçek ve 3 eğrelti önayarı
PlantCatalog.cpp üzerinden ortak servise bağlandı. Mevcut 3 ağacın profilleri
değişmedi. Yeni ağaç adayları seed 1/7/42 paritesi gelene kadar kapalı.
Parti 5 Antigravity'de. Python ve IPC aynı vegetation.species, parameters,
build, draft, preset ve scene yollarını kullanır. species yanıtında growth_forms
ve generators ada göre okunur. Eski generator alanı referans ağaç sürümüdür.
Örnek Python çağrısı `vegetation.build("Daisy", {"seed": 42, "petalColor": "#cc4455"}, save=False)`.
IPC karşılığı `vegetation.build` için
`{"species":"Daisy","parameters":{"seed":42,"petalColor":"#cc4455"},"save":false}`.

Referans dışı bitkilerde reference yüksek, scatter düşük detaydır. game,
dal düzenleme ve ağaç varyantları desteklenmez. Bilinmeyen alan veya yanlış tip
alan adıyla reddedilir. Sayılar sınıra çekilir, tam sayılar yuvarlanır. Renkler
sRGB #rrggbb, üretici köşe renkleri doğrusaldır. GLB, sahne ve önizleme yerel
bitkilerde aynı renk atlasını kullanır. Player gömülü mesh kullanır.
Kütüphane dosyaları mevcut yerel trees dizininde, alt kategori tür bazındadır.

Edit görünümü iki ucu ve en çok sapan ara noktaları seçer (en çok 9).
Show all control points tüm kaynak indekslerini açar. Seçim önizleme öncesi
hesaplanır. Eğri ve kayıt biçimi değişmedi. Kontroller NEXT_BUILD_CHECKS.md.
stats.mesh_bytes yalnız dolu vertex ve indeks dizilerinin bayt toplamıdır.
GPU belleği, ayrılmış kapasite, doku ve topoloji dahil değildir. Sonraki ölçüm
aynı seed ile siluet, süre ve bellek karşılaştırması. Otomatik çalışma zamanı
LOD geçişi ve impostor dağıtımı bu değişiklikle gelmedi.

## Önceki devir · VEG7b kabul edildi, öncelik akıllı katalog ve Edit

Son kullanıcı yönlendirmesiyle ilk iş Antigravity teslimlerini panele bağlamak.
§4 Parti 1–4 ve Parti 5 iş bölümünü oku. GrassTuft, ShrubGenerator, FlowerGenerator,
FernGenerator bağımsız kaynaklarını ve ağaç adaylarını denetle. Tür yeteneklerine
göre panel ve araçları göster. Referans adaylarını parite geçmeden açma.
Aynı çalışma planında aşağıdaki Edit iyileştirmesini koru.

Kullanıcı canlı denemeleri ve RTP kayıt/aç turunu sorunsuz tamamladı. Tek geri
bildirim, Edit modunda seçili çizilmiş dalda çok fazla kontrol noktası görünmesi.
PlantBranchStroke.h içinde çizim örnekleri ve Edit döngüsünü incele. Uçları ve
önemli kıvrımları koru. İlk açılışta sık noktaları grupla, gerekince ayrıntıya
erişim sağla. Seçmek veya yakınlaştırmak kayıtlı eğriyi değiştirmemeli.
Sürükleme, iptal, geri al, kayıt/aç, dar panel ve farklı ölçekleri doğrula.
Sonra yol haritasındaki mesh optimizasyonu, LOD ve impostor çalışmalarına dön.
Her aşamada [TreeGen katkı takibini](VEG_TREEGEN_CONTRIBUTIONS.md) güncelle.

## VEG7b · 21 Aralık 2026 11.51 x64 Release · canlı IPC geçti

Boş Studio sahnesinde test_vegetation_branches.py geometri ve taslak kontrolleri,
kısmi kesim, opaklık önizleme farkı, geri al/yinele ve seçim geçti. İlk denemede
varsayılan parent=t kayıtta atlandığından test düzeltildi. Üç test işlemi geri
alındı, sahne testi bu redo geçmişi kabul edilerek tekrarlandı.

Ek olarak scene_apply ile aynı meşe üzerinde revizyon 3–6 kontrol edildi.
Height 10.75 → 13.5, Lean 0.10 → 0.35, branches 12 → 2 → 12. t/b10 kesimi
bekledi, manual2 geçici olarak gövdeye geçti. Yeni manual3 t/b1 üzerine eklendi.
12 dalda manual2 tekrar t/b10 üzerinde, manual3 t/b1 üzerinde kaldı.
Her adımda Scots Pine 7.25 m ve English Oak arasında select.object ile geçildi,
önceki kayıtlar doğrulandı. Ayrı konumda da seçim geçti. Kullanıcı ayrıca canlı testleri ve
proje kayıt/aç turunu doğruladı.

11.30 sürümünde Draw kullanıcı kabulü aldı. Azalan branches ile t/b10 budaması
geçersiz olunca tüm düzenlemelerin reddedilmesi ve leafOpacity 0.1 ile aynı
önizlemenin dönmesi açık Studio'da yazmasız IPC ile tekrarlandı.

Yeni kodda Scene seçimi, düzenleme sürmediğinde ağacın kendi reçetesini yükler.
Done ile araçtan çıkıp sahnede seç veya Outliner kullan. Manuel taslak uyarısı
varsa önce uygula veya iptal et, sonra Edit selected kullan. Edit ile çizilen
dalın hattını seçip düğümlerini taşı. Üretilen veya kısaltılmış dalı sürükleyerek
bük. Prune ile dalı kesen bir çizgi çiz veya kesim yerine tıkla. İlk kesişim
kullanılır. Remove whole branch tüm dalı kaldırır. Regrow kesimi geri alır.

Python rt.vegetation.draft ve IPC vegetation.draft için set, branchEdits içinde
{"axis":"t/b10","prune":true,"at":0.55} kabul eder. Kesim at değeri 0.02–0.999
arasında, kısaltılmamış eksen üzerindedir. at yoksa tüm dal gider. axes yanıtında
end görünür son oranı, segments tam eksenin örnek aralığı sayısını verir.
inactive_edits eksik üretim yuvalarındaki pasif işlemleri, reattached_strokes
geçici olarak mevcut en yakın üst eksene takılan çizim kimliklerini bildirir.
Reçetedeki parent korunur. Aynı yuva geri dönerse önceki işlem de döner.
Seed değişince aynı kimlik farklı mekânsal konuma gelebilir. Bozuk yollar,
döngüler ve eksik manuel ana dallar reddedilir. Dal günlüğü nesneye aittir.
Taslak geri alma geçmişi ağaçlar arası taşınmaz.

Tree leaves araç içinden ortak ayarlara erişir. Yaprak saydamlığı alfada
deterministik piksel eleme ile yaklaşık uygulanır. Referansla görsel eşleşme
manuel olarak doğrulanacak.

## VEG6b ve VEG7 · Canlı kabul, 21 Aralık 2026, 11.30 Studio x64 Release

- Harici IPC üzerinden test_vegetation_branches.py üç türde geçti. Boş oturumda
  check_scene de geçti. Geçici adlar ve temizlik için sarmalayıcı kullanıldı.
  Referans eğri noktası, 300% kalınlık sınırı, Fan out 2 → 6, Shape, Prune,
  alt dal takibi, spline güncelleme ve Undo/Redo doğrulandı.
- Vulkan Solid gerçek sahnede geçici English Oak, seed 7, Scatter. Altı karede
  taban → dal ailesi → bükme → budama → geri büyütme → boy ve eğim değişimi
  sırasıyla 5642, 7569, 7569, 5642, 7569, 7323 üçgen. Her geçiş görüntüyü
  değiştirdi. Görüntüler bellekte incelendi. Geçici nesneler kaldırıldı.
- Kullanıcının Library seçimiyle ayrı English Oak oluştu. Yarıçap 0.39 → 0.521 m,
  lean 0 → -0.533 ve beş Draw kaydı aynı sahne nesnesine ulaştı. Dördüncü dal
  üçüncüye 0.737 oranında bağlandı. Eksenler arası bağlantı hatası 0.00000 mm.
  Üçüncü dal budanınca dördüncü de kayboldu. Sahne revizyonu 16 iken altı kesim
  ve üç büküm dahil tüm taslak değerleri eşleşti. Kullanıcı ağacına yazılmadı.
- Pencere otomasyonu açılamadı. Kullanıcı girdileri IPC ve viewport ile gözlendi.
  Basılı tutma önizlemesi, Edit noktaları, taban taşıma, farklı UI ölçekleri ve
  yeni düzenlemelerle RTP yeniden açma hâlâ ayrı kabul gerektiriyor.

## VEG7 · Dal şekillendirme ve budama (21 Aralık 2026)

Ana sahnede Draw sürüklemeyle dal ekler. Edit çizilmiş dalın noktalarını düzenler.
Altın tabanı gövdeye, doğal dala veya reçetede daha önce gelen çizilmiş bir dala
sürükleyerek alt dallarıyla taşı. Insert before ve Remove point nokta sayısını
değiştirir. Fan out seçili çizilmiş dalın iki kopyasını, çizilmiş alt dallarını ve
onların düzenlemelerini ana dal ekseni etrafında ±120 derece döndürerek ekler.
Üretilen yan sürgünlerin yeni kimliğe göre kendi rastgelelik akışları vardır.

Shape ile doğal dal veya çatala tutunup sürükle. Taban sabit kalır, alt dallar
bağlantıdaki yer değiştirmeyi izler. Prune tutarken etkilenen eksenleri gösterir,
aynı yerde bırakınca tüm alt ağacı gizler. Regrow ilgili kesimi, Unbend tek
bükümü kaldırır. Reset branch edits ikisini de temizler, çizim kayıtlarını korur.
Budanmış çizimler de 24 dal sınırına dahildir. Referansın withoutBranch işleminden
farklı olarak Prune reçeteyi korur. Edit içindeki Remove branch kalıcı kayıt
kaldırma işlemidir ve çocukları olan bir dal için reddedilir. Ara kesit budama,
çizim sırasında derinlik tekerleği, topraktan gövde ve örtülme testi henüz yok.

Python rt.vegetation.draft ve IPC vegetation.draft aynı sözleşmeyi kullanır.
axes yanıtı id, parent, attach, radius ve yerel points verir. set ile tüm
parametrelerin yanında parameters.branchEdits dizisini gönder. Örnek kayıtlar
{"axis":"t/b0","at":0.6,"delta":[0,0.4,0]} ve {"axis":"t/b0/f0","prune":true}.
at aralığı 0.05–1, delta yerel metre cinsindedir. Aynı dalın bükümleri toplanır.
En çok 256 işlem kabul edilir. Gerçek kimliği axes üzerinden al. Geçersiz dal yolu
reddedilir. Geçici eksiklik için VEG7b bölümüne bak. Kayıt silinince o düzenleme geri alınır. fan_out isteği revision ve
çizilmiş dalın sayısal id değerini alır. Taslak sonrası sahneye scene_apply ile
uygula. UI canlı güncellemeyi kendi başına sıraya alır.

Kaynak incelemesi için upstream branch-sketch.js, branch-growth.js, grow.js ve
index.html çizim araçlarına bak. Referansın dal zinciri, çevrim reddi ve eğri
örneği Node ile sınandı. Yerel eşdeğerlik testleri yeni x64 Release bekliyor.
Önceki VEG6b notlarında sabit taban ve doğal dal bükme eksikleri artık tarihsel.

## VEG6 · Ana sahne ve spline dalları (21 Aralık 2026)

Varsayılan Scene çalışmasında Grid veya List seçimi Position noktasında yeni bir
ağaç üretir, ana sahneye ekler ve seçer. Konum ağaçlar arasında otomatik değişmez.
Taslak geçmişi varsa Add new tree onayı gerekir. Biten üretim normal scene_apply
yolunu ve Scene Undo geçmişini kullanır. Compare eski Mesh görünümüdür.
IPC workspace adları scene ve mesh olarak korunur. Yeni bir viewport açılmayacak.

VEG6b · Edit selected sonrasında alttaki Draw, Edit, Undo, Redo ve Done
çubuğu kullanılır. Hazır spline oluşturulmaz. Gövde, dal veya çatal üzerinde
tutunma işaretini gör, sol tuşu basılı tutarak çiz, bırakarak uygula. Esc iptal
eder. Edit seçiliyken beyaz noktaları sürükle veya seçilen nokta için XYZ gir.
Taban ana dala sabitlenir. Alt dalları silmeden ana dal silinemez. Seçim
izdüşüm ve derinlik tahmini kullanır. Yaprak ve nesne örtülmesi testi yok.
Alt çubuk Undo/Redo taslak geçmişidir. Sahne Undo sonrası Edit selected ile yenile.

Live scene updates varsayılan açık. UI sürgüsü duraklayınca (180 ms) veya
bırakılınca (45 ms) mevcut ağacı arka planda üretir. Sonuç kaynağı, proje ve
revizyonu eşleşirse ana iş parçacığında uygular. Script taslağı otomatik yazmaz.
Yeni kaynak kod kullanıcı x64 Release derlemesi ve görsel kabul bekliyor.
Önceki derlemede geçici Weeping Willow dalı 242960 → 243684 üçgen, aynı dal
uzatılınca yerel max X 8.578 → 15.578 m. Deneme nesneleri kaldırıldı.

IPC ve Python vegetation.draft action=axes ve revision ile düzenlenen taslağın
yerel eksenlerini alır. Her eksende id, radius (metre) ve points var. set
parametrelerindeki branchSplines kayıtları parent (varsayılan t), smooth
(varsayılan false) ve isteğe bağlı brush taşır. Dal kimliği t/manual<ID>.
Önce ebeveyn gelmeli. Eksik ana dal hata verir. set için isteğe bağlı gesture
aynı sürükleme içindeki değişiklikleri tek geri alma adımında gruplar.

Draw örnek fırçası {"width":1,"taper":0.06,"shoots":6,"reach":1,"foliage":1,"variation":0}.
Altı alan zorunlu. Aralıklar vegetation.parameters branch_splines.brush içinde.
Fırçalı çizimde radius ek üst sınırdır. Gerçek taban yarıçapı bağlantıdaki
kesitin %59'unu aşamaz. Uzunluğa göre eş aralıklı örnekleme, yan dallar
ve ince sürgünler çalışır. Referansın son kat küçük çatalları, çizim sırasında
derinlik tekerleği, topraktan çizim ve yerleşik dalları bükme henüz yok.
Mevcut açık spline nesnesinden 25 örnek alan eski API uyumluluk için korunur.

```python
plant = rt.vegetation.scene_get()
draft = rt.vegetation.draft(dict(action="open"))
draft = rt.vegetation.draft(dict(action="set", revision=draft["revision"],
                                 species=plant["species"], parameters=plant["parameters"]))
draft = rt.vegetation.draft(dict(action="branch", revision=draft["revision"],
                                 spline="BranchGuide", attach=0.45, radius=0.06))
edit = {k: plant[k] for k in ("object", "source_id", "revision", "species")}
changed = rt.vegetation.scene_apply(dict(**edit, parameters=draft["parameters"]))
```

IPC vegetation.draft aynı istekleri alır. branch eyleminde id verilirse var olan
dal yeniden örneklenir. Silmek için set ile tam parametrelerde ilgili kaydı çıkar.
vegetation.parameters içindeki branch_splines sınırları listeler. En çok 24 dal,
her birinde id 1–1000000, attach 0.02–0.98, radius 0.002–1 ve points 2–32 adet
metre cinsinden XYZ ofseti. İlk nokta sıfırdır. Geçersiz kılavuz spline, hatalı
dizi branchSplines alanında hata verir. Taslak revision ve sahne revision ayrıdır.

## VEG5b · 21 Aralık 00.01.09 Release canlı sonuçları

Harici IPC orbit, A/B, quality ve presets --bundled geçti. Üç türde dokuz kalite
sayısı önceki ölçümlerle aynı. Dokuz hazır reçetenin perspektif önizlemeleri incelendi,
adjusted boş. 24 yön görüntüsünde 160 × 160 RGBA, boş olmayan alfa, çerçeve payı,
sekiz farklı görüntü ve her türde sabit dünya genişliği doğrulandı.
Kullanılan taslağı değiştiren testler çalıştırılmadı. Pencere erişimi hatası nedeniyle
panel görüntüsü doğrulanmadı. Bu ölçümler VEG6 öncesidir.

## VEG5b devamı · Ortak derleme öncesi

Kaynak ve MSVC /Zs denetimleri geçti. Studio açılmadı. Canlı kabul ve performans
ölçümleri [NEXT_BUILD_CHECKS](NEXT_BUILD_CHECKS.md) içinde. Eski ölçümler
önceki sürüme aittir.

- Mesh ve Focus mevcut CPU raster yolunda çift eksenli orbit, perspektif ve
  ortografik kamera kullanır. View... açıları dereceyle alır. Reset view ilk kameraya
  döner. True scale iki modelin merkez düzlemindeki piksel/metre değerini eşler.
- Frame in scene uygulanmış bitkiyi seçer ve mevcut sahne kamerasıyla kadraja alır.
  Sırasıyla vegetation.scene_get, select.object (nesne seçimi), camera.frame_selected
  (lock_pivot=false) ve vegetation.draft(action=scene) servislerini kullanır.
  Düzenleme sırasında sahneye geçici geometri eklenmez. VEG6 ile ana sahne tercih edildi.
  Boştaki önizleme verisi Apply ve Add için taşınır. Tam reçete değiştiyse yeniden üretilir.
- vegetation.build ve rt.vegetation.build için save=false ve preview nesnesinde
  yaw [-360,360], pitch [-90,90], zoom [0.5,3], perspective boolean kabul edilir.
  Varsayılanlar 32, 0, 1 ve false. impostor=true ile yalnız yaw kullan.
  En yakın 45 derecelik görüntü üretilir. Yanıtın impostor alanında index (0-7),
  views (8), span_m ve png_hex (160 x 160 RGBA, önceden aydınlatılmış) bulunur.
  JPEG dama zeminlidir. Sıfır yönü +Z, artan açı +X yönündedir. Pivot sınır kutusu
  merkezidir. Taslak değişince sekiz görüntü de düşer. IPC çağrıları bağımsızdır.
  Bu görüntüler henüz Player veya GPU uzak çiziminde kullanılmaz.
- Scatter LOD, rüzgâr kapalı olsa bile yalnız bağlı bitkilerden oluşan grupları
  tanır. Karma grupta mevcut davranış korunur. LOD0 aynı düz geometriyi kullanır.
  LOD1 ve LOD2 kurucusu kaynak dizilerini kopyalamadan okur. Uzakta mevcut
  çapraz kart kullanılır. RT, gölge ve rüzgâr ayarları değişmedi.
- vegetation.presets geçerli dosyaları sıralar. rejected sözlüğü yüklenemeyen
  adları ve nedenlerini verir. Dokuz örnek Release kitaplığına kopyalandı.
- GrassTuft.cpp Studio proje listesinde. Katalog, reçete yüzeyi ve Player üretimi açık.
  Halep çamı yalnız RT_VEG_CANDIDATES ile bağımsız testlerde açılır. ProcThreeTree
  v2.20.0 seed 1/7/42 sırasıyla 158056/157604/159920 üçgen ve 31090/30977/31556
  yaprak verdi. Seed 1 özetinde yalnız Node sürümü farklıydı. C++ paritesi açık.
  CrownForm, PineShootProfile ve kabuk bayrağı ortak. Spire ayrı davranış gerektirir
  ve açıkça reddedilir. Özel sürgünlü diğer türleri otomatik kaydetme.

## Okuma sırası
1. AGENTS.md ve AJAN_KOORDINASYON.md sonrasında bu not ve [son testler](NEXT_BUILD_CHECKS.md) içindeki VEG2b ve VEG1g.
2. [VEGETATION_STUDIO_ROADMAP.md](VEGETATION_STUDIO_ROADMAP.md) §1a–1b, §6a, §9–11 ve §13. Kullanıcı ana plana dönmek istiyor. Derleme beklerken bağımsız Studio düzenleme işlerini ilerlet. Önizleme, seçimden düzenleme ve GLB'siz sahne akışını koru. Spline, paint ve sculpt bağlantılarını ilgili fazda değerlendir.
3. [VEG_PORT_LEDGER.md](VEG_PORT_LEDGER.md) — oracle komutları, meşe referans sayıları, sapmalar.
4. Gerekirse [VEG0_SOURCE_AUDIT.md](VEG0_SOURCE_AUDIT.md) ve [AJAN_KOORDINASYON.md](AJAN_KOORDINASYON.md) §4 (Codex bölüşümü).

## VEG5b · Mesh ve Scene çalışma alanları

[ProcThreeTree](https://github.com/SamG-Coder/ProcThreeTree) v2.20.0 yerel
index.html ve kullanıcı ekran görüntüsündeki katalog, model ve denetçi düzeni
Studio'ya uyarlandı. Varsayılan Mesh görünümü orta alanda ortografik CPU
önizlemesi sunar. İki yan panel açık kalır. Scene görünümünde normal sahne korunur ve taslak için ayrı
görüntü üretilmez. Merkez dock bulunamadığında Focus view ile geçici büyük
görünüm açılır. Esc düzenlemeye döner.

Katalogdaki Grid ve List aynı taslağı değiştirir. Arama tür adına göre çalışır.
Görünür kartlar sırayla ortak vegetation.build önizlemesini çağırır.
Yalnızca 128 px doku saklanır. Yükleme sırasında veya hata halinde
growth_forms simgesi kalır. Liste görünümü yeni iş başlatmaz. Quick edit
kalite, seed, yükseklik, taç genişliği ve yaprak yoğunluğunu aynı taslağa yazar.
Sürüklerken tek bir üretim işi çalışır. Bekleyen değişiklikler son reçetede
birleşir. Ara karelerde Pin A ve kesin sayaçlar kapalıdır. Editör RGB görüntüsü
640 × 640, dışa aktarılan veya IPC ile dönen JPEG 320 × 320 kalır.

Python örneği

```python
draft = rt.vegetation.draft(dict(action="open"))
scene = rt.vegetation.draft(dict(action="scene", revision=draft["revision"]))
mesh = rt.vegetation.draft(dict(action="mesh", revision=scene["revision"]))
```

IPC vegetation.draft aynı alanları alır. workspace değeri mesh veya scene olur.
Geçişte revision artar, aynı seçim tekrarlanırsa sabit kalır. Eski revision veya
meşgul taslak reddedilir. Geçiş undo geçmişini değiştirmez. vegetation.parameters
her alanda inspector olarak shape veya material döndürür. Arayüzde Reset section
yalnız ilgili sekmenin bölümünü sıfırlar. API'deki reset group tam reçete grubuna
uygulanmaya devam eder. Scene sekmesi dağıtım, Export sekmesi çıktı içindir.

## VEG4 · Ortak ağaç üreticisi ve çalışma alanı

Water → Vegetation Studio → Scatter. Sol panel tür, sahne ve kitaplık işlemlerini,
Plant Inspector düzenleme, dağıtım ve dışa aktarımı barındırır. VEG4b ile tür
listesinin altında katlanabilir Preview, Pin A ile yan yana karşılaştırma,
View... ile kamera ayarı ve Focus view ile geçici büyük görünüm kullanılır.
Alt editörün seçimi korunur. Dar ekranda denetçi sol sekmeye geçer. Menü ve IPC aynı taslağı açar.
Python örneği

```python
rt.vegetation.draft(dict(action="open"))
tree = rt.vegetation.build("English Oak", parameters={"seed": 1, "meshQuality": "scatter"}, save=False)
```

IPC üzerinden vegetation.draft için action=open kullan. vegetation.parameters
growth_form ve meshQuality seçeneklerini verir. vegetation.build sonucunda stats
içinde mesh_quality, wood_triangles ve leaf_triangles bulunur. Geçersiz seçim reddedilir.
reference varsayılandır ve eski reçetelerle uyum için JSON'a yazılmaz. game ve
scatter üretim sırasında kopyaya uygulanır. Yeniden düzenlemede azaltma birikmez.
Kalite elle seçilir. Kameraya göre otomatik LOD geçişi yoktur.

20 Aralık 22.54.20 Studio Release üzerinde seed 1 ile doğrulanan üçgen sayıları

| Tür | Reference | Game | Scatter |
|---|---:|---:|---:|
| English Oak | 215772 | 100640 | 51912 |
| Scots Pine | 144976 | 67324 | 36196 |
| Weeping Willow | 178860 | 84136 | 39150 |

Söğütte iri yapraklar yakından belirgin. Dokuz önizleme incelendi. Panelin görsel kabulü açık.
TreeProfiles.h doğrulanmış türleri, büyüme biçimini ve ortak üreticinin ayarlarını
tutar. Yeni aday için önce reçete ve referans verisini doğrula. Mevcut biçim
yetiyorsa profil ekle. Farklı büyüme davranışı için ortak C++ üreticisini genişlet.
Antigravity pilotu sürerken üç tür dışında katalog açılmadı.

## VEG3b · 20 Aralık 2026 canlı ölçüm ve içerik kararı

Studio x64 Release 22.28.16 üzerinde harici IPC ile katalog, A/B, taslak,
kaydet/yükle, grup sıfırlama, dağıtım, Undo/Redo, aynı seed ile 128 yerleşimin
RTP dönüşüm ve kaynak baytları ve yeniden açılış geçti. Yeniden açılan geçici
arazide biome.forest ve biome.grass ayrı ayrı, biome.rock hariç tutma ve
terrain.wetness ölçek maskesiyle 240'ar yerleşim verdi. Bu sayı maskelerin uzamsal
doğruluğunu kanıtlamaz. UI ölçekleri, RoadValley ve Player kabulü açık.
Bu oturumda kayıt kökü x64/Release/assets/vegetation/presets idi.

### Referans kataloğu

`node scripts/vegetation/group_catalog.mjs --json` türleri yerel referanstan okur.
1758 bitkinin 706'sı ağaç. Üç mevcut türün yaprak/kabuk eşleşmesinde 5 oak/furrowed,
21 pine/plate ve 3 lance/reticulate ek aday var. Kalan 674 ağacın farklı eşleşmesi
otomatik ret sebebi değildir. Ayrı yerel GLB envanterinde 17 model vardır.
[Antigravity pilotu](VEG_ANTIGRAVITY_PROMPTS.md) yalnızca analiz ve fixture işidir.

### Yakınlık deneyi

Her aday için `fixture.mjs --species "<tür>" --seed 1 --plain --out <geçici klasör>`
çıktısındaki recipe.json içinden species çıkarıldı. Geri kalan parametreler aynı
yaprak/kabuk çiftini kullanan mevcut türle vegetation.build ve save=false üzerinden
çalıştırıldı. Tümünde adjusted boştu. Bu deney yeni tür portu veya doğrulaması sayılmaz.
İlk iki sayı referans, son iki sayı mevcut C++ üreticisinden gelir.

| Tür | Ref. üçgen | Ref. yaprak | C++ üçgen | C++ yaprak |
|---|---:|---:|---:|---:|
| Aleppo Pine | 158056 | 31090 | 158056 | 31090 |
| Austrian Pine | 90592 | 8784 | 246440 | 44456 |
| Black Oak | 132884 | 20373 | 410960 | 83974 |
| Bog Pine | 92716 | 8558 | 156444 | 22723 |
| Canary Island Pine | 101080 | 10550 | 342944 | 66620 |
| Chinese Pine | 126468 | 19633 | 140834 | 22910 |
| Deodar Cedar | 232504 | 35054 | 335762 | 58695 |
| Himalayan Blue Pine | 100152 | 9286 | 295228 | 53834 |
| Humboldt Willow | 150004 | 24085 | 284796 | 50736 |
| Japanese Red Pine | 105664 | 15432 | 130236 | 21071 |
| Japanese White Pine | 154796 | 25243 | 143540 | 22429 |
| Jeffrey Pine | 104528 | 10964 | 341502 | 65838 |
| Korean Pine | 108016 | 11348 | 338896 | 64730 |
| Limber Pine | 115756 | 17435 | 104944 | 14732 |
| Loblolly Pine | 87216 | 8428 | 294010 | 56090 |
| Lodgepole Pine | 156988 | 19538 | 505944 | 101237 |
| Mexican Blue Pine | 81312 | 7479 | 117556 | 14965 |
| Mexican Weeping Pine | 105812 | 9105 | 236270 | 38160 |
| Mongolian Oak | 136004 | 21457 | 366402 | 74754 |
| Pin Oak | 114640 | 12108 | 467194 | 92047 |
| Red Pine | 80988 | 7727 | 229392 | 41763 |
| Shortleaf Pine | 101080 | 10550 | 300508 | 56551 |
| Slash Pine | 121380 | 17841 | 216696 | 39987 |
| Southern Red Oak | 126420 | 19285 | 396276 | 81245 |
| Sweet Chestnut | 151952 | 24404 | 338436 | 63041 |
| Swiss Stone Pine | 229436 | 38255 | 243972 | 41597 |
| Turkey Oak | 133012 | 20709 | 431912 | 89642 |
| Virginia Pine | 122008 | 18478 | 113988 | 16473 |
| White Willow | 112304 | 17460 | 281448 | 53112 |

Yalnız Aleppo Pine iki sayıda eşleşti. İzlemeli fixture ile 1, 7 ve 42 seed
değerlerinde üçgen, köşe, yaprak ve dal sayıları eşit çıktı. Kabuk ve yaprak
sınırlarının birleşimi ile Studio bounds_min/max arasında en büyük mutlak eksen
farkları sırasıyla 1,510650 m, 1,256669 m ve 2,018908 m. Scots Pine kontrolünde
seed 1 farkı altı ondalıkta sıfır. Referans pine.js tablosu Aleppo için 87 mm,
Scots için 52 mm kullanıyor. Sapmanın hangi kısmını açıkladığı araştırılacak.

## VEG2h · Reçete ve model üretimi

Plant Generator içindeki Recipe presets kartı yerel JSON kitaplığını yönetir.
Save new yeni bir dosya oluşturur. Refresh dışarıdan eklenen dosyaları bulur.
Load recipe yalnızca taslağı değiştirir. Edit selected hedefi korunur.
Önce Pin A ile eski görünümü sakla. Yükledikten sonra Apply changes ile sahneye aktar.
Undo taslağı geri alır. Kaydedilen dosya kalır.

**Antigravity için içerik işi** · Mevcut ağacın parametreleri yetiyorsa
`assets/vegetation/presets/plant-<ad>.json` üret. Ad 1–64 ASCII harf, rakam,
alt çizgi veya tire içerebilir. Üst sınır dosya başına 64 KiB. Örnek dosya biçimi

```json
{
  "version": 1,
  "generator": "3f0e5cf63ac037567bad71b8d886efa21f92c377",
  "species": "Scots Pine",
  "parameters": {"seed": 42, "height": 12}
}
```

`vegetation.presets` sürüm ve jeneratör kimliğini döndürür. İkisi de eşleşmeli.
`vegetation.parameters` ile türün geçerli alan, grup ve seçeneklerini oku.
Eksik alanlar tür varsayılanını kullanır. Sayılar motorun mevcut sınırlarına çekilir.
JSON dosyası yeni bir botanik tür kaydetmez. Kopyalanan taslak RTP içinde mevcut
kaynak sistemiyle yaşar. Player'ın dosyaya veya Python'a ihtiyacı yoktur.

```python
v = rt.vegetation
d = v.draft()
d = v.draft(dict(action="set", revision=d["revision"], species="Scots Pine",
                 parameters=dict(seed=42, height=12)))
v.save_preset("Pine_42", d["revision"])
d = v.draft(dict(action="reset", group="Quick edit", revision=d["revision"]))
d = v.load_preset("Pine_42", d["revision"])
```

IPC eşleri `vegetation.presets`, `vegetation.save_preset` ve `vegetation.load_preset`.
Son ikisi `preset` ve `revision` alır. Yanlış ad, biçim veya alan
`invalid_parameter`, meşgul ya da eski taslak `vegetation_failed` döndürür.
Python aynı hataları istisna olarak bildirir. Taslak açıkken düzenleme yap.
Seri denemelerde `vegetation.build` ve `save=false` kullan.

**Yeni büyüme biçimi** · Referans türlerini [port kaydı](VEG_PORT_LEDGER.md)
üzerinden doğrula. Üretilen inl dosyalarını elle değiştirme. Çim tutamı gibi farklı
topolojiler için paylaşılabilir C++ üretici ve ona ait şema gerekir. Her çeşit için
ayrı sınıf açma. Düz TriangleMesh/DNA çıktısını, sabit seed testini ve CPU yolunu koru.

## VEG3b · Dağıtım ve arayüz

VEG4 öncesinde Vegetation Studio (Plant Generator) aynı alt paneli açıyordu. Yerleşim kimliği
korundu. Geniş düzende tür, reçete ve kayıtlı bitkiler solda, önizleme ortada,
Edit / Distribute / Export sağda. Dar düzende Library reçete ve dışa aktarmayı içerir.

Distribute uygulanmış kaynağı kullanır. Grup seç veya New terrain group ile boş
grup oluştur. Mevcut scatter.create_group işlemi geçmişe kaydolmaz. Arazi grafiği
çalıştıktan sonra Refresh group ile alanları güncelle. Density olasılıksal kabul,
Exclude eşikte ret, Scale ölçek etkisidir. Boş dize maskeyi kapatır. FoliageLayerNode
bağlı grubun kurallarını okur. Grup seçmek yeni graf düğümü oluşturmaz.
Bind konumları tutar. Refill terrain elle boyananlar dahil tüm grubu yeniler.
Boş sonuç sahneyi değiştirmez. Bağlama ve doldurma ayrı Scene Undo işlemleridir.
Draft Undo reçeteyi etkiler. Geçmiş işlemlerinden sonra Refresh group kullan.

IPC yöntemi `vegetation.scatter`. Python aynı istek nesnesini kullanır.

```python
plant = rt.vegetation.scene_get()
scatter = rt.vegetation.scatter
target = dict(group="Forest", source_id=plant["source_id"])
info = scatter(dict(target, action="distribution"))
if "biome.forest" in info["fields"]:
    bound = scatter(dict(target, action="bind", expected=info["state"],
                         rules=dict(density_mask="biome.forest", slope_max=38,
                                    min_distance=2, target_count=500, seed=42)))
    # Grubun tüm yerleşimlerini değiştirmek istediğinde çalıştır.
    # filled = scatter(dict(target, action="refill", expected=bound["state"]))
```

Üç işlemde slot gönderme. Grup adı veya metin ID ve kaynak UUID gerekir.
expected son state nesnesinin tamamıdır. Eski durum, eksik kaynak, render kilidi
ve boş dolgu vegetation_failed döndürür. Geçersiz kural veya eksik alan
invalid_parameter verir. Hata sonrası tekrar oku. Bind aynı UUID'yi yeniden eklemez.
Mesh grubu için boyama ve doldurma mevcut Scatter panelindedir.

Arazide konum ve görünüm ayrı seed akışları kullanır. Aynı backend ve aynı
ayarlarla tekrar kontrol et. CPU ve GPU aday seçimlerinin eşitliği garanti edilmez.
Mevcut RTP kayıtları otomatik yeniden dağıtılmaz. Player hazırlanmış veriyi okur.

## Nerede kaldık
| İş | Durum |
|---|---|
| VEG0 denetim | Bitti |
| 1a Node oracle (`scripts/vegetation/`) | Bitti, deterministik |
| 1b PRNG/gürültü/eğri/renk/meşe tarifi | Bağımsız test **ALL PASSED** |
| 1c gövde + dal + yaka + kök + kapak + kararlı kimlik | Bağımsız test **ALL PASSED**, bit düzeyinde aynı |
| 1d yaprak, taç AO'su, kabuk ve yaprak dokusu | Bağımsız test **ALL PASSED**, dört senaryoda geometri, renk ve dokularda 0 fark |
| 1e GLB + sidecar + tarif + önizleme | Bağımsız test **ASSET PASSED** (GLB geri okundu) |
| 1f | Kullanıcı Studio IPC için **ALL PASSED** bildirdi. Smoke_Oak seed 7 dosya kontrolü **ASSET PASSED**. Python ve panelin canlı kabulü ayrı. |
| 1g | English Oak, Scots Pine ve Weeping Willow bağımsız C++ karşılaştırması VEG1g ALL PASSED. GLB testi temiz süreçte de üç türde geçti. Studio kataloğunda yalnız English Oak doğrulandı. |
| VEG2 ilk adım | Kullanıcı x64 Release derledi. Studio önizleme IPC testi ALL PASSED. Panel etkileşimi, gömülü Python ve bağımsız C++ testi henüz doğrulanmadı. |
| VEG2a | Kullanıcı derledi. Studio IPC, seçimden düzenleme, undo/redo, bağımsız kopya ve RTP yeniden açma geçti. Panel, Python ve Player kabulü açık. |
| VEG2b | Yeni Release ile gecikmesiz IPC geçti. RTP yeniden açıldıktan sonra iki grupta Fill dörder örnek üretti. Oak kopyasında ışık ayarı 3 korunarak 18 dokudan 6 etkin dokuya düşüldü. |
| VEG2c | Plant Generator ilk kartı seed, height, spread ve density alanlarını topluyor. Görünen ad veya tarif anahtarıyla arama ve tür varsayılanından farklı alanları süzme eklendi. Bunlar panel görünümü ayarlarıdır. Tarif ve sahne API'leri aynı. /Zs geçti, NEXT_BUILD_CHECKS içindeki canlı kabul açık. |
| VEG2d | ProcThreeTree 3f0e5cf editor/compare.js referansıyla Pin A, Replace A, Unpin A ve True scale eklendi. Canlı A/B IPC ve Python geçti. Panel kabulü açık. |
| VEG2e | Taslak geçmişinde 60 adım sınırı, undo, redo, reset ve revizyon denetimi canlı IPC ile geçti. Python undo geçti. Sürükleme ve panel etkileşimi açık. |
| VEG2f | Focus view ve Shuffle seed canlı IPC ve Python ile geçti. Odak Plant Generator içinde kalır. Önizleme hâlâ 320 × 320 CPU görüntüsüdür. Panelin görsel ve klavye/fare kabulü açık. |

**VEG2g** · English Oak, Scots Pine ve Weeping Willow kaynakta açık. Geniş düzende
soldaki tür listesini, dar düzende Species seçicisini kullan. Undo ve Redo hem türü
hem ayarları geri yükler. IPC `vegetation.draft` ve Python aynı alanları alır.

```python
d = rt.vegetation.draft()
d = rt.vegetation.draft(dict(action="set", revision=d["revision"],
                             species="Scots Pine", parameters=dict(seed=7)))
d = rt.vegetation.draft(dict(action="undo", revision=d["revision"]))
```

`species` yalnız `set` ile geçerlidir. Atlanırsa mevcut tür korunur. Tür varsayılanları
için `parameters={}` gönder. Tanımsız tür reddedilir ve geçmiş değişmez.

**VEG3a** · Scatter ve Foliage kaynak satırında Plant → Create variants seç.
Yalnız parametrik bağlı bitkiler desteklenir. Bir defalık işlem seçilen kaynağın
ağırlığını 2–4 kaynağa böler. Özgün kaynak bağlı kalır. Diğerleri sahneye nesne
eklemeden bağımsız düzenlenebilir RTP kaynakları olur. Her tekrar yeni kaynak
ekler. Başka bir ayar denemeden önce Undo kullan. Büyük ağaçlarda üretim sırasında
arayüz bekleyebilir. Bu sürüm örnek başına ayrı renk tamponu kullanmaz.

IPC `vegetation.scatter` ve Python aynı işlemi çağırır.

```python
slot = dict(group="Forest", slot=0)
s = rt.vegetation.scatter(slot)
r = rt.vegetation.scatter(dict(**slot, action="variants", source_id=s["source_id"],
    revision=s["revision"], count=3, amount=0.65, shape=1.0, color=1.0))
print(r["changed"], r["variants"])
```

Örnekteki sayılar varsayılanlardır. `amount`, `shape` ve `color` 0–1 aralığındadır.
Miktar sıfırken veya iki etki de kapalıyken grup değişmez. Biçim boy, gövde yarıçapı,
taç yayılımı ve eğimi değiştirir. Renk yaprak, uç ve kabuk renklerini değiştirir.
Varyant seçiminde yalnız grup seed'i ve yerleşim konumu kullanılır. Kaynak
tarifinin seed'i değişmez. `links[].instances` grup toplamıdır, `slot_instances`
ilgili kaynağın sayısıdır. Her varyantın kaynak kimliği, yuvası, ağırlığı, örnek
ve üçgen sayısı döner. Eksik kimlik, yanlış tip ve sınır dışı ayarda IPC
`invalid_parameter`, eski revizyonda `vegetation_failed` döner. Python istisna verir.

**Sıradaki adım** [üç tür ve ortak varyant canlı kontrolleri](NEXT_BUILD_CHECKS.md).
Otomatik bitkilendirme yol haritasının §9d bölümünde planlandı.

**Taslak** · Plant Generator ilk açılışta taslağı başlatır. IPC `vegetation.draft`
ile Python `rt.vegetation.draft` aynı taslağı kullanır. Sahneye uygulama ayrı kalır.

```python
d = rt.vegetation.draft()
p = dict(d["parameters"], seed=7)
d = rt.vegetation.draft(dict(action="set", revision=d["revision"], parameters=p))
if d["undo_count"]:
    d = rt.vegetation.draft(dict(action="undo", revision=d["revision"]))
```

`get` varsayılandır. `set` bütün geçersiz kılmaları değiştirir. `reset` tür varsayılanlarına
döner. `undo` ve `redo` yalnız taslak değerlerini taşır. Her yazma işlemi son taslak
revizyonunu ister. Bu revizyon sahne revizyonundan bağımsızdır. Alan hatası IPC'de
`invalid_parameter`, eski revizyon, meşgul taslak veya boş geçmiş `vegetation_failed` verir.
Python'da hata istisnadır. Yeni tarif açma ve başarılı sahne uygulaması geçmişi sıfırlar.
A referansı, kamera, filtre, ad ve konum geçmişe girmez. Panel kapanınca taslak bellekte kalır.

**Odak ve varyasyon** · `focus` kütüphane ile ayarları gizler. `restore` panelleri geri
getirir. İkisi de yalnız görünüm değişince revizyonu artırır. `focused` güncel düzeni
bildirir. `shuffle` mevcut seed dışındaki 0–999999 değerlerinden birini seçer. Sonuç tür
varsayılanıysa `parameters` içinde seed bulunmaz. Etkin varsayılanı `vegetation.parameters`
ile oku. Tek adımda geri alınır. A sabit kalır. Sahneye ve kütüphaneye yazılmaz.

```python
d = rt.vegetation.draft()
for action in ("focus", "shuffle", "undo", "restore"):
    d = rt.vegetation.draft(dict(action=action, revision=d["revision"]))
    print(d["focused"], d["parameters"])
```

**A/B önizleme** · IPC `vegetation.build` ve Python aynı parametreleri alır.

```python
oak = "English Oak"
a = dict(species=oak, parameters=dict(seed=7))
view = dict(yaw=32, zoom=1, reference=a, true_scale=True)
b = rt.vegetation.build(oak, parameters=dict(seed=42), save=False, preview=view)
print(b["reference"]["stats"], b["stats"])
```

B ana sonuçtur. A, `reference` altında aynı `recipe`, `jpeg_hex`, `stats` ve `preview_ms`
alanlarını taşır. Varsayılan kadraj her ağacı ayrı sığdırır. `true_scale` yalnız referansla
kullanılır ve iki görüntüye aynı piksel/metre oranını uygular. Her ağaç kendi merkezine
hizalanır. Hatalı başvuru IPC'de `invalid_parameter` ve `preview.reference` ile başlayan
alan yolu, Python'da istisna verir. Panelde A geçicidir. Kamera değişince ilk CPU üretim
süresi korunur, View yeni raster süresidir. GPU karşılaştırması ve aktarım ölçümü açık.

**Grup API'si.** Mevcut IPC `scatter.add_source` veya Python `rt.scatter.add_source("Forest", "Oak")` ile bağla. IPC `vegetation.scatter` veya Python `s = rt.vegetation.scatter(dict(group="Forest", slot=0))` ile oku. Slot sıfırdan başlar. Grup adı veya metin biçiminde ID ver. Dönen `object` değeri `plant:<uuid>` biçimindedir ve doğrudan scene_apply ile kullanılabilir. `links` bağlı grup ve yuvaları gösterir. `rt.vegetation.scatter(dict(group="Forest", slot=0, action="detach", source_id=s["source_id"]))` yerleşimi değiştirmeden bağımsız kopya üretir. `action="refresh"` aynı kaynağı kullanan grupları yeniler. Eski kaynak kimliği reddedilir. Kullanımdaki son sahne nesnesi silinirse düzenleme grup üzerinden sürer.

**Sahne API'si.** IPC `vegetation.scene_apply` parametrelerini Python'da `rt.vegetation.scene_apply(dict(species="English Oak", parameters=dict(seed=42), position=[2,0,-3]))` olarak ver. `vegetation.scene_get` ve `rt.vegetation.scene_get()` birincil seçimi veya `object` adıyla ağacı okur. Düzenlerken çağrıya sadece `object, source_id, revision, species, parameters` gönder. Parameters tüm geçersiz kılmaları değiştirir. Atlanan alanlar tür varsayılanına döner. Geçersiz istek invalid_parameter, kayıp nesne veya eski revizyon vegetation_failed verir. Python hatayı istisna olarak bildirir. Kayıtlı GLB içe aktarma ayrı çalışır.

## Uygulama yüzeyi
- Çekirdek: `Api/RtApiVegetation.h`. Panel (`UI/VegetationUI`), IPC ve Python aynı fonksiyonları çağırır; panel yalnız kaydedilmemiş taslağı tutar.
- Üretim çağıran iş parçacığında koşar; yalnız kütüphane yenileme ve sahneye ekleme ana iş parçacığındadır. `batch` içinde pencereyi bekletir.
- Çıktı `assets/vegetation/trees/Generated/` (git dışı): `.glb`, `.asset.json`, `.recipe.json`, `.jpg`. `.recipe.json`'u olmayan dosyanın üzerine yazılmaz.
- GLB'yi `VegetationAsset.cpp` doğrudan yazar. Sahne dışa aktarıcısından geçmediği için `export_scatter` gerekmedi.

## Testler
`scripts/vegetation/run_{primitives,wood,foliage,asset}_test.ps1` (Studio'yu derlemez).

## Bölüşüm
- Codex çekirdek, Studio, API, Scatter, Terrain ve Biome işlerini birlikte yürütür.
- [Antigravity görevleri](VEG_ANTIGRAVITY_PROMPTS.md) içerik ve izole üretici modülleriyle sınırlıdır.
- [Yol haritası §6a](VEGETATION_STUDIO_ROADMAP.md) kapsamındaki GLB'siz sahne düğümü, RTP ve bağlı scatter yenilemesi kaynakta mevcut. GLB isteğe bağlıdır. Kabul durumu yukarıdaki tabloda.

## Dikkat
- Hiçbir şey commit edilmedi.
- `RayTrophiStudio/assets/vegetation/trees/` yalnız yerel: git'e ekleme, silme.
- Köşe rengi (taç AO'su, renk çeşitliliği) dosyada var, renderer henüz çizmiyor (Codex, VEG3).
- Smoke_Oak sahneye ekleme ve materyal kontrollerinden geçti. Görsel kabul ve kaydet/aç bekliyor.
- Kök `LICENSE.txt` içindeki `[year] [fullname]` dağıtımdan önce doldurulmalı.

## Ajan-öncelikli sözleşme
Yol haritası §1b'de (2026-12-20). Kararlı dal kimliği 1c'de bitti (`LimbInfo::id`); 1f brief'ine tür/parametre keşfi, alan yollu hata ve üretim istatistikleri.

## Yön: taranmış ağaçlardan öğrenmek (kullanıcı kararı, 2026-12-23)

Hedef, hazır ağaç paketine ihtiyaç bırakmamak: `E:/bridgeKlasoru/Downloaded/tree_pack` örnek alınır, Vegetation Studio'nun gövde, dal ve yaprak üretimi güçlendirilir. Geometri kopyalanmaz, ölçü alınır.

- **Dosyada okunabilenler:** tam iskelet (dal ekseni, dallanma sırası ve açısı), eklem başına kalınlık, dal türü ve örnek dönüşümü, yaprağın dal üzerindeki yeri ve eğimi, yaprak UV'sinde birebir yaprak kalıbı. Renk dokusu yok.
- **Hazır okuyucu:** `scripts/island/bake_nanite_trees.py` (`tubes`: iskeletten gövde örgüsü; yaprak bölümü: UV'den uzaya eşleme).
- **Yaprak boyayıcı:** `scripts/island/leaf_paint.py`, kalıptan damar, ton, leke ve normal üretir. `PttMaps` yaprak dokusuna aday.
- **Olası ilk parti:** tür başına ölçü tablosu (dallanma açısı, uzunluk ve kalınlık oranı, yaprak yoğunluğu), Studio'nun aynı türüyle sayısal fark, en büyük farktan başlanır.
