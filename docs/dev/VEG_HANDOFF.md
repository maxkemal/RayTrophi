# Vegetation Studio — devir notu (2026-12-20)

> **Durum:** CANLI — yeni sohbet buradan başlar.

## Player ve uzak kartlar · 21 Aralık

English Oak, treegen.rtp'nin tek örnekli düz arazi kopyası, 1920×1080 Player.
Kartın kamera normaline bağlı kararması ve 180° çapraz öz gölgesi düzeltildi.
plant_card_lighting.glsl kart merkezini UV türevlerinden çıkarıyor. Taç ışığı
yaklaşıktır. Harici gölge ve zemin gölgesi yolunu korur. Geçiş maskesi daha ince.
Sekiz ana ve sekiz ara açı Auto ile denendi. 52.042 üçgenlik LOD'dan iki
üçgene geçiş görüldü. Yakına zorlanan 80 piksellik kartta yaprak boşlukları
azalıyor ve ara açıda desen seçiliyor. Yakın LOD eşiğini genişletme.
Vulkan 1.2 ve 1.1 SPV doğrulandı ve dağıtıldı. Android cihaz testi yapılmadı.

Parti 11 çamları yalnız RT_VEG_CANDIDATES altında. recipe_table.mjs --check
on profili kapsıyor. Aleppo 7/42 tamamlandı. Yedi çam × üç seed için yerel
v2.20.0 tekrarında reçete, yaprak sayısı ve geometri özetleri eşleşti.
Windows test aşamasında scripts/vegetation/run_asset_test.ps1 -Candidates -Refresh
ile üç kontrol ağacı ve 21 adayı karşılaştır. Eski Aleppo sınır sapması dahil
C++ karşılaştırması geçmeden adayları ürün kataloğuna açma.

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
en büyük mutlak farkı 0. Yedi aday isteği species: not available döndürdü.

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
