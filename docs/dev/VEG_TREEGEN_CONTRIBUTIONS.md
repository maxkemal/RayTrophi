# TreeGen Studio katkı takibi

21 Aralık 2026 · samg-coder, açacağımız PR’ları incelemeye açık olduğunu iletti.
Her VEG aşamasında bu listeyi gözden geçir. İlk karşılaştırma tabanı ProcThreeTree
v2.20.0. Katkı hazırlarken güncel upstream sürümünü ve commit kimliğini ayrıca kaydet.

## 25 Aralık · A32–A36 Gerçekçi yaprak (biçim, harita ve üst proje paketi)

Güncel upstream HEAD `39400a2620d0b6c8db4d5d06a0174115b97958e3` (`Release v2.26.0`)
doğrulandı. Üst projede `src/grow.js` zaten `bladeRows` (`closeup` için 3 satır) ve
`src/tree.js` `leafTransmission` + `undersideMix`/`underColour` desteği içeriyor.
Ancak geniş yapraklı orta damar kırılması hâlâ dünya `+Y` ekseninde, kenar dalgası
yok ve 4 atlas karesiyle yaprak köşe rengi yalnızca `leaf -> tips` doğrusu boyunca
değişiyor. İki küçük, bağımsız JS yaması (`scripts/vegetation/treegen_contrib/leaf_realism_01_geometry.patch`,
`leaf_realism_02_color_variation.patch`) ve taslak PR paketi (`leaf_realism.md`)
hazırlandı; ikisi de `39400a26` üzerinde `git apply --check` geçti (sıfır ek üçgen,
sıfır ek RNG çekimi, Megascans/tree_pack varlığı yok). Bu ortamda `node` kurulu
olmadığından `node --test` koşusu beklemede. Dış PR/issue/push yapılmadı; yayın
kullanıcı onayında.

## 23 Aralık · C16 uzak kart ışığı

[ProcThreeTree impostor.js](https://github.com/SamG-Coder/ProcThreeTree/blob/main/src/impostor.js)
(güncel dosya özeti f596a22e) normal haritası ve eğimli bitki yakalama yönlerini zaten
destekliyor. C7 atlasımızın aşağı yönlü Y ekseni ve yatay sekiz görünümü Vulkan
önizlemesine özgü. Üst projede aynı dönüşüm hatasına kanıt yok, aktarım önerilmedi.

## 23 Aralık · C10 ölçülü ağaç profilleri

[ProcThreeTree de7c9338 maps.js](https://github.com/SamG-Coder/ProcThreeTree/blob/de7c93380248a9ffa7a431aa10d6804c95d64558/src/maps.js)
yaprak kalıbını, kenar sapmasını ve damar desenini zaten üretiyor. Yerel PttMaps
damar, leke ve tonu renk, yükseklik ve pürüzlülüğe işliyor. Yeni profiller var olan
height, spread ve leafSize ayarlarını ölçülere göre seçiyor. Taranmış varlıkların
ölçüleri ile Studio profil biçimi projeye özel. Karşılaştırma özgün bir üst proje
hatası göstermedi. Üst projeye yama veya dış yayın yapılmadı.

## 24 Aralık · C19 orman gölgesi

[ProcThreeTree impostor.js](https://github.com/SamG-Coder/ProcThreeTree/blob/main/src/impostor.js)
(f596a22e) bitki görünümlerini ve eğimli atlas yakalamayı zaten destekliyor.
C19 yalnız yerel Vulkan gölge kademelerini, örnek aralıklarını ve matris
önbelleğini değiştiriyor. Aktarılacak bağımsız bir üst proje düzeltmesi yok.

## 23 Aralık · C7 ağaç kartı

[ProcThreeTree de7c9338](https://github.com/SamG-Coder/ProcThreeTree/blob/de7c93380248a9ffa7a431aa10d6804c95d64558/src/impostor.js)
atlasInfo ve tanı görünümlerinde renk, yüzey, derinlik ve normal desteği zaten var.
C7 yerel düz DNA, Vulkan compute, gölge geçişi ve dağıtım önbelleği için hazırlandı.
Üst projeye aktarılabilir bağımsız bir hata bulunmadı, yayın veya yama yok.

## 23 Aralık · C3 arazi bitkilendirme

[ProcThreeTree de7c9338](https://github.com/SamG-Coder/ProcThreeTree/blob/de7c93380248a9ffa7a431aa10d6804c95d64558/docs/scenes/terrain.md)
arazi şekillendirme, çim ve ağaç fırçalarını zaten sunuyor. C3, RayTrophi arazi analiz
alanlarını ve tek geri alma komutuyla kalıcı dağıtım gruplarını bağlıyor. Üretici
davranışı değişmedi. Bağımsız upstream düzeltmesi veya yayın önerisi yok.

## 22 Aralık · Yaşayan Dünya planı

ProcThreeTree uzak HEAD 92e229d5e1c177cd67829a6e06e11d113af7ec29 olarak
yeniden doğrulandı. [Plan](LIVING_WORLD_ROADMAP.md) Studio sahne yönetimi,
Terrain ve habitat bağlantılarını tarif ediyor. Üretici değişmedi, yama yok.
Faz 3 öncesinde mevcut büyüme ve budama davranışlarını aynı tohumla karşılaştır.
Bağımsız bir büyüme iyileştirmesi bulunursa upstream testi ve katkısını değerlendir.

## 22 Aralık · Q1.1 · Eğik açıda yaprak yansıması

Karşılaştırma tabanı 92e229d5e1c177cd67829a6e06e11d113af7ec29. PttMaps damar ve
yüzey yüksekliklerinden normal üretiyor. Bu aşamada harita üreticisi değişmedi.
GGX eğim filtresi, RT ile uyumlu F90 ve Vulkan malzeme varyantı Studio/Player
özgül. TreeGen'e taşınabilecek katkı, ters ışıkta aynı tarifle normal açık/kapalı
ve pürüzlülük karşılaştırması. Three.js ışık modelinde ayrıca ölçülmeli.
PR #71 kapsamı değişmedi, gönderim yapılmadı.

## 22 Aralık · Q1 canlı kabul

HEAD 92e229d5e1c177cd67829a6e06e11d113af7ec29 teyit edildi. SamG-Coder'ın
leafTransmission özelliği önceki incelemede kayıtlı. [Canlı ölçümler](VEG_Q1_TRANSLUCENCY.md)
RayFusion, Vulkan RT ve Player'a özgü. TreeGen için hata veya yeni yama yok.

## 22 Aralık · Q1 uygulaması ve Antigravity 61–66

Güncel HEAD 92e229d5e1c177cd67829a6e06e11d113af7ec29 kontrol edildi.
SamG-Coder'ın src/tree.js içindeki ek yaprak ışığı yaklaşımı korunarak
kaynak tarif değeri değişmeden Studio için ayrı bir difüz paya dönüştürüldü.
Sahne malzemesi, shader seçimi ve RT örnekleme düzeltmeleri RayTrophi'ye
özgü. 63'ün 48 satırı Studio referansıyla doğrulandı. TreeGen'in toplamsal
modeline aynı enerji testini doğrudan uygulama. 61–62 kaynaklı damar alanı
ve 64–66 kaynaklı birleşim, çim ve mip ölçümleri aday olarak değerlendirildi.
Upstream'de karşılığı yeniden üretilmiş yeni hata yok. Şimdilik yeni yama
veya gönderim yok. PR #71 tekrarlanmayacak.

## 22 Aralık · Player kalite kabulü

HEAD 92e229d değişmedi. TreeGen'in leafTransmission davranışı görsel referans.
Player shader seçimi ve GPU ölçüm planı RayTrophi'ye özgü. Bu karar için
ayrı yama yok. Parti 63 ve 66 sonuçlarında taşınabilir testleri değerlendir.

## 22 Aralık · Q1 yaprak ışığı

HEAD 92e229d5e1c177cd67829a6e06e11d113af7ec29. SamG-Coder'ın
[src/tree.js](https://github.com/SamG-Coder/ProcThreeTree/blob/92e229d5e1c177cd67829a6e06e11d113af7ec29/src/tree.js)
kodu leafTransmission ile doğrudan ışık, undersideMix ile arka yüz rengi sağlıyor.
[Q1 incelemesindeki](VEG_Q1_TRANSLUCENCY.md) malzeme aktarımı, anahtar ve
RT örnekleme sorunları RayTrophi'ye ait. Yeni upstream yaması gerekmiyor.
Parti 61–66 ölçümleri geldiğinde genellenebilir testleri ayrıca değerlendir.
PR #71 başı 0ae6744, yeni gönderim yapılmadı.

## 22 Aralık · dal tutamakları ve Parti 58–60 dönüşü

Uzak HEAD 92e229d5e1c177cd67829a6e06e11d113af7ec29. [pruning.js](https://github.com/SamG-Coder/ProcThreeTree/blob/92e229d5e1c177cd67829a6e06e11d113af7ec29/src/pruning.js)
yatay yarı genişlikleri ve yalnız pozitif yüksekliği yumuşak sınırlar.
[space.js](https://github.com/SamG-Coder/ProcThreeTree/blob/92e229d5e1c177cd67829a6e06e11d113af7ec29/editor/branches/space.js)
scaffold için kabuk halkalarını kullanıyor. RayTrophi yerel ofset ve
tutamak dönüşümünü düzeltti. Aynı sorun TreeGen'de yeniden üretilmedi.

58 ihracatı tekrar geçti. California Fan Palm 55 sap ve 53 yelpaze,
grow.js içindeki rankSample < p.density / 1.8 seçimiyle tutarlı.
Kuru etek sayısı tahmin, yaprak sınırları sap ucu ölçümü sayılmaz.
59 ve 60 için yerel checkout dışında [grow.js](https://github.com/SamG-Coder/ProcThreeTree/blob/219c8344d908272f9e490b0a2260435666c71709/src/grow.js)
ve [editor/paint](https://github.com/SamG-Coder/ProcThreeTree/blob/219c8344d908272f9e490b0a2260435666c71709/editor/paint/index.js)
okundu. Normal palmiyede eski beş kökün rastgele sayı tüketimi korunuyor,
odunsu çıkıntılar bastırılıyor. Uprooted yolunda seed + 719 ile 17 ana
ve her biri için 5 yan kök var. Boyama kanalları mevcut. Bu bulgular
yeni bir upstream yaması gerektirmiyor. PR #71 açık taslak, 0ae6744.

## 22 Aralık · palmiye pilotları ve editör zinciri

Uzak HEAD 219c8344d908272f9e490b0a2260435666c71709, v2.22.0.
[SamG-Coder'ın üreticisi](https://github.com/SamG-Coder/ProcThreeTree/blob/219c8344d908272f9e490b0a2260435666c71709/src/grow.js)
yelpaze kıvrımlarını, kuru eteği ve yeni ince kök tabanını içeriyor.
[Editör](https://github.com/SamG-Coder/ProcThreeTree/blob/219c8344d908272f9e490b0a2260435666c71709/editor/app.js)
büyüme, boya ve Undo işlemlerini zaten bağlıyor. src/growth.js içinde
simulateGrowth mevcut. Sabit 3f0e5cf için [altı örnek](VEG_PALM_PILOT.md)
tekrarlandı. Yeni köklerin sayısal karşılaştırması P2 kapsamında açık.
RTP ve sahne revizyonu testi RayTrophi'ye özgü. Bu aşamada doğrulanmış
upstream hatası veya yeni yama yok. P1/P2/E1 kanıtlarını dönüşte değerlendir.
[PR #71](https://github.com/SamG-Coder/ProcThreeTree/pull/71) açık taslak,
baş ucu 0ae6744. Yeniden açılmadı, dışarıya değişiklik gönderilmedi.

## 22 Aralık · Kar ve bitki renk verisi

Ortak malzeme geçişindeki location 12 vPlantTint, RayTrophi Vulkan arayüzü.
TreeGen 2bb8c3a'nın mevsim renk hesabından bağımsız. Nesne ve arazi karı için
nötr renk eklenip test_snow_patch.py ile arayüz denetlendi. Upstream'e
taşınacak bir değişiklik yok.

## 22 Aralık · Yüzey takibi, doğal çit, bordür ve kök rüzgârı

Güncel upstream HEAD 2bb8c3a6348533b3d3d4b739ebeff6338530f264 (2.21.0).
SamG-Coder'ın src/nature/garden.js içindeki landscaping üreticisi ve
src/nature/brush.js içindeki işaretli rng() * 2 - 1 örneklemesi çitin iki
yanını zaten kapsıyor. Tek taraflı üretim hatası doğrulanmadı.

**[PR #71](https://github.com/SamG-Coder/ProcThreeTree/pull/71)** kullanıcı onayıyla
22 Aralık 2026'da maxkemal hesabından taslak olarak açıldı. Commit 0ae6744.
Yeni test ve mevcut nature.test.js birlikte çalıştırıldı, 7/7 geçti.
scripts/vegetation/treegen_contrib/
parti55_hedge_geometry_coverage.patch, gerçek landscaping çağrısında kapalı
çekirdekten bağımsız olarak dört dikey yüzdeki yaprak başlangıçlarını sayar.
Mevcut test/nature.test.js genel sınır ve determinizm kontrolü yapıyor.
Güncel SHA'nın yalıtılmış kopyasında yerel Three.js çözümleyicisiyle node --test,
1/7/42 × balanced/closeup geçti. Math.sign(y) ifadeleri yalnız geçici kopyada
1 yapıldığında seed 1 balanced sayımları [0,182,3,534] oldu ve test reddetti.
Bu onay yalnızca ilk çit testi PR'ını kapsıyor.

TreeGen src/grow.js 2906–2927 rootSite kullandığında rootPin oluşturuyor.
test/root-site.test.js ve test/root-lod.test.js aynı katkıyı zaten kapsıyor.
Studio'nun yüzey kökü sınıflandırması yerel Vulkan rüzgâr kaydına özgü.
check_surface_root_wind.mjs hem 3f0e5cf hem 2bb8c3a üzerinde üç tür × üç
tohumda 126/126 kök ızgarasını yakaladı. 112 tanesi eski yaprak boyut
eşiğinin altındaydı. Bu ölçüm kaynak ızgaraları içindir. Birleştirme, LOD
ve shader hareketinin canlı kabulü ayrı yapılacak. Studio mesh sorgusu ve
yerel karışık bordür paleti için upstream kusuru saptanmadı.

## 22 Aralık · Kılavuz boyunca sarmaşık ve çit

SamG-Coder / TreeGen Studio (MIT) güncel HEAD 2bb8c3a6348533b3d3d4b739ebeff6338530f264
ile yerel 3f0e5cf ayrı incelendi. Güncel src/nature/catalog.js 248 ve 278
Sculpted Box Hedge ve English Ivy kayıtlarını içeriyor. garden.js 355 ve 389
budanmış çit üretimine, canopy.js sarmaşık kenarına zaten sahip. Tür veya yaprak
şekli yeniliği iddia etmiyoruz. Studio sürümü kendi kılavuzunu, sahne sorgusunu ve
yerel reçetesini kullanıyor. Birebir aktarım veya eşdeğerlik ölçümü yapılmadı.

Taşınabilir aday kapalı çitte aynı kesiti paylaşma ve ek kapak üretmeme testi.
Parti 52–54 güncel üreticide eşdeğer hat desteğini ve ölçülebilir bir dikiş hatasını
gösterirse önce upstream JS üreticisinde dört köşeli kapalı yol testi hazırla.
Bugün doğrulanmış bir upstream kusuru yok. Studio IPC testi yerel, dış yama
hazırlanmadı ve iletişim kurulmadı.

Parti 52–54 denetim eki. verify_path_refs.mjs geçti. build_path_refs.mjs
126 ve 175 civarı sarılma ve çit uygunluğunu metin eşleşmesinden çıkarıyor.
Bunlar davranış kanıtı sayılmadı. İkinci revizyon ve gerçek üretici izleri
55–57 kapsamında istendi. Yedi olumlu yol Studio IPC testine bağlandı.

## 22 Aralık · Bahçe seçkisi

SamG-Coder ve ProcThreeTree katkıcılarının MIT lisanslı src/plants/catalog.js,
meadow.js ve tussock.js verileri 3f0e5cf ve güncel uzak HEAD 2bb8c3a arasında
değişmedi. Ortancanın küresel çiçekleri, biberiyenin dar yaprakları ve
çimlerin başak biçimleri için referans alındı. RayTrophi'nin hacimli çiçek
ve püskül örgüleri ile scatter sadeleştirmeleri kendi Part yapısına özgü.

src/nature/catalog.js güncel sürümde de English Lavender adını kullanıyor.
Yerel teslimde Lavender ile rules() varsayılan meşeyi seçmiş. 534 ile
yeniden üretimde üç tohumda da 1.190 organ ve 41.300 üçgen çıktı.
check_garden_delivery.mjs ad ve kimliği eşleştiriyor. Sabit sürümde dokuz
ağaçta phenologyId tanımsız, rules() seasonDay alanını almıyor. Bu teslim
mevsim doğrulaması sağlamıyor. Sorun ölçüm çağrısında. Upstream hata
kanıtı bulunmadığından yama veya dış iletişim yapılmadı.

## 22 Aralık · Özel kökler, Polylepis, leylak ve lavanta

Uzak HEAD 2bb8c3a doğrulandı. SamG-Coder ve ProcThreeTree katkıcıları
(MIT) src/surface-roots.js içinde Mountain Cabbage Tree'yi özel kökler
arasında tutuyor. src/grow.js içindeki quadrijuga ve andean dalları
Polylepis formunu tanımlıyor. 3f0e5cf ile karşılaştırmada güncel grow.js
kesilmiş gövdelerde ek liderleri atlıyor. RayTrophi de kesimde bu yolu
atlıyor. check_selection.mjs sabit sürümdeki 12 geometri ve reçeteyi,
dokuz kökün kesitlerini ve Polylepis yan gövdelerini kontrol etti.

src/plants/bushes.js içindeki Syringa vulgaris yaprak ve panicle tanımı,
src/nature/garden.js içindeki English Lavender yaprakları ve çiçek dizilimi
referans alındı. İki dosya ve surface-roots.js sabit sürümle aynı. Yerel
geometri, renk atlası ve seyreltilmiş scatter modeli RayTrophi'ye özgü.
Upstream bu özellikleri zaten sunuyor. Kanıtlanan farklar yerel uyarlamada,
dolayısıyla upstream yaması veya dış iletişim yok.

## 22 Aralık · Canlı katalog, kabuk şeritleri ve seçki

Uzak HEAD 2bb8c3a yeniden kontrol edildi. SamG-Coder ve katkıcılarının
MIT lisanslı src/peeling.js dosyası 3f0e5cf ile aynı. src/designer.js
peeling kümesi ve şerit boyutları yerel uyarlamaya temel oldu. Canlı
--peeling testi paper dışındaki üç ailede eksik davranışı gösterdi.
26 türün 78 sayım farkını açıklıyor. Seçki tercihi ve yaklaşık çalı/çiçek
modelleri RayTrophi kapsamı. Upstream hata kanıtı, yama veya dış temas yok.

## 22 Aralık · Parti 46–48 ve altı Avustralya ağacı

Uzak HEAD 2bb8c3a olarak doğrulandı. SamG-Coder ve katkıcılarının MIT
lisanslı src/plants/australian-trees.js ve src/leaf-design.js dosyaları
3f0e5cf ile aynı. src/grow.js değişmiş, bu nedenle karşılaştırma sabit
sürümle sınırlı. Dipten çatallanma, seyrek taç ve Banksia konturu mevcut
upstream çözümlerinden uyarlandı. check_bark30.mjs --ag48 altı türde
18 reçete/geometri ve 18 kabuk haritasını doğruladı. adultLength kullanan
on adayın hazır sayılması yerel sınıflandırma eksiği. Upstream hatası
gösterilmedi, yama veya harici iletişim yok.

## 22 Aralık · Parti 34–45 teslimi ve kaynak entegrasyonu

SamG-Coder ve ProcThreeTree katkıcıları (MIT) bitki kataloğunu, tür
etiketlerini ve ayrı üretim yollarını sağlıyor. Güncel 2bb8c3a sürümünde
src/plants/catalog.js içinde Blue Fescue ve Festuca glauca eşleşmesi mevcut.
Sabit 3f0e5cf üzerinde check_bark30.mjs --ag44 ile 34 türün 102 reçetesi,
yaprak sayısı ve iki geometri kanalının sayıları ve sınırları tekrarlandı.
88 yaklaşık eşleme yerel üreticilere özgü. Yedi özel yaprak engeli ve
Parti 43 eksik tohum izleri yerel kapsamda. Upstream kusuru kanıtlanmadı.
Bu aşamada upstream yaması veya harici temas yok.

## 22 Aralık · Parti 34–45 kapsam denetimi

Uzak HEAD 2bb8c3a yeniden kontrol edildi. SamG-Coder ve katkıcılarının
src/catalog.js dosyası sabit 3f0e5cf ile aynı. Tür belirlemede src/plants
ve src/nature kaynaklarını zaten birleştiriyor. Sabit katalogda 1.758
benzersiz ID ve ad var. Yalnız plantKind üzerinden sınıflandırma yapılırsa
265 kayıt yanlışlıkla ağaç sayılabiliyor. Bu yerel tarama riski nedeniyle
planlayıcı speciesCatalog.kind ve isTree kullanıyor. Daisy ve Lady Fern
çakışmaları yerel önayar adlarıyla ilgili. Upstream hata kanıtı yok.
Yeni sürümde src/nature/catalog.js ve bazı ülke verileri değiştiğinden
teslimler sabit kaynağa bağlı. Yama, dış yayın veya iletişim yapılmadı.

## 22 Aralık · Blackwood ve Parti 30 kabukları

Uzak HEAD `2bb8c3a6348533b3d3d4b739ebeff6338530f264` yeniden kontrol edildi.
SamG-Coder ve katkıcılar, MIT. [Australian crowns ve scaffold](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src/plants/australian-trees.js#L506)
ile [kabuk desenleri](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src/bark-patterns.js)
3f0e5cf ile aynı. Güncel grow.js kesim halinde özel tacı kapatıyor.
Yerel dense uyarlaması bunu koruyor. Gövde kabartmasının seçimi designer.js
coarse kümesinden, harita işlemleri sabit sürümdeki bark.js'den alındı.

Önceki tarama grow.js içinde tür adını aradığı için ithal edilen taçları
kaçırmıştı. recipe_table.mjs artık australianCrowns tablosunu kontrol ediyor.
Yerel check_bark30.mjs ile 183 tarif ve geometri özeti, 183 doku özeti
yeniden üretildi. Yeni Studio sonuçları henüz ölçülmedi. Fark yerel portta.
Upstream kusuru doğrulanmadığı için yama, yayın veya dış iletişim yok.

## 22 Aralık · Canlı boyama ve Blackwood

Uzak HEAD yeniden doğrulandı, 2bb8c3a. SamG-Coder ve katkıcılarının
[Avustralya ağaç tablosu](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src/plants/australian-trees.js)
Blackwood için dense kullanıyor. Hem güncel hem sabit sürümde
grow.js bu tabloyu okuyor. Üç tohumda yerel geometri farkı var.
Eksik özel taç ve tarama kuralı RayTrophi tarafında. Katmanların IPC
testi de yerel Mesh Paint davranışını doğruladı. Upstream'de tekrarlanan
hata saptanmadı. Yama veya dış iletişim yok.

## 22 Aralık · Katmanlı yüzey boyama ve Parti 29–33

Uzak HEAD `git ls-remote` ile tekrar doğrulandı, 2bb8c3a6348533b3d3d4b739ebeff6338530f264.
SamG-Coder ve katkıcılar, MIT. [paint/index.js](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/editor/paint/index.js)
katman adı, kopyalama, silme ve karışımı zaten sunuyor.
[projection.js](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/editor/paint/projection.js#L108)
derinlik ve rüzgâr öncesi konum üzerinden projeksiyon uyguluyor.
Bizde CPU önizlemesinin görünür örneği UV'ye çevrilir. Mesh Paint
PaintLayerStack renkleri 128 satırlık parçalarla birleştirir.
Bu çözüm paylaşılmış UV'yi ayırmaz. Upstream için iyileştirme iddiası yok.
Yerel test `scripts/test/test_vegetation_surface_paint.py` katman sırası,
görünmezlik ve yüzey tutarlılığını sınar. WebGL'de eşdeğer bir kusur
gözlenmediğinden upstream testi veya yaması hazırlanmadı.

Parti 29–33 sabit 3f0e5cf referanslarında 476 tür, 1.428 ad/tohum çifti.
24 + 6 yeni tür yerel üretici ve kayıt tablosuna eklendi. Diğerleri
için gereken kabuk, özel büyüme, yaprak ve organ desteği yerel iş.
Upstream'e yayın veya dış iletişim yapılmadı.

## 22 Aralık · Editör ve Parti 23–28

Uzak HEAD tekrar kontrol edildi, [2bb8c3a](https://github.com/SamG-Coder/ProcThreeTree/tree/2bb8c3a6348533b3d3d4b739ebeff6338530f264).
TreeGen Studio, SamG-Coder ve katkıcılar, MIT.

- Katalog. editor/library-filters.js 72–103 favorileri, library.js 282–296
  görünüm ve sıralamayı zaten saklıyor. SDL tercih dosyası ve ImGui boyut
  tutamağı yerel. Tarayıcı tarafında tekrarlanmış bir sorun bulunmadı.
- Yeniden sürgün. src/grow.js 202–208 ve 1916–1943 kaynak alındı.
  designer.js 88–89 ve rules.js 2434 sınır ve varsayılanları belirliyor.
  Canlı kabulden sonra sabit tohumlu kesim testleri değerlendirilebilir.
  Şimdilik IPC testleri yerel ve upstream düzeltmesi gerektiren kanıt yok.
- Boyama. editor/paint/{index,projection,wrap}.js katman ve projeksiyonu
  zaten destekliyor. Bizim tarifteki 2B izler ve Mesh Paint ortak fırça
  hesabı yerel uyarlama. Upstream'e taşınacak yeni özellik saptanmadı.
- A/B. editor/app.js 800 ve 863–865 üretim ve önbellek bilgisini zaten
  ayırıyor. SDL kuyruk ve bekleme ölçümü bu uygulamaya özgü.
- Parti 23–28. Sabit 3f0e5cf verilerinde 133 türün 399 ad/tohum
  eşleşmesi doğrulandı. Sekiz türün kataloğa alınması yerel kapsama işi.

Bu turda upstream yaması, yayın veya dış iletişim yok.

22 Aralık · Katalog ve üç destek köklü tür. Uzak HEAD 2bb8c3a
editor/library.js ve editor/library-filters.js etiketleri, aramayı ve
boy bilgisini zaten kullanıyor. Katalog verisi ve destek köklü ağaç
referansları sabit 3f0e5cf sürümünden, SamG-Coder ve katkıcılar, MIT.
97 kayıt ve dokuz tarif/geometri çifti doğrulandı. Yeni arama sözleşmesi
RayTrophi IPC ve Python bağlarına özgü. Upstream hatası saptanmadı.
Yama veya dış temas yok.

22 Aralık · Tek bitkide rüzgâr. Uzak HEAD 2bb8c3a kontrol edildi.
TreeGen editor/app.js 2796–2802 doğrudan ağacı veya ormanı güncelliyor.
editor/grass.js 217–222 çimi aynı önizleme içinde hareket ettiriyor.
Bu iş akışında öncelik TreeGen'e ait. Yerel değişiklik Vulkan rüzgâr
tablosu, RTP ve Studio geçmişine özgü. Yeni nesne oluşmadığını ve kameranın
sabit kaldığını denetleyen IPC testi eklendi. Upstream hatası saptanmadı,
yama veya dış temas yok.

22 Aralık · Sabit kamera ve rüzgâr. Uzak HEAD 2bb8c3a doğrulandı.
TreeGen editor/app.js 2796–2802 ağacı veya ormanı doğrudan güncelliyor,
gölgeleri ve görüntüyü yeniden çizdiriyor. Studio'da kamera sabitken
beş örnek de 3456. karede kaldı. Düzeltme yerel Vulkan kare önbelleğine
özgü. TreeGen'de bu davranış zaten var, yama veya temas gerekmiyor.

22 Aralık · Canlı RoadValley ve ladin. Uzak HEAD 2bb8c3a tekrar kontrol
edildi. 3f0e5cf ile impostor.js ve phenology.js aynı. Yerel Vulkan kartı
2600 m'de 350° ışıkta LOD2'ye göre 22 yerine 35 piksel örttü.
TreeGen'in normal atlaslı çiziminde aynı hata gösterilmedi. Arka planı
çıkaran sabit mesafe testi ileride taşınabilir. Şimdilik upstream yama
veya temas yok.

22 Aralık · Studio atmosferi. Uzak HEAD 2bb8c3a tekrar doğrulandı.
`src/phenology.js` v2.20.0 ile aynı. TreeGen'in seasonWeather fonksiyonu
don ve yılbaşını aşan kar örtüsünü zaten hesaplıyor. Studio'daki isteğe
bağlı gün uygulaması bu iki eğriyi kaynak ve MIT atfıyla kullandı.
Sıcaklık aralığı yerel sanat ayarıdır. Player yağış, erime ve nesne karı
entegrasyonu motora özgü. TreeGen'de doğrulanmış bir kusur bulunmadı.
Yama, dış temas veya yayın yok.

22 Aralık · Uzak kart, mevsim ve rüzgâr. Git uzak HEAD yeniden doğrulandı
(`2bb8c3a6348533b3d3d4b739ebeff6338530f264`). `3f0e5cf` ile karşılaştırmada
`src/impostor.js` ve `src/phenology.js` aynı. TreeGen zaten normal atlası,
ışıklandırma ve tür takvimlerini sağlıyor. `src/leaf-wind.js` son değişikliği
bambu çapraz kart çiftlerini aynı faza bağlıyor. Studio'nun düz uzak kart
parlaması kendi Vulkan GGX ve ortam yoluna özgü. GPU önizleme saati ve
WeatherSurfaceField bağlantısı da Studio altyapısına ait. Yerel takvim çıkarıcı
Michigan, UK ve Czechia satırlarını taradı. Birebir eşleşme American Beech.
Diğer türlerin yaklaşık zamanları için doğrulanmış takvim verisi yok.
TreeGen tarafında tekrarlanmış hata saptanmadığından yama hazırlanmadı.
Dış temas ve yayın yapılmadı.

22 Aralık · Canlı kabul. HEAD 2bb8c3a yeniden kontrol edildi. v2.20.0
ile impostor.js, growth.js ve growth-settings.js aynı. Üç yaş ve ortam
örneği ile hacim sınırları geçti. [grow.js](https://github.com/SamG-Coder/ProcThreeTree/blob/3f0e5cf63ac037567bad71b8d886efa21f92c377/src/grow.js#L2113)
genel taç ve meşe erişimini zaten ayırıyor. Yerel portta Lombardy'ye
meşe formülü uygulanmış. Referans üzerinde bellekte sadece bu ayrımı
değiştirince Studio'daki üç sapma da yeniden üretildi. Düzeltme yerel.
Nishita altında kart kontrast kaybı Vulkan görüntü yolunda ölçüldü.
TreeGen'de karşılığı gösterilemedi. Upstream yaması veya iletişim yok.

22 Aralık · [Güncel upstream](https://github.com/SamG-Coder/ProcThreeTree/tree/2bb8c3a6348533b3d3d4b739ebeff6338530f264)
ile v2.20.0 (`3f0e5cf`) denetlendi. Aşağıdaki çalışmalar yerel port ve
entegrasyondur. Dış yayın veya iletişim yapılmadı.

- Parti 20 ve 21. Antigravity'nin 10 + 11 türü için 63 referans
  reçete ve geometri özeti kontrol edildi. Loblu, baklava biçimli ve
  sivri yapraklar ile Camphor Tree'nin kavisli damarları upstream
  leaf-design.js ve maps.js içinde zaten var. maps.js güncel sürümde
  değişmiş olduğundan tür paritesinde sabit v2.20.0 esas alındı.
  Lombardy'nin genel oval yolunu yerel tablo üreticisi reddediyordu.
  Sorun yerel doğrulayıcıdaydı. Upstream yaması gerekmiyor.
- Hacim budama. Güncel [pruning.js](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src/pruning.js)
  son beşte biri yumuşatıyor ve normalleri yeniden hesaplıyor. Biz
  bölünmüş normalleri ters transpozla taşıyoruz. Gelecek katkı adayı
  olarak aynı yöntemi upstream'in keskin kenar ve yaprak örneklerinde
  karşılaştır. Ölçülmüş kalite veya süre avantajı yokken yama önermiyoruz.
- Editör karşılaştırması. [Kabul listesi](VEG_EDITOR_PARITY.md) yerel
  iş akışlarını inceliyor. TreeGen kaynaklı tekrar üretilebilir bir
  kusur saptanmadı.
- Büyüme. growth.js ve growth-settings.js iki sürümde aynı. Tür tepkileri,
  dört mevsim, su dengesi ve yaş eğrileri TreeGen'e ait. Referansta
  Silver Birch seed 1 için 3 ve 35 yıl boyları 1,71664 ve 10,65367 m.
  Yerel yıllık grafik, düz tarif ve IPC testleri RayTrophi'ye özgü.
  C++ ile sayısal karşılaştırma yeni derlemeyi bekliyor.

21 Aralık · Parti 19 canlı testinde 87 tür ve 21 huş karşılaştırması geçti.
Güncel [impostor.js](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src/impostor.js)
ve v2.20.0 aynı Git nesnesini kullanıyor (`f596a22e`). ProcThreeTree zaten
çok yönlü atlası ve yüzey/derinlik yakalamayı sağlıyor. Bizdeki 2500 m
ölçümünde 41 pikselden sıfıra düşüş, Vulkan tarafında paketli kimliğin
yeniden yüklenmesi araştırılırken yakalandı. Bu bit düzeni ve IPC testi
RayTrophi'ye özgü. Upstream hatası gösterilemedi, yama veya iletişim yok.

21 Aralık · Parti 19, yedi huş. v2.20.0 (3f0e5cf) ile güncel
[2bb8c3a](https://github.com/SamG-Coder/ProcThreeTree/tree/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src)
karşılaştırıldı. peeling.js, surface-roots.js, leaf-design.js ve
bark-patterns.js aynı. grow.js yeni kesim seçeneğinde ek gövdeleri
atlıyor. Normal huşlar için üç gövde, sarkık sürgünler, kıvrılan kabuk
şeritleri ve türe özel yaprak kenarları upstream'de mevcut. İlk yerel
farklar kök renginde 0,23 yerine 0,82 katsayısı ve üç yaprak çizimi
uygulanınca giderildi. Yedi türün üçer tohumunda referans tamponlarının
378 SHA-256 değeri doğrulandı. Yeni upstream hatası saptanmadı.
Erman’s adının C++ kaynak kodlaması yerel bir uyumluluk konusu.

21 Aralık · Gerçek scatter geçişi. NEXT_BUILD_CHECKS.md ölçümünde
West Himalayan Spruce LOD2'den uzak karta geçince 79 pikselden sıfıra
düştü. RayTrophi Vulkan yolu iki üçgen sayıyor. Upstream impostor.js
sekiz yönlü atlas ve mip zincirlerini zaten üretiyor. WebGL tarafında
eşdeğer görüntü kaybı gösterilmedi. Sorunu yerelde izliyoruz. Silver
Birch ve paper kabuğu upstream'de mevcut, bu aktarım katkı adayı değil.

21 Aralık · Canlı kart kontrolü. 3f0e5cf ve 2bb8c3a sürümlerinde
impostor.js aynı. Upstream sekiz yönlü yakalama ve önceden alfa ile
çarpılmış mip zincirlerini zaten sunuyor. Studio IPC'de ilk üç ağaç ve
Parti 16–18 için seed 1, sekiz yön, mip 0–5, alfa ≥128 ile 816 kart
ölçüldü. Boş kart yok. Mip 0'a dönünce 17 atlasın PNG baytları eşleşti.
En yüksek yön bazlı kapsam farkı Oriental Spruce'ta 2,69 yüzde puanı.
5×5 kartta bir piksel 4 puan. Bu yerel CPU ölçümü upstream WebGL veya
Player geçişi hakkında hata kanıtı sunmuyor. Yama önerilmedi.

21 Aralık · Parti 16–18. Yerel v2.20.0 (3f0e5cf) ile
[güncel HEAD](https://github.com/SamG-Coder/ProcThreeTree/tree/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src)
kaynakları karşılaştırıldı. Ladin sürgünleri, kabuk desenleri, shoot-layout.js,
woodlands.js ve broadleaves.js değişmemiş. İğne sıklığı ve çatallanması
spruce.js içinde, türe öncelik veren pul deseni bark-patterns.js 401–424
içinde zaten var. Dört yeni türün destek köklerini grow.js, yaprakçık
saplarını foliage.js zaten işliyor. Güncel sürümde Balanites için iki
yaprakçık desteği, budama ve dal kartı ayarları da mevcut. Bunları yeni
katkı olarak önermiyoruz. 42 örneğin gövde ve yaprak geometrisi v2.20.0
ile eşleşti. Bu çalışma yerel katalog genişletmesi. Upstream hatası veya
ayrı bir iyileştirme kanıtı bulunmadığından yama hazırlanmadı.

21 Aralık · Parti 15, bileşik yapraklar. ProcThreeTree v2.20.0 (3f0e5cf)
grow.js 557–561 ve foliage.js 428–545 ile woodlandCrowns verisi incelendi.
Crabwood'un tabanında yedi destek kökünün gövdeye karışması upstream'de
mevcut. Yerel profil üreticisi buttress alanını artık koruyor. Altı tür ve
üçer tohumda bağımsız karşılaştırma geçti. TreeGen tarafında düzeltilmesi
gereken bir sapma bulunmadı.

21 Aralık · Sitka ve White Spruce. ProcThreeTree v2.20.0 (3f0e5cf) spruce.js,
shoot-layout.js, grow.js ve bark-patterns.js incelendi. Bağımsız dal katmanı
dizisi, iğnelerin spiral yerleşimi ve yerel ladin kabuğu upstream'de mevcut.
İlk altı gövde sapması yanlış yerel desen seçiminden kaynaklandı. Doğru
desenle 6/6 geçti. Upstream kodunda hata görülmedi, yama gerekmiyor.

21 Aralık · Bileşik yapraklar. ProcThreeTree v2.20.0 (3f0e5cf) foliage.js
394–402, 428–545 ve maps.js 874–904 incelendi. Standart yaprakçıklar,
orta eksen, ikinci sıra ve yaprakçık sapı upstream'de mevcut. Yerel port bu
düzeni ve mevcut reçete alanlarını kullanıyor. Tek çift, uç yaprak değişimi,
ikinci sıra ve Neem kenarı karşılaştırmaları yerel C++ eşleme testleri.
Upstream'de bağımsız bir hata saptanmadı, gönderilecek yama yok.

21 Aralık · Ara LOD ve oval türler. ProcThreeTree v2.20.0 (3f0e5cf)
designer.js coarse, grow.js 245 ve 2305, bark.js, bark-patterns.js,
maps.js ve leaf-design.js incelendi. Pürüzsüz kabukta geometrik kabartmayı
atlama, türe göre oluklar ve yaprak kenarları upstream'de zaten var.
Farklar yerel portta düzeltildi. Cd aktarımı ve renk değişiminde önbellek
yenileme RayTrophi'nin Vulkan scatter ve QEM düzenine özgü. Bu aşamada
TreeGen'e gönderilecek bağımsız bir düzeltme belirlenmedi.

21 Aralık · 3f0e5cf grow.js, maps.js ve plants/broadleaves.js karşılaştırıldı.
Sweet Chestnut taç çarpanları ve Pin Oak katmanları referansta mevcut.
Sekiz tür × üç seed dahil yerel GLB karşılaştırması 48/48 geçti. Yaprak
varyasyonu referanstaki köşe rengi yaklaşımını koruyor. Cd taşıma eksikliği
RayTrophi Vulkan girişine özgü. Yeni upstream yaması önerilmedi.

21 Aralık · ProcThreeTree 3f0e5cf src/bark-patterns.js, Aleppo Pine için
genel plate yerine türe özgü çatlak ölçülerini zaten kullanıyor. PttBark.cpp
bu davranışı uygulayınca üç seed için kabuk geometri ve doku farkları
giderildi. Bağımsız C++ GLB doğrulaması 24/24 geçti. Upstream yaması yok.

21 Aralık · Yedi çamın 21 koşusunda v2.20.0 ile ortak tampon özetleri
eşleşti. İzlemede eklenen bark.tintBeforeShade, bark.lodGrids, bark.rigLinks
yalnızca yerel ölçüm alanları. Üst projeye düzeltme gerektiren fark yok.

21 Aralık · Release IPC karşılaştırmasında üç etkin ağaç × üç seed için
v2.20.0 sayıları ve sınırları eşleşti. 128 bitkinin rüzgâr anahtarı yerel
geometri yenilemesiyle doğrulandı. Yeni upstream kusuru saptanmadı.

21 Aralık · Parti 11 ve kart ışığı. Yerel 3f0e5cf sürümünde grow.js zaten
forkStart için eksik değeri sıfırdan ayırıyor. foliageProfile iğne sayılarını
türden alıyor. 21 referans tekrarında geometri özetleri eşleşti. impostor.js
çift taraflı gölge ve ayrı castShadow/receiveShadow sunuyor. Yerel Vulkan
kartındaki çapraz gölge upstream'de gösterilmedi. Sekiz ana ve sekiz ara
açıdaki gölge karşılaştırması taşınabilir bir test fikri. Yama önerilmedi.

21 Aralık canlı test · Kapalı başlayan scatter grubunda GPU iskeletinin
açılışta üretilmemesi RayTrophi geometri yenilemesine özgü. v2.20.0
bindImpostorWind ile aynı hata gösterilmedi. Yerel test eklendi, yama yok.

21 Aralık · Solid/Matcap kart seçimi RayTrophi raster_cull geçişlerine,
arazi açılışı Player RTP kayıtlarına özgü. v2.20.0 yönlü kart karşılaştırması
aşağıda. Yeni bir TreeGen sorunu doğrulanmadı, yama önerilmiyor.

21 Aralık Draw · v2.20.0 kökenli PttGrow ve PttStroke merkez bağlantısını
ve eğri örneklemesini koruyor. Yakın kabuk seçimi yerel ImGui eksen
seçiminden kaynaklandı. Güncel TreeGen seçicisinde aynı sorun doğrulanmadı.
Karşılıklı kamera ve çakışan dallar için test fikri saklandı. Yama yok.

21 Aralık galeri · VEG_HANDOFF içindeki v2.20.0 index.html incelemesi ve
yol haritası §9a, Asset library düzenini TreeGen'e atfediyor. Güncel kaynak
bu turda erişilemedi. SDL doku ömrü ve ImGui kaydırma alanı Studio'ya özgü.
Ortak bir eksik doğrulanmadığından upstream yaması önerilmiyor.

21 Aralık canlı kabul · PlantSelection.h ve dış IPC test koruması RayTrophi
sahne seçimine ve taslak geçmişine özgü. TreeGen için yama önerilmiyor.
Sekiz açılı siluet ölçümü Sword Fern scatter sürümünde 0,65 ortalama IoU
verdi. Bu yerel katalog ve sadeleştirme bulgusunu upstream hatası sayma.

| Konu | Yerel kanıt | Sonraki adım |
|---|---|---|
| Mip referans kontrolü | [Parti 10](VEG_MIP_ALPHA_LOSS_BATCH.md) altı tür, üç seed, sekiz yön ve yedi boyutta 1.008 örnek içeriyor. Kayıtlı ortalamalar ve eşik sıralaması doğrulandı. 12 pikselde en büyük %24,8716 kayıp Aleppo Pine seed 42, 315°, kesim 0,50. | Bu CPU referansının kesimi ve kadrajı upstream WebGL2 çiziminden farklı. Üst projede hata kanıtı sayılmadı. Önce gerçek atlasla karşılaştırılmalı. |
| Kart geçişi ve GPU yayı | ProcThreeTree v2.20.0 src/shaders.js 337–343 ringId ile iki komşuyu zaten ağırlıklandırıyor. src/tree.js 98–101 bindImpostorWind ile renk ve derinlik malzemelerine rüzgâr bağlıyor. | Yerel GPU yay kaydı, 10 bit geçiş ve alfa deseni Vulkan'a özgü. Karşılaştırmalı siluet ve hareket ölçümü olmadan üst projeye yama önerilmedi. |
| Kamera yönüne göre kart | [Parti 9](VEG_IMPOSTOR_FRAMING_REF_BATCH.md) ProcThreeTree v2.20.0 bakeImpostor ve mevcut sekiz görüş yaklaşımını belgeliyor. RayTrophi CPU'da ışık eklemeden yakalıyor, Vulkan yerel kamera yönünü hesaplıyor. | Ortak malzeme, RTP bağlama ve vertex işareti yerel. Üst projede hata kanıtı yok. Kenar renk doldurmayı ancak karşılaştırmalı mip ölçümünden sonra katkı olarak değerlendir. |
| Kart mip seviyeleri ve LOD sınırları | [Parti 9](VEG_IMPOSTOR_FRAMING_REF_BATCH.md), ProcThreeTree v2.20.0 (3f0e5cf) için taban seviyesinde 0,43 ve 0,50 kesimlerinin aynı kapsamı verdiğini kaydetti. Mevcut WebGL2 yakalaması ile yerel CPU filtresi farklıdır. | Parti 10 ile mip kaybını karşılaştır. Üst projede eşdeğer hata doğrulanmadan yama önerilmedi. Kaynak anahtarıyla kutu araması ve özel eşikler yerel Vulkan akışına ait. |
| Uzak proxy ve atlas | ProcThreeTree v2.20.0 src/impostor.js zaten sekiz yönlü yakalama, küresel kadraj ve dolgu sunuyor. [Parti 9](VEG_IMPOSTOR_FRAMING_REF_BATCH.md) WebGL2 yerine CPU ile kadraj ve alfa referanslarını çıkardı. | Profil şeritleri için malzeme bazlı UV ayrımı RayTrophi'ye özgü. Yerel kartlar 160 px ve farklı kadraj kullanıyor. Eşdeğer hata gösterilmediği için upstream yaması yok. |
| Scatter LOD ve renk | v2.20.0 src/lod.js zaten createMeshLOD, planTreeLODs ve histerezisli selectTreeLOD sunar. Antigravity Parti 8, 12 tür için üç seed ve üç profil kaydetti. | Kaynak özeti paylaşımı .rtlod dosyalarına, renk atlası RayTrophi raster girişine özgü. Ortak upstream hata gösterilmedi. Aynı projeksiyon ve alfa eşiğiyle ölçüm bekliyor. |
| Reçete kurtarma | ProcThreeTree v2.20.0 değişiklik günlüğünde kayıtlı reçeteler ve eski reçete uyumu mevcut. Yerel scripts/test/test_vegetation_repair.py GLB kaybı, yedekten tam dönüş ve çakışmaları sınar. | SDL kullanıcı dizini, yerel dört dosya ve IPC RayTrophi'ye özgü. Upstream'de tekrarlanmış bir veri kaybı gösterilmediği için yama yok. |
| Impostor önizlemesi | Yerel CPU önizlemesi alfa çözümlerken yalnız derinliği yazılmış örnekleri okur. Gökyüzü doldurma adımı kartlarda atlandı. | Bu raster yolu upstream createMeshLOD ile ortak değil. Ölçüm yapılmadan performans kazanımı ileri sürülmüyor. |
| VEG7b geçici dal kaybı | 12 → 2 → 12 turunda kesim bekledi, eski bağlantı döndü, yeni dal kaldı. scripts/test/test_vegetation_branches.py | En yakın üst dala bağlama zaten referanstan geliyor. Yalnız bekleyen kesim ve geri yükleme davranışında fark varsa upstream regresyon örneği hazırla. |
| Edit kontrol noktaları | v2.20.0 src/branch-sketch.js zaten 32 örnek sınırı ve yakın ardışık örnek temizliği uyguluyor. Yerel tests/vegetation_branch_overlay_test.cpp, kiriş sapmasına göre en çok 9 tutamak ve tam görünümü kapsıyor. | Yerel upstream paketinde Studio tutamak katmanı doğrulanamadı. Veri temizliğini tekrarlayan bir yama gönderme. Görünüm katmanında fark doğrulanırsa 32 örnekli köşe testini taşı. |
| Parti 1–4 | v2.20.0 src/plants/catalog.js içinde woodyShrubs, meadowGrasses, countryFlowers ve fernCover zaten var. Yerel 14 önayar Antigravity üreticilerinden geliyor. | Panel, RTP ve IPC uyarlaması RayTrophi'ye özgü. Ortak bir katalog hatası tespit edilmedi. |
| Detay ölçümü | src/lod.js createMeshLOD mevcut ağacın ızgaralarını kullanıyor. Yerel üreticiler Low/High seçiyor. test_vegetation_catalog.py geometri baytı, üçgen, süre ve yönlü PNG denetimi içeriyor. | Eşdeğer tür ve siluet ölçümü olmadan hız veya üstünlük iddiası yok. Upstream yama hazırlanmadı. |
| Mesh, LOD ve impostor | Henüz ortak ölçüm yok. | Aynı tür, seed ve kaliteyle süre, üçgen sayısı, bellek ve siluet hatası kaydet. |
| Botanik üretim | Henüz doğrulanmış fark yok. | Antigravity içeriklerinden bağımsız, tekrar üretilebilir bir büyüme iyileştirmesi bulunca değerlendir. |

Kanıt varsa en küçük tekrar örneğini, önce/sonra sonucunu ve upstream dilinde
testi hazırla. Kaynak, lisans ve atıfları koru. RayTrophi’ye özgü altyapıyı ayır.
Durumu ve gerekçeyi kaydet. Kullanıcı onayıyla yayımla, PR bağlantısını ve
geri bildirimleri burada izle. Henüz PR gönderilmedi.
