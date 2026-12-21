# RayTrophi — Native Vegetation Studio
## Uzun vadeli mimari, entegrasyon sözleşmesi ve uygulama yol haritası

> **Durum** · x64 Release üzerinde 3 referans ağaç ve 14 yerel tür, varyant RTP ve 128 örnekli dağıtım doğrulandı. Katalog galerisi ve taslak koruması artımlı derleme bekliyor. Uzak kart geçişi ve rüzgâr için görsel kabul açık. [TreeGen katkı takibi](VEG_TREEGEN_CONTRIBUTIONS.md) ve [devir notları](VEG_HANDOFF.md).

**VEG5 görünüm hedefi** · Antigravity ile çiçeklerin taç yaprağı, merkezi ve sapını, çimlerin dip ve uç tonlarını ayrı değerlendirin. Mevsime bağlı ton değişimi, yaprak dokusu ve form çeşitliliğini yakında ve scatter uzaklığında karşılaştırın. Tek renkli geçici görünümler bu fazda nihai kabul sayılmamalı.

20 Aralık 2026 | Çekirdek, UI ve dağıtım Codex sorumluluğunda | [Antigravity içerik görevleri](VEG_ANTIGRAVITY_PROMPTS.md)

## 1. Ana karar
Vegetation Studio'nun temel düzenleme birimi sahnede seçilebilen parametrik bitki nesnesidir. TreeGen ilk jeneratördür. Kullanıcı kütüphaneye kaydetmeden ve GLB üretmeden ağacı sahneye ekleyebilir, düzenleyebilir ve foliage/scatter kaynağı yapabilir. Proje kaydı tarifi RTP içinde korur. Kütüphaneye yayımlama ve GLB dışa aktarımı isteğe bağlıdır. Bu hedefin uygulama sırası §6a'dadır.

## 1a. Asıl hedef: referansın ötesi (kullanıcı kararı, 2026-12-20)

ProcThreeTree portu **referans yapıdır**: doğruluğun ölçüldüğü taban çizgisi, ulaşılacak tavan değil. Hedef, onun üstüne **daha doğal** bitki sistemleri kurmak ve C++ paralel işlem ile uygun alanlarda GPU compute kullanarak **çok daha hızlı** üretmektir. Hız kazancı henüz ölçülmedi.

**İki üretim profili** (reçetede sürümlü alan):

| Profil | Amaç | Rastgelelik ve sıra | Kapı |
|---|---|---|---|
| `reference` | Upstream'i birebir yeniden üretmek | Upstream akışları ve tüketim sırası, seri | §10 paritesi |
| `native` | Daha doğal büyüme, paralel/GPU | Dal başına akış: `hash(seed, kararlı dal kimliği)`; iş sırasından bağımsız | Aynı seed aynı sonuç (thread sayısından bağımsız), görsel kabul, süre ölçümü |

`reference` profili paralellik uğruna değiştirilmez; yeni fikirler `native` profiline girer.

**Daha doğal sistem adayları** (her biri ayrı ölçüm ve görsel onayla): ışık rekabeti ve kendi gölgesine tepki, alan paylaşımı (space colonization), apikal baskınlık, yerçekimi ve hakim rüzgârla şekillenme, yaş ve budama geçmişi, komşu bitki ve arazi koşullarına tepki (mevcut named field'lardan).

**Hızlandırma sırası:** önce tek thread süre ölçümü, sonra CPU job paralelliği, sonra GPU compute.

| İş | Aday yol |
|---|---|
| Bağımsız dallar, tür ve varyant toplu üretimi | CPU job sistemi |
| Kabuk/yaprak doku üretimi, gürültü ve kabartma | GPU compute (Vulkan) |
| Tüp halkası köşe açılımı, yaprak/kart dönüşümleri, vertex AO | GPU compute |
| Büyüme topolojisi (sıralı kararlar) | CPU; alan sorguları gerekirse GPU |

Her GPU yolunun CPU karşılığı ve tolerans testi bulunur. Bunun için VEG1'den itibaren topoloji ile mesh açılımı ayrı aşamalardır ve tamponlar düz SoA tutulur.

## 1b. Ajan-öncelikli sözleşme (kullanıcı kararı, 2026-12-20)

Vegetation Studio yalnız insanın viewport'tan kullandığı bir editör değildir. İnsan (UI) ve ajan (IPC/Python) **aynı native üretim çekirdeğinin eşit yetenekli istemcileridir**; ajana ayrı bir üretim yolu kurulmaz, UI'da kalan yetenek olmaz (CLAUDE.md kural 1). Ajanlar mevcut Terrain, Biome, Foliage/Scatter ve Asset Library üzerinden ortam kurar, sonucu okur ve iteratif iyileştirir.

**Mevcut altyapı kullanılır:** undo `SceneCommand`/`SceneHistory` ve `rtapi::runAtomicBatch` (AI turunu geri alma) üzerinden; yeni command/transaction sistemi kurulmaz. Scatter'da bugün undo yok, yeni komut türü ister. Diskteki asset dosyaları undo kapsamında değildir.

| Gereksinim | Faz |
|---|---|
| Sürümlü recipe şeması; hatalı alanın yolunu veren yapılandırılmış hata | VEG1 |
| Tür ve parametre keşfi (aralık, varsayılan) | VEG1 |
| Deterministik seed | VEG1 |
| Kararlı dal kimliği: 1c'de üretilir, `reference` profilinde RNG sırasını değiştirmez | VEG1 |
| `vegetation.build` sonucunda üçgen sayısı, sınır kutusu, süre | VEG1 |
| Asenkron job (iptal, revision token, §7), undo/redo, görsel preview | VEG2 |
| Geometri analizi (dal/yaprak istatistiği, sorun raporu) | VEG2–VEG3 |
| Toplu tür/varyant üretimi | VEG4a |

Sonraki fazlarda eklenen her yetenek aynı API'den erişilir; bir faz, yeni yeteneği IPC/Python'a açılmadan bitmiş sayılmaz.

## 2. Kanıt ve sınırlar
- RayTrophi README: Terrain graph, biome graph, named fields, erosion/hydrology; Foliage/Scatter biome-aware node layers, Asset Library ve scene sources, GPU instancing. Mimari rapor raster düzenleme ve Vulkan RT üretim yolunu, OptiX ve CPU alternatiflerini tanımlar.
- Kullanıcının 14 Aralık mimari durum raporu: Hi-Z, SpatialChunkIndex, ResidencyManager, GPU chunk culling, GPU bitki rüzgarı, MeshletBuilder, .rtmlt, MDI, mip streaming ve visibility buffer. Bunlar yerel kodda tekrar doğrulanmalıdır; tüm backend'lerde aynı yetenek olduğu varsayılmamalıdır.
- ProcThreeTree README v2.20.0: recipe tabanlı üretim, bitki kütüphanesi, prosedürel geometri ve materyaller, LOD/wind/collision export. Kod MIT; veri ve bağımlılıklar ayrı lisans denetimi gerektirir.
- GitHub kaynak alt dizinleri erişilemedi; git clone/ls-remote ağ kısıtına takıldı. Bu belge satır bazlı kod denetimi değildir. Aşağıdaki yeni tip isimleri öneridir; mevcut isimler keşfedilip kullanılmalıdır. Hiçbir kod değişikliği veya benchmark yapılmadı.

## 3. VEG0 — Zorunlu yerel kaynak denetimi
Önce AGENTS.md, CLAUDE.md, docs/dev, proje/build dosyaları ve mevcut testleri oku. İki repo için commit SHA kaydet. ProcThreeTree'nin kaynak ağacını, generator girişlerini, recipe şemasını, PRNG, branch/leaf meshing, UV, materyal ve lisans bağımlılıklarını çıkar. RayTrophi için aşağıdaki aramalar başlangıç noktasıdır, gerçek sembol garantisi değildir:

```sh
rg -n -i 'biome|foliage|scatter|named.?field|asset.?library' RayTrophiStudio/source
rg -n 'SpatialChunkIndex|ResidencyManager|MeshletBuilder|meshlet_cull|rtmlt' RayTrophiStudio/source
rg -n -i 'wind|instance|undo|serialize|workspace|ipc' RayTrophiStudio/source
```

Her sistem için dosya:satır, sembol, veri sahibi, çağrı zinciri, serialization, thread/GPU lifetime, backend yeteneği ve test kaydı içeren VEG0_SOURCE_AUDIT.md üret. Özellikle bir mevcut ağaç asset'inin Asset Library -> scatter source -> biome layer -> instance buffer -> raster/RT yolunu izle. Aynı asset'in düzenlenmesi, silinmesi, undo ve save/load davranışını incele. Eksik bağlantıları kanıtla. Yeni sınıf eklemeden önce mevcut karşılığını ara. VEG0 sonunda entegrasyon noktalarını ve değiştirilmesi gereken dosyaları listele; büyük refactor'a başlamadan kullanıcı onayı al.

## 4. Veri sahipliği ve sınırlar
| Katman | Sorumluluk | Sahiplik |
|---|---|---|
| Vegetation Core | Recipe, seed, büyüme topolojisi, mesh üretimi | Yeni, renderer bağımsız C++ |
| Asset Library | UUID, katalog, referans, thumbnail, revizyon | Mevcut |
| Terrain/Biome | Yükseklik, eğim, mevcut maskeler ve named fields | Mevcut |
| Foliage/Scatter | Dağılım, yoğunluk, instance transform, boyama | Mevcut |
| Material/Paint | PBR, doku, paint katmanları | Mevcut |
| Geometry/Streaming | Mesh, LOD, meshlet, residency, GPU upload | Mevcut, adaptörle |
| Wind/Physics | Deformasyon, collider, ileride kırılma | Mevcut, yetenek bazlı |
| Studio | Parametre, viewport araçları, preview, commit | Mevcut workspace altyapısına yeni araç |

Veri akışı:

```text
Species preset + recipe + seed + edit overrides
                  |
           Native TreeGen
                  |
      Growth topology -> Mesh / attributes
                  |
       Project source UUID + revision ──> optional library / GLB
             /              \
       Scene node        Existing Foliage source
                              |
                    Existing Biome / Scatter
                              |
                    Existing GPU instance path
                       /                \
                   Raster                RT
```

Terrain jeneratörün sahibi değildir; bitki jeneratörü terrain dağılımının sahibi değildir. Biome layer recipe kopyalamaz, varlık veya varyant kümesi referansı tutar. Mevcut scatter sözleşmesi yalnızca mesh kabul ediyorsa ilk fazda normal mesh asset üret; ikinci bir scatter sistemi kurma.

## 5. Native üretim çekirdeği
Önerilen kavramlar (mevcut isimlendirmeye uyarla): SpeciesDefinition, VegetationRecipe, GrowthTopology, VegetationBuildResult, VegetationBuildRequest. Recipe sürümlü şema, jeneratör sürümü, seed, tür, fiziksel boyut, dal/kök/yaprak parametreleri, materyal referansları ve kullanıcı override'ları taşır. GrowthTopology dal kimliği, parent, eğri örnekleri, yarıçap, attachment, branch order ve foliage anchor bilgisi taşır. Büyüme ağacı ile mevcut meshlet DAG birbirinden farklıdır; birini diğerinin yerine kullanma.

PRNG ve örnekleme sırası açıkça tanımlanmalı; global random veya thread sırasına bağlı üretim yasak. Stable ID için parent ID + üretim slotu gibi deterministik yöntem kullan, çakışma kontrolü yap. Aynı recipe/seed/version aynı topoloji ve tolerans dahilinde geometri üretmeli. Port parity için upstream fixture'ları, birim/eksen dönüşümü ve random tüketim sırasını doğrula. Bit düzeyinde platformlar arası eşitlik ancak testle garanti edilebilir.

CPU üretim ilk tercih; GPU compute ile üretim hızlandırması §1a sırasıyla ve ölçümden sonra gelir, ilk faz kapsamında değildir. Geometri: eğri boyunca parallel transport frame, taper, branch junction stratejisi, tutarlı UV, normal/tangent, bark/leaf material slotları, alpha mask ve yaprak çift taraflı shading. Hero ağaçlarda birleşim kalitesi için ayrı kalite modu; distant LOD için daha ucuz yöntem. Watertight mesh tüm foliage için zorunlu değil; fiziksel kesim veya solid collider için ayrıca doğrula.

## 6. Edit ve asset yaşam döngüsü
Recipe kaynak gerçekliğidir; türetilmiş mesh/cache yeniden üretilebilir. Kullanıcı dal seçip eğme, uzatma, budama yaptığında stable branch ID üzerinden override saklanır. Parametre değişimi sonucu ID kaybolursa sessizce yanlış dala uygulama; orphan override göster. İlk sürümde tam rebuild kabul edilir; kısmi rebuild ancak bağımlılık grafiği ve ölçüm doğrulandıktan sonra.

Mevcut sculpt/paint entegrasyonunda iki açık mod: parametrik düzenleme ve bake-to-mesh. Topoloji değişiminde sculpt delta veya paint UV kaybı riski varsa uyar, önceki revizyonu koru; otomatik remap garantisi verme. Parametrik ağaçların bake edilmesi orijinal recipe'yi yok etmemeli. Asset UUID sabit, içerik revizyonu değişken olmalı. Scatter instance transform ve elle boyanmış yerleşim asset güncellemesinde korunmalı. Paylaşılan asset değişikliği tüm referanslara uygulanır; tek örnek değişikliği için duplicate/make unique işlemi.

Cache anahtarı recipe canonical hash + generator/schema version + kalite + materyal/texture bağımlılıkları + ilgili compiler version. Proje save/load mevcut serialization yolundan yapılmalı; yeni proje formatı açma. Eksik preset veya cache halinde anlaşılır fallback. Eski projeler değişmeden açılmalı.

## 6a. VEG2 önceliği · GLB olmadan sahne ve bağlı kaynak

**2026-12-20 · VEG2a sahne IPC ve RTP geçti.** Plant Generator içindeki Add to scene bellekteki tariften tek düz mesh oluşturur. Edit selected ile reçete açılır. Apply changes aynı düğümün geometrisini ve reçetesini birlikte değiştirir. Save to library isteğe bağlıdır. Place GLB ve eski `vegetation.add_to_scene` kayıtlı modeli statik kopya olarak alır.

**VEG2b ilk uygulama, kısmi canlı kabul.** Link to group veya mevcut Scatter ve Terrain Foliage kaynak seçicileri UUID üzerinden bağlar. `asset_id` içinde `plant:<uuid>` saklanır, dosya yolu boş kalır. Görünür ağaç yoksa her kaynak için tek ek düz mesh RTP'ye yazılır. Yüklemede bu kayıt sahnede görünür nesne oluşturmaz. Apply ve undo/redo bağlı grupların yerel geometrisini günceller. Plant... menüsünden kaynağı düzenleme, yenileme ve bağımsızlaştırma yapılır. İki grubun kayıtlı yerleşim verileri değişmedi. Hızlı undo/redo, hedefin yeniden açılışta korunması ve malzeme kayıt filtresi yeni derlemede tekrar sınanacak.

**Malzeme kaydı.** Kullanılmayan üretim dokuları kayıt sırasında elenir. Sahne, scatter ve düğüm grafiği referansları korunur. Geride canlı ID varsa sayısal sırayı dokusuz kayıt korur. Bellekteki undo malzemeleri saklanır. Düz malzeme kanalı bulunmayan eski üçgen kaynakları veya geometri kaydı kapalı projelerde filtre devreye girmez.

**Sınırlar.** Studio kayıt sırasında `prefab_sources[mesh ordinal].vegetation` altına sürümlü tarif, kaynak UUID, revizyon, jeneratör ve malzeme anahtarlarını ekler. Sahne düğümü mevcut mesh kimliğini kullanır. RTP geometri akışı değişmedi. Ek `Cd` vertex renkleri bu akışta korunmuyor. Doğrudan sculpt/paint değişikliklerinin yeniden üretime taşınması açık. Apply üretilen geometriyi değiştirir. Ayrı düzenleme katmanları ve spline bağlantısı sonraki fazlarda sınanacak.

**Player bugün.** Atmosfer var, tam mevsim sistemi yok. Tek ağaç kayıtlı mesh ve malzemeyle açılır. Atmosferden mevsim türetilmez. Scatter rüzgâr yolu tek sahne meshine otomatik uygulanmaz. Rüzgâr, etkileşim ve gelecekteki mevsim varyantları için ayrı kabul gerekir.

**VEG2a · Sahne nesnesi ve RTP.** Önizlemeden “Sahneye ekle” doğrudan çalışır. Proje içindeki kaynak kendi UUID'siyle sürümlü tarif, jeneratör sürümü, seed, malzeme bağlantıları ve düzenlemeleri taşır. Hiyerarşi düğümü ayrı kimlikle kaynağa bağlanır. Ad, üst düğüm, görünürlük ve dönüşüm düğüme aittir. Kabuk ve yaprak tek seçilebilir ağacın yerel uzaydaki düz TriangleMesh/DNA parçalarıdır. Kök tabanı yerel orijindir. Taşıma ve yeniden adlandırma üretim başlatmaz. Seçimden Edit her zaman tarifi açar. Apply aynı düğümü günceller, Cancel son onaylı görünümü geri getirir. Ekleme, düzenleme, taşıma, çoğaltma ve silme mevcut sahne geçmişiyle geri alınır.

**VEG2b · Bağlı scatter ve foliage.** Kaynak yuvası proje UUID'sini izler. Ağaç seçiliyken doğrudan gruba kaynak olarak eklenebilir. Yenileme sırasında kaynağın yerel geometrisi, malzeme yuvaları, sınırları ve ilgili LOD, raster ve RT önbellekleri güncellenir. Instance sayısı, kimlikleri, konumları, rotasyonları, ölçekleri, elle boyanan alanlar ve silme maskeleri korunur. Ana düğümün dünya dönüşümü ormana tekrar uygulanmaz. Kaynak düzenlenirken kaç grubun etkilendiği gösterilir. Bağımsız kopya yeni kaynak kimliği alır. Son görünür düğüm silindiğinde scatter tarafından kullanılan kaynak projede kalır ve gruptan düzenlenebilir. Kullanımdaki kaynağı tamamen silmek için önce bağı kaldırma veya başka kaynağa bağlama gerekir.

**VEG2c · Yenileme ve mevsim.** Önce elle yenileme ve onaylanan değişiklik sonrası otomatik güncelleme. Sonra VEG5'te mevsim girdisi aynı yolu kullanır. Yalnızca renk değişirse malzemeyi güncelle. Yaprak dökümü gibi geometri değişikliklerinde kaynak ve varyant başına bir kez üret. Geç kalan sonuçları ele, başarısızlıkta eski sürümü koru. Yeniden dağıtım ayrı bir komuttur. Player'a önceden hazırlanmış mesh, malzeme ve gerekiyorsa mevsim varyantları paketlenir. Desteklenmeyen varyantta paketlenmiş varsayılan görünüm korunur. Player ve Android'de jeneratör çalışmaz.

**Kabul** · Boş projede GLB yazmadan bir ağaç ekle, iki gruba bağla, yeniden adlandır ve taşı. Tarifi değiştir, geri al, yinele. Ana düğümü silip gruptan düzenle ve RTP'yi kapatıp aç. Kaynak ve yerleşim kimliklerini, dönüşümleri, boyamayı ve kök temasını karşılaştır. Bağımsız kopya etkilenmemeli. Proje harici Generated klasörü olmadan açılmalı. UI, Python ve IPC aynı serviste oluşturma, okuma, düzenleme, bağlama, ayırma ve yenileme işlemlerini sınamalı. Mevcut dosya tabanlı varlıklar ve komutlar geriye uyumlu kalır.

## 7. Asenkron üretim ve GPU yaşam döngüsü
Slider hareketinde debounce/coalesce ve düşük detay preview. Worker yalnız CPU verisi üretir; mevcut thread güvenli asset upload ve render thread kuyruğu üzerinden commit. Her istek revision token taşır, eski iş iptal edilir veya sonucu atılır. Yeni asset hazır olmadan eski renderable silinmez; GPU fence/lifetime mevcut mekanizmaya bırakılır. Undo tek drag işlemini tek transaction olarak kaydeder. Studio kapanınca dangling callback veya GPU leak olmamalı.

Raster preview mevcut renderer üzerinden; ikinci viewport renderer yok. Preview izolasyonu mevcut scene/preview mekanizmasına göre seçilir. RT için BLAS/TLAS güncelleme maliyetini ölç; GPU wind'in RT ile eşleştiğini varsayma. Desteklenmeyen backend özellikleri açıkça göster. OptiX/CPU için mevcut fallback korunur.

## 8. Biome ve varyasyon entegrasyonu
İlk hedef: TreeGen asset'i mevcut Foliage source seçicisinde diğer asset'ler gibi görünür; biome layer değişmeden kullanır. Sonraki hedef: ağırlıklı variant set (seed, yaş, boyut, form, mevsim) mevcut kaynak sözleşmesini genişletir. Her instance için ayrı mesh üretme. Sınırlı sayıda canonical variant mesh paylaş; per-instance scale, tint, wind phase ve varsa mevcut instance metadata kullan.

Mevcut Terrain named fields için gerçek field registry'yi denetle. Nem, sıcaklık, eğim, yükseklik, su mesafesi, kar gibi alanları ancak gerçekten varsa tüket; yoksa yeni alan önerisini ayrı fazda mevcut graph'a ekle. Recipe'deki ekolojik toleranslar isteğe bağlı metadata olsun. Biome graph mevcut kurallarla yoğunluk ve tür seçimini belirler. Aynı seed ve tile koordinatıyla stabil dağılım; tile sınırında dikiş, tekrar üretim ve paint override testleri. Asset revizyonu değişimi gereksiz biome dağılım rebuild'i tetiklememeli; bounds değişimi mevcut culling güncellemesini tetiklemeli.

## 9. Studio UX

**21 Aralık 2026 kararı** · Ana çalışma alanı mevcut sahnedir. Tür seçimi
doğrudan sahneye ekler. Compare yalnız isteğe bağlı inceleme ve A/B içindir.
Yeni viewport oluşturulmaz. Mevcut açık spline nesneleri gövdeye dal ekleme
ve güncelleme girdisidir. İleride yüzeyden çizim ve dal bağlantıları aynı
reçete ve geri alma mekanizmasını kullanacak. Bu karar eski önizleme akışının
önüne geçer. Güncel uygulama sınırları VEG_HANDOFF.md içinde.

Mevcut dockable workspace, seçim, gizmo, inspector, undo ve asset browser kullanılır. Kullanıcı türü seçer, parametreleri önizler, sahneye ekler ve hiyerarşiden yeniden düzenler. Seçili ağaç doğrudan scatter veya biome kaynağı olabilir. Kütüphaneye kaydetme ve dışa aktarma ayrı eylemlerdir. Alt panel büyüme, LOD, malzeme, rüzgâr ve varyant araçlarını toplar. Sculpt, paint ve material çalışma alanlarına geçerken seçim korunur.

### 9a. TreeGen Studio v2.20.0 ile iş akışı karşılaştırması ve VEG2

Referansın Workspace menüsündeki Asset library, Inspector, Focus viewport ve Compare assets/statistics işlevlerini mevcut Studio düzenine eşleştir. Bugünkü Plant Generator, parametre kartlarını ve kaydedilmiş bitkileri tek pencerede topluyor. İlk iyileştirme önizlemeyi kayıttan ayırmak.

1. Sol raydan tür veya kayıt seç. Sağda önce seed, boy, taç genişliği ve yoğunluğu göster. Gövde, dal, yaprak ve kabuk ayrıntılarını türe göre aç. Kaydırıcı, sayısal giriş ve varsayılana dönüş aynı alanı düzenlesin.
2. Sürüklerken merkezde geçici önizleme göster. Yalnız son revizyonu uygula. İptal eski ağacı korusun. Kaydet, farklı kaydet ve sahneye ekle ayrı eylemler olsun. Üzerine yazma açıkça seçilsin.
3. İlk sürümden sonra aynı kamera ve ışıkla A/B karşılaştırması ekle. Altta yükseklik, üçgen, yaprak ve üretim süresini karşılaştır. Hız için aynı tarifte CPU ve GPU sürelerine aktarım ve beklemeyi de kat. GPU yoksa CPU yolunu kullan. Referans profilinin RNG sırası korunsun.
4. Kabulde dar ve geniş düzen, desteklenen ölçekler, klavye ve fare, hızlı seed değişimi, geç gelen iş, iptal, geri alma ve kaydet/aç sınanır. UI, Python ve IPC aynı tarif ve iş servisini kullanır. Bu bölüm tasarım önerisidir.

**VEG2 ilk uygulama** · Plant Generator genişken kayıtlı varlıklar solda, önizleme ortada ve ayarlar sağda. Daha dar düzende kütüphane ayarların altına taşınır. Önizleme 320 × 320 CPU raster görüntüsüdür. Ağaç geometrisi ve dokular bellekte tutulur. Kamera değişikliği yalnız tekrar çizer. Tarif değişikliği 160 ms duraklamadan sonra yeni üretimi başlatır. Eski tarifin sonucu uygulanmaz. Ana sahneye geçici nesne eklenmez. Ana viewport aydınlatması, RT ve serbest 3B kamera sonraki adımlardır.

### 9b. Studio araçlarının yeniden kullanımı

- **VEG2 ve VEG8** · Önce gövde, sonra kararlı dal kimliğine bağlı kılavuzlar. Mevcut `SplineObject` serbest 3B eğrisini `SplineEditService` ile düzenle ve `SplineEvaluationService` ile ağaç yerel uzayında örnekle. Kontrol noktaları ve teğetler düzenlenebilir kalsın. Kılavuzu sürümlü native tarife bağla. Dal kaybolursa kullanıcıya bildir, başka dala sessizce bağlama. Referans RNG sırasını koru. Nokta taşıma, undo ve kaydet/aç aynı şekli vermeli.
- **VEG3** · Yol kenarı bitkilendirmesinde aynı spline kaynağını mevcut terrain eğri maskesi ve scatter grubuyla kullan. Dal kılavuzu ile sahne dağıtımını ayrı tut.
- **VEG8** · Kabuk ve yaprak boyamasında MeshPaintAdapter ve PaintLayerStack kullan. Sculpt için ayrı bir düz TriangleMesh kopyasına dönüştür, kaynak tarif ve önceki revizyonu koru. UV veya topoloji değiştiğinde boya ve heykel düzenlemelerinin kaybını önceden bildir. Otomatik aktarım doğrulanmadıkça düzenlenmiş kopyayı değiştirme. UI, IPC ve Python aynı işlemleri sunmalı.

### 9c. Orman çeşitliliği (VEG3 ve VEG4a, plan)

Kullanıcı Scatter veya Foliage grubuna türleri ve ağırlıklarını ekler. **Çeşitlilik**
ayarı, her tür için izin verilen biçim ve malzeme aralıklarını birlikte ölçekler.
Sıfırda mevcut dağıtım korunur. Ayrıntılarda tür başına geometri sayısı, boy ve taç
genişliği aralığı, yaprak tonu ve kabuk açıklığı bağımsız sınırlanabilir.

- Mevcut ağırlık, ölçek, dönüş ve yüzeye hizalama ayarlarını kullan. Önce türü,
  sonra o türün varyantını seç. Varyant sayısı türün ormandaki oranını değiştirmesin.
- Farklı dallanma ve taç silueti için tür başına sınırlı sayıda ortak TriangleMesh
  ve LOD üret. Örneğin üç tür ve dörder varyantta 10.000 yerleşim 12 temel geometriyi
  paylaşır. Bu bir ölçüm senaryosudur. Her yerleşim için GLB üretme.
- Konum, biçim ve renk için bağımsız deterministik seçim kullan. Türün tarifini,
  grup seed'ini ve kararlı yerleşim kimliğini sakla. Renk değişince ağaçlar taşınmasın.
  Boya, silme, yeniden açma ve LOD geçişleri komşuların özelliklerini değiştirmesin.
- Yaprak ve kabuk için ayrı renk katsayıları kullan. Doku ve malzeme paylaşımını koru.
  Raster, RT ve gölge yollarında aynı geometri seçilsin. Android Player'da örnek başına
  renk verisi desteklenmediğinde sınırlı ortak renk paletine, gerekirse kaynak rengine dön.
- Önizlemede benzersiz geometri ve malzeme sayılarını, bellek kullanımını ve kare süresini
  göster. PC'de aynı kamerada düşük ve yüksek çeşitliliği ölç. Undo, RTP, Python ve IPC
  aynı grup ayarlarını kullanmalı. Rüzgâr ve mevsim durumunu çeşitlilikten ayrı tut.

**VEG3a ilk uygulama** · Bağlı tek kaynak 2–4 paylaşılan kaynağa ayrılır.
Konum özeti ve grup seed'i mevcut yerleşimlerin seçimini belirler. RTP son kaynak
indeksini saklar. Ek kaynaklar bağımsızdır. Renk varyasyonu kaynak başına üretilir.
Canlı grup ayarı, kalıcı yerleşim kimliği, türü önce seçen yeniden dağıtım ve örnek
başına renk katsayıları sonraki adımlardır. Mevcut Fill, kaynakların ağırlıklarını kullanır.

### 9d. Arazi üretimiyle otomatik bitkilendirme (plan)

Arazi oluşturulurken kullanıcı **Otomatik bitkilendirme** seçeneğini açabilmeli.
İklim ve arazi türü başlangıç profilini seçer. Kullanıcı ağaç modeli hazırlamadan
profilden ağaç, çalı ve ot tarifleri alınır. Her tarifin sınırlı varyantları §9c'deki
ortak kaynak sisteminden gelir. Türü henüz desteklenmeyen katmanları atla ve bildir.
Üretim tüm temel bitki türlerini kapsayana kadar gerekiyorsa kütüphane kaynağı kullan.

1. Terrain Graph değerlendirmesi tamamlandığında mevcut Biome Composer çıktılarından
   Forest, Grass, Rock ve Alpine maskelerini al. Yükseklik, eğim, vadi, nem ve açıklık
   alanlarıyla tür uygunluğunu belirle. Eksik alanların hangi kuralları devre dışı
   bıraktığını göster. Yol, yapı, su yüzeyi ve elle çizilmiş dışlama maskelerini koru.
2. Önce ağaçları yerleştir. Örneğin uygun iklimde nemli kıyıya söğüt, daha kuru
   yamaca çam ağırlığı ver. Ardından ağaç örtüsü ve boşluklara göre çalı ve ot
   yoğunluğunu belirle. Bu kurallar profil verisi olarak düzenlenebilsin.
3. Otomatik katmanları elle boyanan kaynaklardan ayır. Bölgeye bağlı kararlı seed
   kullan. Yalnız değişen hücreleri güncelle. Boyanan alanlar, silinen örnekler ve
   kilitli yerleşimler tekrar üretimde korunmalı. Önizleme, iptal ve toplu Undo sağla.
4. Aynı profil ve seed ile tekrarlanabilirlik, farklı yükseklik ve nem bantları,
   dışlama maskeleri, yerel düzenleme, RTP yeniden açma, Python ve IPC eşliği sınanır.
   Player önceden üretilmiş kaynakları ve yerleşimleri okur. Android'de yoğunluk ve
   LOD bütçesi düşürülebilir. Mevsim ve atmosfer ayrı değerlendirilir.

## 10. Upstream port ve lisans

Kullanıcı kararı (2026-12-20): ProcThreeTree'nin **üretim sisteminin tamamı** port edilir, atıflarla ve kalite kaybı olmadan. Sabitlenen upstream: `3f0e5cf` (v2.20.0). Upstream hareketli; SHA yükseltmek ayrı ve bilinçli bir iştir.

| Port edilir | Edilmez |
|---|---|
| Ağaç, çalı, çim/tussock, eğrelti, çiçek, ekin, doğa öğeleri, kaya üreticileri | Tarayıcı editörü, motor eklentileri, dışa aktarım biçimleri |
| Tür tarifleri ve varyantlar (script ile veriye çevrilir, elle yazılmaz) | LOD, meshlet, impostor, rig, rüzgâr, orman çizimi: RayTrophi'ninkiler kullanılır |
| Mevsim döngüsü, durum/hasar varyantları, kabuk soyulması, kırık dal | `editor/tree-prompt` (Apache lisanslı dil modeli) |
| Kabuk ve yaprak doku üretimi, yaprak/kabuk görünüm kuralları | `src/studies` verisi (CC BY 4.0; üretim için gerekmiyor) |
| Ateş vb. efektlerin davranışı, RayTrophi simülasyon/VFX sistemleriyle | Görseller, fontlar ve kökeni denetlenmemiş veri |

**Parite ("kayıpsız" tanımı, yalnız `reference` profili).** Upstream, Node ile çalıştırılan referanstır: her tür için sabit seed'le `grow()` ve `generateMaps()` doğrudan çağrılır (mevcut `engine-fixture.js` uygun değil), sayaçlı PRNG ile dal dal iz yazılır. Başlangıç eşikleri: indeks dizisi **birebir**, akış başına RNG çekiliş sayısı birebir; konum < 1e-5 × bitki yüksekliği; UV < 1e-5; normal ve vertex color farkı ayrıca ölçülür; doku kanalı p99,9 ≤ 2/255 ve aykırı piksel sayısı raporlanır. Bit düzeyinde eşitlik hedeflenmez.

Port kuralları:
- Yerel hesap `double`; upstream'de typed array olan her tampon **aynı tipte** tutulur (`float32` geri okumaları kesikli kararları etkiler). `Uint8ClampedArray` yuvarlaması ile `Uint8Array` kesmesi ayrı taklit edilir.
- Her RNG çekilişi ayrı adlı `const double`; tek ifadede iki çekiliş yasak (C++ değerlendirme sırası garanti değildir).
- `sin/pow/exp` farkı iki tarafta aynı girdi tablosuyla ölçülür.
- Port edilmemiş tür ya da açılmamış özellik **hata** döner; sessizce meşeye düşülmez.
- Hangi satırın hangi türe gerektiği elle seçilmez: Node coverage ile tür başına çıkarılır (`grow.js` kapanışı incelemede 213 dosya / 60.672 satır sayıldı).

Görünüm paritesi (yaprak geçirgenliği, alt yüz tonu, vertex color, `joint`/`youngSkin` kabuk karışımı) ayrı bir kapıdır ve aynı kamera/ışıkla yan yana görüntüyle doğrulanır. Upstream alfa eşiği 0,43'tür; adaptör yaprak alfasını `min(1, a·0,5/0,43)` ile **bir kez** ölçekler ve GLB'ye MASK 0,5 yazar.

**Optimizasyon** referans çıktıyı değiştirmez: en yakın seviye pariteyi korur, sadeleştirme uzak LOD'larda ve RayTrophi zincirinde yapılır. Varyantlar paylaşılan mesh'tir.

**Atıf.** MIT metni (ProcThreeTree ve eğri/renk davranışı port edilen three.js için ayrı ayrı) `RayTrophiStudio/assets/licenses/` altında dağıtılır ve `THIRD_PARTY_ASSETS.md`'ye yazılır; port edilen her dosyanın başında kaynak yol ve SHA bulunur; `docs/dev/VEG_PORT_LEDGER.md` (VEG1'de açılır) upstream dosya → yerel karşılık → sapma kaydını tutar. Kök `LICENSE.txt`'teki `[year] [fullname]` yer tutucuları dağıtımdan önce doldurulmalı. Player paketlemesinin lisans dosyalarını taşıdığı doğrulanacak. Tarif dönüştürücü alan beyaz listesi kullanır (`rules.js` kapanışında CC BY veri var). Mevsim verisinin (`michigan-phenology.json`) kökeni VEG5 başında denetlenir. SpeedTree eşdeğerliği iddia edilmez.

## 11. Fazlar ve kabul kapıları
| Faz | Teslimat | Kabul |
|---|---|---|
| VEG0 ✔ | Yerel kod ve lisans denetimi | [VEG0_SOURCE_AUDIT.md](VEG0_SOURCE_AUDIT.md); performans baseline'ı alınmadı |
| VEG1 | Yalnız meşe uçtan uca, sonra çam ve söğüt (1a–1g, aşağıda); birleşim yakası ve kabuk kabartması dahil | Geometri, renk ve doku paritesi, seed determinizmi, atıf kayıtları, kütüphaneden ekme |
| VEG2 | Önizleme, GLB'siz sahne nesnesi, RTP, bağlı scatter ve kaynak yenileme (§6a) | Seçimden Edit, undo/redo, silme, tekrar açma, iki grupta yerleşim korunumu |
| VEG3 | Proje ve kütüphane kaynaklarında raster, RT, LOD, rüzgâr ve biome/scatter kabulü | Her iki kaynak yolunda paylaşılan geometri, boya ve yerleşim korunumu |
| VEG4 | Bütün ağaç türleri, doku ve görünüm paritesi | Tür başına geometri/doku testi, yan yana görsel, raster/RT yetenek matrisi |
| VEG4a | Hızlandırma: CPU job paralelliği, sonra GPU compute (§1a) | Tek thread baseline'a karşı ölçüm; parite korunur |
| VEG4b | `native` profil: daha doğal büyüme sistemleri (§1a) | Thread sayısından bağımsız determinizm, görsel kabul |
| VEG5 | Mevsim döngüsü ve durum/hasar varyantları | Aynı ağacın kimliği korunur, varyantlar paylaşılır |
| VEG6 | Çalı, çim, eğrelti, çiçek, ekin | Aynı asset sözleşmesi, mevcut biome layer'larda karışık türler |
| VEG7 | Kaya ve doğa öğeleri | Parite + yerleştirme |
| VEG8 | Varyant setleri, streaming, dal düzenleme, sculpt/paint | Chunk sınırları, VRAM, stable ID, override, bake |
| VEG9 | Efektler (ateş vb.), ekolojik tepki, runtime büyüme/kırılma | Ayrı bütçe ve capability gate; mevcut sim/physics ile |

**VEG1 adımları** (her biri kendi testiyle biter. Yeni tür referansları önceden çıkarılabilir. Meşe kabulü ve türe özgü parite geçmeden yeni tür kullanıma açılmaz.)

| Adım | İçerik | Kapı | Yapan |
|---|---|---|---|
| 1a | Node düzeneği, coverage, dal izi, meşe fixture'ı, lisans kayıtları | Aynı koşu iki kez aynı çıktı | Sonnet |
| 1b | PRNG, gürültü, Catmull-Rom, renk, meşe tarifi | İlkeller ve tarif JSON'u | Opus |
| 1c | Meşe odunu: gövde, dallar, kabartma, yaka, kapaklar; kararlı dal kimliği (§1b) | İndeks ve RNG birebir, konum eşiği, kimlikler tekil ve tekrarlanabilir | Opus |
| 1d | Meşe yaprağı, taç AO'su, kabuk ve yaprak dokusu | Geometri, renk, doku | Opus |
| 1e | GLB: `MASK`, `export_scatter`, doğrusal COLOR_0; sidecar yazımında `placementPivot` ve bilinmeyen alanları koruma | GLB gidiş-dönüş testi | Sonnet |
| 1f | Adaptör, `vegetation.build` + Python + yetki + tarif; keşif, yapılandırılmış hata, üretim istatistikleri (§1b) | Boş sahnede ek, kaydet, aç; hatalı recipe alan yolunu döndürür | Sonnet |
| 1g | Scots Pine, sonra Weeping Willow. Seed 1 Node referansları hazır | Her türde önce C++ dal izi ve odun, sonra yaprak, doku, GLB, IPC/Python ve canlı kabul | Açık |

VEG3 görünüm kontrolleri COLOR_0, yaprak mip kapsaması ve kabuğu yaprak rüzgârından ayıran parça rolünü içerir. VEG1'deki `.glb` + `.asset.json` sözleşmesi kütüphane ve dışa aktarım için korunur. Yerel proje kaynağı §6a yolunu izler.

Sabit bir üçgen tavanı yoktur: LOD0 parite geometrisidir, tasarruf LOD zincirinde yapılır.

VEG1-3 minimum dikey dilimdir. Sonraki fazlar ayrı onay ve ölçüm kapılarıyla ilerler. Her faz build + unit + IPC + save/load + görsel kabul olmadan tamamlandı sayılmaz.

## 12. Test ve performans planı
- Unit: seed tekrarı, min/max parametre, NaN/Inf, indeks sınırı, UV/tangent, branch ID, serialize migration, cache invalidation, iptal ve stale result.
- Görsel: meşe, iğne yapraklı ve söğüt benzeri üç form; gövde birleşimi, canopy silhouette, yakın plan kabuk, leaf alpha, LOD geçişi, rüzgar ve RT gölge. Upstream karşılaştırması aynı recipe ile.
- Entegrasyon: mevcut asset library, biome source, terrain edit, paint scatter, undo/redo, scene save/reopen, duplicate/delete, asset revision, GPU resource lifetime. IPC route isimlerini mevcut sözleşmeye göre belirle; yeni route yalnız gerektiğinde.
- Benchmark: mevcut RoadValley kopyasında değişiklik öncesi ve sonrası aynı kamera, çözünürlük, render modu, rüzgar ve NPC ayarları. 1 hero tree, 100 instance, 10k ve 100k instance (donanım elverirse); CPU generation p50/p95, UI frame time, upload, GPU frame time, VRAM, draw/meshlet count, cache hit, RT AS build/refit. Aynı mesh ve instance sayısıyla eski/yeni yolu karşılaştır.
- Başlangıç hedefleri (ölçülmüş sonuç değil): preview slider p95 100 ms altında ilk tepki, UI thread bloklaması olmaması, 60 FPS hedefli preview'da frame bütçesi 16.7 ms; eşdeğer sahnede mevcut renderer performansında %5 üstü gerileme varsa inceleme. Gerçek eşikleri VEG0 baseline ve donanıma göre kullanıcıyla kesinleştir.
- Tekrarlı generate/delete, workspace switch, undo ve save/reopen stres testi. GPU validation, memory leak, invalid handle, dangling references ve cache büyümesi denetlenmeli.

## 13. Uygulama sırası
Güncel adım için [devir notuna](VEG_HANDOFF.md) bak. Mevcut terrain, biome, scatter, renderer, material, wind, serialization ve undo sistemlerini kullan. Yeni bağımlılık veya proje formatı ekleme. Yalnız doğrulanmış kabul kapılarını kapat.

## Kaynaklar
- https://github.com/maxkemal/RayTrophi
- https://github.com/maxkemal/RayTrophi/blob/main/ARCHITECTURE.md (11 Ekim 2026 tarihli mimari rapor; güncel kod yerine geçmez)
- https://github.com/maxkemal/RayTrophi/tree/main/docs/dev (yerel inceleme gerekli)
- https://github.com/SamG-Coder/ProcThreeTree
- https://github.com/SamG-Coder/ProcThreeTree/blob/main/LICENSE
- Kullanıcının 14 ve 18 Aralık 2026 tarihli meshlet/streaming ve viewport UX durum açıklamaları.
