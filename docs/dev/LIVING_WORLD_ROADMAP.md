# Yaşayan Dünya | Studio ve Player yol haritası

> **Durum:** TASLAK — ekosistem tasarımının ayrıntısı. Sıra, sorumluluk ve güncel kararlar [LIVING_WORLD_PLAN.md](LIVING_WORLD_PLAN.md) içinde.

22 Aralık 2026 · Tasarım önerisi · Uygulama başlamadı

## Karar ve kullanıcı deneyimi

Dünya, bir sahnenin konumunu, iklimini, ekosistemini ve zamanını birlikte yönetir. Bağlantı isteğe bağlıdır. Boş sahne, tek ağaç, yalnız atmosfer ve elle hazırlanmış Terrain akışları aynen açılır. Hazır bir dünya kurmak için konum veya kurgusal bölge, arazi, mevsim, ekosistem ve kalite seçmek yeterli olsun.

Mevcut sol bağlam çubuğundan Dünya açılır. Sağdaki bağlamsal alanda Özet, Coğrafya, İklim ve Zaman, Bitki Örtüsü, Habitat sekmeleri bulunur. Görüntü alanında seçilen katmanın haritası, birim ve renk ölçeği, karşılaştırma sürgüsü ve nokta sorgusu yer alır. Ayrıntı düğmesi ilgili Atmosphere, Terrain veya Vegetation paneline aynı seçimle gider. Yeni kalıcı bir yan panel gerekmez.

1. Kullanıcı mevcut araziyi bağlar veya yeni bir bölge seçer. Studio bulunan alanları ve eksikleri listeler.
2. Kullanıcı örneğin Akdeniz dağ vadisi tarifini seçer. Birden çok araziye bölgesel geçiş ağırlıkları verebilir. Otomatik tür seçimi bölgesel tür listesinden yapılır.
3. Önizle, değişecek bölgeleri, tür sayılarını, tahmini maliyeti ve uyarıları gösterir. Noktaya tıklamak “Burada neden söğüt yok?” sorusunu girdi değerleri ve elenme gerekçesiyle yanıtlar.
4. Türü, katmanı veya bölgeyi kilitlemek mümkündür. Uygula yalnızca yönetilen grupları tek geri alma işlemiyle günceller. İptal sahneyi korur. Pakete dönüştürme ayrı ve açık bir işlemdir.
5. Kullanıcı elle düzenlemeye geçtiğinde alanın kaynağını görür. Kilitli yerel değer önceliklidir. Otomatiğe dön seçeneği bağlantıyı geri getirir. İki panel aynı veriyi gösterir.

## Veri sahipliği ve bağımlılıklar

| Mevcut dayanak | Yetkisi ve yapılacak bağlantı |
|---|---|
| Atmosphere/AtmosphereClimate.h ve Api/RtApiWorld.h | Atmosphere sıcaklık, bağıl nem, rüzgâr ve basıncın sahibi kalır. sampleWorldClimate ile aynı çekirdek kullanılır. Denizden yükseklik sahne Y + atmosfer rakım ofsetidir. |
| Api/RtApiTerrain.h | listTerrainAnalysisFields üzerinden o değerlendirmede gerçekten yayımlanan alanları keşfet. Dünya noktasını arazi dönüşümüyle alanın kendi ızgarasına taşı. |
| TerrainNodesV2.h, BiomeComposerNode | Forest, Grass, Rock, Alpine ağırlıklarını koru. Kıyı, sulak alan, kar ve kuraklık gibi örtüşen koşulları bağımsız alanlarla ifade et. |
| RtApiTerrain.cpp, biome_foliage ve Foliage Set / Biome | Mevcut katmanların densityField, scaleField, exclusionField, seed ve minimumDistance ayarlarını kullan. infrastructure.foliage_exclusion dışlamasını koru. |
| Vegetation/VegetationScatter.h ve FoliageAssetLibrary | TreeGen tarifi veya mevcut model aynı katmanda kaynak olabilir. Bağlı kaynak yenilemesini kullan. Terrain çekirdeği doğrudan ağaç üreticisini çağırmaz. |
| STUDIO_ATMOSPHERE.md ve PLAYER_ATMOSPHERE.md | Mevcut yağış, yüzey örtüsü ve rüzgâr tepkilerini koru. Studio ve Player aynı saat ve girdilerle karşılaştırılır. |

Sahneye ait sürümlü bir Dünya profili öneriliyor. Profil konum, kuzey, takvim, uzun dönem iklimi, kaynak bağlantıları, bölge kuralları, tohum, kilitler ve sürüm kimliklerini tutar. Alt sistemlerin değerlerini çoğaltmaz. Mevcut World Blueprint v1 örgü tanımı ayrı kalır. Yeni modüller küçük arayüzlerle bağlanır.

**Ortak sorgu.** Konum, zaman, isteğe bağlı arazi kimliği ve istenen kanallar girilir. Yanıt her değer için birim, kaynak, geçerlilik, çözünürlük ve sürüm taşır. Çakışan arazilerde açık seçim veya bölge önceliği gerekir. Eksik değer sıfıra çevrilmez. Suya uzaklık bulunamazsa kıyı katmanı uyarıyla durur, diğerleri devam eder. Hava nemi, toprak nemi ve akış ayrı değişkenlerdir. Akıştan türetilen ıslaklık bir tahmin olarak işaretlenir.

**Hesap sırası.** Arazi ve iklim normalleri → biyom ağırlıkları → ağaçlar → taç örtüsü ve açıklık → çalı ve yer örtüsü → habitat kaynakları → canlı etkinliği. Sonraki adım aynı değerlendirmede önceki adımı değiştiremez. Gelecekte otlanma veya büyüme geri beslemesi ayrı bir simülasyon adımında uygulanır.

| Zaman ölçeği | Örnek | Yenilenen çıktı |
|---|---|---|
| Coğrafya ve uzun dönem iklimi | Rakım, bakı, aylık sıcaklık ve yağış | Değişen karolar için uygunluk ve yerleşim önizlemesi |
| Mevsim ve birikim | Çiçeklenme, yaprak dökümü, su ve kar birikimi | Görünüm, besin, barınak ve geçiş koşulları |
| Anlık hava ve saat | Sağanak, rüzgâr, gece | Mevcut atmosfer tepkileri ve canlı etkinliği |
| Ekolojik simülasyon | Çimlenme, yaşlanma, göç | İsteğe bağlı, kaydedilebilir ve seyrek güncelleme |

## Bitki üretimi

Her tür için bölgesel bulunurluk, sıcaklık ve su tercih eğrileri, eğim, ışık, rüzgâr toleransı, aralık, küme boyutu ve uygun kaynaklar tutulur. Profil değerleri sanatçı tarafından ayarlanabilir. Bilimsel doğrulaması olmayan eşikler temsili olarak işaretlenir.

Önce su içi, yol, yapı ve elle dışlanan bölgeler elenir. Uygun katmanlarda biyom ağırlığı, tür tercihi ve yoğunluk birleştirilir. Aynı yükselti etkisini hem sıcaklık hem rakım üzerinden iki kez cezalandırma. Dere kuşağı orman ve çayırı kesebilir. Ağaç sınırı iklimle değişir. Kurak bir bölgede su varlığı tek başına tropikal türleri etkinleştirmez.

TreeGen için büyüme koşullarını sınırlı sayıda tarife dönüştür. Açıkta bodur ve asimetrik, sık ormanda yüksek taçlı, verimli vadide dolgun varyasyonlar üret. Anlık rüzgâr kalıcı gövde şekli oluşturmaz. Palmiye, iğne yapraklı ve geniş yapraklı aileleri ayrı sınırlar kullanır. Hazır modelde desteklenmeyen parametreler yerine seçili varyantlar kullanılır.

Game ortak geometri, örnekleme, LOD ve uzak kart kullanır. Cinematic daha zengin taç ve yaprak geometrisini yakın planda kullanır. Kalite değişince ortak ağaçların kimliği ve konumu korunur. Tohum, bölge, katman, tür ve dünya hücresinden kararlı aday kimliği türet. Sınır komşularını da değerlendir. Kamera ve iş parçacığı sırası dağılımı değiştirmesin.

## Habitat ve canlılar

Habitat, bir türün yaşayabileceği alanı ve kaynakları ifade eder. Kalıcı uygunluk, nüfus ve o andaki etkinlik ayrı tutulur. Bir türün bölgede bulunması her karede görünmesini gerektirmez.

| Örnek senaryo | Kalıcı kaynak | Zamanla değişen davranış |
|---|---|---|
| Tozlayıcı böcek | Çayır, çiçekli bitki, yuva | Çiçeklenme, aydınlık, sıcaklık ve yağışa göre uçuş |
| Dere böceği | Kıyı, sığ su, bitki örtüsü | Mevsim ve su koşuluna göre yerel sürü |
| Orman kuşu | Taç, orman kenarı, besin | Günlük etkinlik, tüneme ve uçuş |
| Otçul memeli | Su, otlak, sığınak, bağlı geçişler | Otlanma, dinlenme ve suya erişim |

Önce habitat haritası ve nüfus tahmini oluştur. Daha sonra uygun model ve animasyonlarla temsil et. Uzak hücrelerde topluluk sayısı, yakında bütçeli bireyler kullan. Yakın ve uzak temsil arasında nüfusu koru. Yol bulma, engeller, su geçişi ve animasyon ayrı davranış bileşenleridir. Ekosistem yalnızca kaynakları ve koşulları bildirir. Beşeri yapılar ve geçilemeyen bölgeler dikkate alınır.

## Gerçek coğrafya ve canlı veri

Üç çalışma biçimi önerilir. Kurgusal dünya tamamen çevrimdışıdır. Coğrafi dünya kayıtlı haritalar ve iklim normalleriyle çalışır. Canlı dünya bunlara isteğe bağlı güncel hava ve gerçek saati ekler. Aynı coğrafyada kurgusal hava veya kayıtlı sinematik zaman kullanılabilir.

- İlk sürümde elle enlem, boylam, kuzey, yerel metre ölçeği, düşey referans, UTC başlangıcı ve zaman dilimi tanımla. Konumu güneş yönü ve takvimle ilişkilendir. Dünya başlangıcını çift duyarlıkla sakla, sahnede yerel metre kullan.
- Önce yerel yükseklik haritası, arazi örtüsü ve nehir çizgilerini içe aktar. Koordinat sistemi, piksel hizası, yükseklik birimi, veri boşluğu ve kaynak tarihi doğrulansın. Mutlak yüksekliği yerel Y değerine dönüştürürken atmosfer ofsetini bir kez uygula.
- İklim normalleri ile anlık ölçümü ayrı al. Ölçüm istasyonu yüksekliğini kaydet. Yerel sıcaklığa ikinci kez deniz seviyesi düzeltmesi uygulama. Düşük çözünürlüklü hava verisini parsel düzeyinde ölçüm gibi sunma.
- Sağlayıcı seçimi sonraki aşamada kapsama, lisans, atıf, yeniden dağıtım, kota ve çevrimdışı kullanım ölçütleriyle yapılır. Konum paylaşımı açık seçim gerektirir. Anahtarlar RTP ve oyun paketine girmez.
- Ağ işlemleri arka planda yürür. Kaynak zamanı ve son başarılı veri görünür. Kesintide son geçerli kayıt, ardından yerel profil kullanılır. Ani sıçramalar yumuşatılır. Sinematik tekrar için zaman damgalı girdileri dondur. Player çevrimdışı açılabilir.

## Aşamalar ve kabul ölçütleri

| Sıra | Teslim | Geçiş testi |
|---|---|---|
| 1 · Ortak sorgu | Dünya profili, saat, konum, alan keşfi, salt okunur nokta inceleyici | Bir vadide beş ölçüm, eksik alan ve dönüşmüş arazi. Atmosfer rakımı yalnız bir kez uygulanır. Eski RTP aynı açılır. |
| 2 · Biyom | Tür profilleri, yoğunluk önizlemesi, bağlı Foliage katmanları | Dere, çayır ve dağ geçişi. Sabit tohum, kilit, iptal, geri alma ve yeniden yükleme doğrulanır. |
| 3 · Üretim | TreeGen varyasyon havuzu, taç rekabeti, bölgesel tarifler, kalite paketleri | Aynı yerleşimle Game ve Cinematic karşılaştırılır. Karo sınırlarında çift ağaç oluşmaz. |
| 4 · Coğrafya | Yerel harita içe aktarma, iklim normalleri, güneş ve takvim | Bilinen kontrol noktalarında yatay ve düşey hata raporlanır. Kurgusal sahne haritasız çalışır. |
| 5 · Habitat | Kaynak haritaları, bir tozlayıcı ve bir otçul için uygunluk ve etkinlik | Yağmurda uçuş azalır, yuvalar ve ağaçlar sabit kalır. Erişilemeyen su elenir. |
| 6 · Canlı dünya | Hareket ve temsil bütçeleri, isteğe bağlı güncel hava, kayıt ve tekrar | Ağ kesintisi, zaman atlama, yakın/uzak nüfus ve Studio/Player tekrar testi geçer. |

Her aşamada tek çekirdek servis UI, Python ve IPC tarafından çağrılır. Önerilen işlemler ecosystem.describe, sample, preview, apply, cancel, bake ve habitat.sample. Bunlar taslaktır. Önizleme girdi sürümünü taşır, eski önizleme uygulanamaz. RTP profil ve bağlantıları kaydeder, türetilen önbellek yeniden üretilebilir. Eksik sağlayıcı ve model hataları katman bazında bildirilir.

Her teslimde dar ve geniş panel, UI ölçeği, klavye, fare, işlem iptali, eski proje ve çevrimdışı açılış sınanır. Üretim süresi, güncellenen karo sayısı, benzersiz mesh, instance, RAM/VRAM ve CPU/GPU kare maliyeti ölçülür. Android için çevrimdışı paket ve düşük bütçeli temsil korunur. Her Vegetation aşamasında TreeGen katkı kaydı güncellenir.

## İlk uygulanacak örnek

Yeni ve bağımsız bir test arazisinde dere yatağı, kıyı, çayır, ağaç sınırı ve zirve seç. Önce noktaların ortak raporunu göster. Sonra yalnız kıyı söğüdü, çayır otu ve dağ çamı için önizleme üret. Yağmuru değiştirince yerleşim özeti aynı kalmalı. Dere yatağı taşınınca yalnız ilgili karolar güncellenmeli. Bu örnek tamamlanmadan canlı veri sağlayıcısı veya tam hayvan simülasyonu gerekmiyor.
