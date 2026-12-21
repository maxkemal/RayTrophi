# TreeGen Studio katkı takibi

21 Aralık 2026 · samg-coder, açacağımız PR’ları incelemeye açık olduğunu iletti.
Her VEG aşamasında bu listeyi gözden geçir. İlk karşılaştırma tabanı ProcThreeTree
v2.20.0. Katkı hazırlarken güncel upstream sürümünü ve commit kimliğini ayrıca kaydet.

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
