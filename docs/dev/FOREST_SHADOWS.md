# C19 · Uzak orman gölgeleri

Otomatik gölge ayarındaki büyük rüzgâr bitkileri için yakın güneş kademesi
mevcut davranışı korur. İkinci kademede LOD2, üçüncüde hazırsa dokulu C7
kartı, yoksa LOD2 kullanılır. Elle seçili Near, None ve All ile yerel
ışıkların LOD tercihleri korunur. Sıradan opak çapraz kart seçilmez.

Eski seyrek aralık yolu %25’ten fazla örnek kalırsa kamera listesini kullanır.
Yeni yol 64 dilim içinde görünür örnek aralıklarını birleştirir. Maskeli
örnekler aralığı keser. 64 aralık aşılırsa, sınır kutusu geçersizse veya
hedef geometri hazır değilse mevcut yol geçerlidir. Global tampon kullanılmayan
cihazlarda ve RT_SHADOW_SCATTER_RANGES=0 ile eski yol kullanılır.

Uzak doğrudan çizimlerde kamera sıkıştırma listesi imzaya katılmaz.
Önceki ışık yönünden fark 1 / karo çözünürlüğü içinde kalırken kademenin
matrisi korunur. Kamera sınırı mevcut recenter_fraction ayarıdır. Yakın
ve orta rüzgâr animasyonu korunur. Üçüncü kademedeki doğrudan ağaçlar
rüzgârsız pozda çizilir, yeniden çizimde rastgele bir rüzgâr anına sıçramaz.
Gölge vertex shaderında materialMeta.z=5 bu pozu belirtir. Yeni bağ veya
push constant boyutu gerekmez. Eski shader bu işareti tanımaz.
material_preview_shadow.vert ve material_preview_depth_prepass birlikte derlenir.

## Kabul

scripts/test/forest_shadow_policy.cpp bağımsız C++20 testidir. Vulkan SDK,
source/include ve source/src/Viewport başlık dizinleri gerekir. 10000 örnek,
gizli yuvalar, taşma, kart seçimi, elle seçilen LOD ve güneş eşiği sınanır.

Player 1920×1080 Island vadisinde aynı kamera, ışık, rüzgâr ve grafik ayarlarını
kullanın. Isınmadan sonra dış terminalde aşağıdaki komutu sabit kamera ve
yürüyüş için ayrı ayrı çalıştırın.

    python scripts/test/probe_shadow_cascades.py --player --seconds 12

Önce ve sonra atlas_gpu_ms içindeki medyan, p95 ve kademe başına triangles,
cached, recentered farklarını kaydedin. Başlangıç 7–13 ms ve 34–53 milyon
üçgen, hedef medyan 4 ms altı. Rüzgâr açıkken yakın yaprak hareketini,
kademe geçişinde gölge yoğunluğunu, yavaş dönüşte titremeyi ve ışık yönü
değiştiğinde güncellemeyi gözle kontrol edin. Canlı ölçüm henüz yapılmadı.
