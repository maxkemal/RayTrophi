# H1 · RayFusion yakın alan GI

Varsayılan kapalı. Derleme 36 için C++ ve shader değişiklikleri birlikte denenmeli.
Önceki sürümün filtre süresi temporal geçişi de içeriyordu. Yeni sürümde
`viewport.frame_timings` içindeki `screen_gi_temporal` ve `screen_gi_filter`
değerlerini toplayarak karşılaştırın. İzleme ayrı olarak `screen_gi_trace` altında.

## Davranış

- Işın bütçesi, izleme ızgarasındaki piksel sayısının yukarı yuvarlanan yarısı
  ile örnek sayısının çarpımıdır. 840 × 473 ve tek örnekte üst sınır 198.660.
  Geçersiz yüzeyler ışın üretmez. Bu sayı GPU süresini göstermez.
- Varsayılan 2,5 m. Eski ayarlar okunur. Etkin sınır near_distance, max_distance
  ve 3 m değerlerinin en küçüğüdür. Başlangıç ofseti bu bütçeye dahildir.
  Eski 9001–9005 tanı kipleri uzak ışını açamaz.
- Son %20'de temas ağırlığı yumuşak şekilde azalır. Iskalar üç kademeye kadar
  mevcut probe alanından okunur. Kapsanmayan payı malzemenin mevcut probe ve
  ortam yolu tamamlar. Yakın açıklık yalnız ortam kısmına uygulanır.
- İsabetler malzeme yayımını ve probe önbelleğini okur. Ayrı güneş, gök ve
  emissive NEE sorguları kaldırıldı. Küçük yayıcılar ve önbelleksiz kapalı
  alanlarda parlaklık kaybı özellikle kontrol edilmeli.
- Geçmiş ve aynı yüzeydeki komşular eksik örnekleri tamamlar. Hareketli yaprak
  için özel kimlik yok. Yakın konumda değişen normal ve düzlem hatası geçmişi
  kısaltır. Yeni açılan yüzeyler için derinlik ve konum denetimleri korunur.
- `mean_sky_visibility` artık yerel açıklıktır. `far_ray_fraction` sıfır kalmalı.
  Filtre 8 × 8 grup başına 12 × 12 ortak bellek alanı kullanır. Aykırı parlak
  örnek yoksa ikinci toplama turunu atlar.

## Canlı kabul · Claude

1. Trail, RTX 3060, 1680 × 945, yarım çözünürlük, tek örnek. Aynı kamera,
   pozlama, probe ve TAA ayarlarıyla önce rüzgâr kapalı, sonra açık ölçün.
   Her durumda GI kapalı ve açık için aynı ısınmayı ve örnek süresini kullanın.
   Her koşulda sayaçları sıfırlayın. GPU ölçümü yoksa sıfır olarak kaydetmeyin.
2. Mud ve forest için toplam GPU kare süresi farkını, üç ayrı geçişi ve
   sabit kamera ardışık kare farkını kaydedin. Ek süre en çok 6 ms, hedef
   4 ms. Temporal ve filtre toplamı en çok 1,5 ms. Kare farkı aynı rüzgâr
   koşulunda GI kapalı değerin en çok 1,3 katı olmalı.
3. Sabit tohum ve aynı animasyon anında kapalı görüntüyü önceki kapalı
   referansla piksel piksel karşılaştırın. Hareketli kamerada yaprak izleri,
   ince dallar, toprak teması, probe sınırları, 115 m kamera sıçraması,
   probesuz ortam ve yeni açılan yüzeylerde dama, dikiş ve çift kararmayı inceleyin.
4. Gerçek sonuçları eşik aşımı dahil panoya yazın. Çevrimdışı kontroller
   görüntü kalitesini veya hız hedeflerini doğrulamaz.
