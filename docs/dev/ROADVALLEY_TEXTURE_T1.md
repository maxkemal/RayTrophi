# RoadValley T1 · 17 Aralık 2026

RTX 3060, x64 Release Player 00.25, 1920×1080, continuous, pacing 30, HUD kapalı.
Player SHA-256 `bccc9c42f12a8712c4e3fa1a1b7d10ae963ab4059aef95c80913ce0e0b2d04d1`.
Asıl RoadValley.rtp ile iki açılış ve aynı klasörde ayrı proje anahtarıyla iki kontrol açılışı
yapıldı. Kontrolde .rtp, .bin, .shared ve .aux.json dosyalarının birebir aynı olduğu
doğrulandı. Her çiftte adreslerden bağımsız tahsis ve descriptor kayıtları eşleşti.
Kontrol CSV'si önceki [T0](ROADVALLEY_TEXTURE_T0.md) ile bayt bayt aynı çıktı.

| Ölçüm | Cache yok | Cache var |
|---|---:|---:|
| Uygulamanın Vulkan görüntü tahsisleri (B) | 2.939.498.496 | 1.396.850.176 |
| Malzeme sayfaları (B) | 2.572.850.688 | 1.030.202.368 |
| Fiziksel sayfa | 45 | 52 |
| Bağlı sayfa | 32 | 32 |
| Bağlı sayfalara kopyalanan katman | 455 | 445 |
| Tablo dışında kalan katman | 13 | 23 |

İlk RTVFX002 yükleme gönderiminde tasarruf 1.471,18 MiB. Görüntülerde %52,48,
malzeme sayfalarında %59,96. Sayfalar görüntü toplamına dahildir. 108 MiB VFX staging
hariçtir. Bu ölçüm tüm süreç VRAM kullanımı veya GPU kare süresi değildir.

| Format | Sayfa | Katman | Tablo dışında | MiB |
|---|---:|---:|---:|---:|
| BC4 UNORM | 6 | 123 | 0 | 168,44 |
| BC5 UNORM | 7 | 73 | 2 | 187,50 |
| BC7 sRGB ve UNORM | 19 | 171 | 15 | 210,43 |
| RGBA8 sRGB ve UNORM | 20 | 101 | 6 | 416,11 |

411 DDS başlığı ve veri uzunluğu kontrol edildi. Vulkan'da 367 BC yüklemesinin
3.930 mip bölgesinde boyut, blok ofseti ve 1×1'e kadar seviye sayısı doğrulandı.
168 BC7 sRGB, 3 BC7 lineer. 468 katmanın sayfalara kopyaları eksiksiz.
Diskteki DDS sayısı sahnede kullanılan benzersiz doku sayısını göstermez.

Ölçüm noktasına kadar en son bağlanan 32 girişli grafik tablosunda binding 1
için görüntü, array view, mip aralığı ve sampler maxLod kontrol edildi.
BC7 lineer sayfaların üçü de dışarıda. Bu, 23 katmanın bu tablo üzerinden
erişilemediğini gösterir. Görünür materyal sayısı ve görsel etki ölçülmedi.

Cache ile [özet](ROADVALLEY_TEXTURE_T1.json), [görüntüler](ROADVALLEY_TEXTURE_T1.csv)
ve [yuva dağılımı](ROADVALLEY_TEXTURE_T1_bindings.json).
Kontrol için [özet](ROADVALLEY_TEXTURE_T1_control.json),
[görüntüler](ROADVALLEY_TEXTURE_T1_control.csv) ve
[yuva dağılımı](ROADVALLEY_TEXTURE_T1_control_bindings.json).
İki ham Vulkan kaydını karşılaştırmak için
`python -B scripts/test/roadvalley_texture_bindings.py A.txt B.txt bindings.json`.

## 64 sayfa düzeltmesi · 17 Aralık

Yukarıdaki ölçümler 32 yuvalı eski sürüme aittir. RTX 3060 üzerinde 00.36 Player
günlüğü başlangıçta 52/64, oyun sırasında 54/64 ve 55/64 sayfa gösterdi.
Tümünde over_viewport_budget=0. Aynı materyal özellikleri korunurken iki yeni
sayfa sayısına özel pipeline derlemeleri 2662 ve 2700 ms sürdü. Son kaynak
değişikliği geniş PC yolunda 64 sayfayı baştan etkinleştirir. Özellik maskesi
değişirse yeniden derleme hâlâ mümkündür.

PC için shader aşaması ve set başına en az 78 sampler ve örneklenebilir görüntü,
ayrıca aşama başına 100 kaynak gerekir. Altında mevcut 32 yolu ve yerleşim
kontrolü korunur. Android 32 kullanır. PC için dokuz shader çiftini birlikte
yenilemek üzere compile_shaders.ps1 -MaterialPagesOnly kullanılır.

Son değişiklik sonrası Player kabulü için x64 Release artımlı derlemede aynı
RoadValley testini tekrarlayın. İlk MaterialSpec satırında tex_pages=64,
TexturePages satırlarında capacity=64 ve over_viewport_budget=0 beklenir.
52→54→55 geçişi kendi başına MaterialSpec rebuild üretmemeli. Canlı Vulkan
kayıtlarında denetim betiği her dolu sayfanın bağlı olduğunu doğrular.
