# RoadValley · F9b T0 doku tahsisleri

16 Aralık 2026 · RTX 3060 · Vulkan SDK 1.3.275.0 · x64 Release Player 23.31
(SHA-256 7270a849a032ae17ee763c55ce37b555ab17efd4cb98575ece5130445a86cdb9).
Asıl son_sinyal_roadwalley/RoadValley.rtp, 1920×1080, continuous, pacing 30, HUD kapalı.
Sahne özeti ve paket CRC değeri [JSON](ROADVALLEY_TEXTURE_T0.json) içinde.
[CSV](ROADVALLEY_TEXTURE_T0.csv) her canlı VkImage için bir satır içerir.
Aynı özelliklere sahip ayrı tahsisler ayrı satırlardır.

## İki bağımsız başlangıç

| Kapsam | Adet | A bayt | B bayt |
|---|---:|---:|---:|
| Tüm uygulama görüntüleri | 83 | 2939498496 | 2939498496 |
| Örneklenebilir görüntüler, toplamın alt kümesi | 79 | 2918658048 | 2918658048 |
| Malzeme sayfaları, toplamın alt kümesi | 45 | 2572850688 | 2572850688 |
| VFX atlası, arka plan ve alan, toplamın alt kümesi | 3 | 131383296 | 131383296 |
| Ayrı tutulan VFX yükleme tamponu | 1 | 113246208 | 113246208 |

Ölçüm noktası RTVFX002 kopyasını taşıyan komut tamponunun ilk başarılı vkQueueSubmit çağrısıdır.
İlk sunum daha erkendir. Adreslerden bağımsız sıralanan bütün görüntü satırları iki çalıştırmada eşleşti.
Otomatik betikle yapılan iki ek başlangıç da aynı CSV ve JSON dosyalarını bayt bayt üretti.
vkCreateImage özellikleri, vkBindImageMemory bağı, vkAllocateMemory boyutu ve fiziksel bellek
türü eşleştirildi. Serbest bırakılan kaynaklar düşüldü. Paylaşımlı veya ofsetli görüntü tahsisinde
araç durur. Swapchain, tamponlar, CPU belleği ve sürücü giderleri toplam dışındadır.
Örneklenebilir küme bazı render hedeflerini de içerir. Bu sayılar tüm süreç VRAM kullanımı
veya tepe tüketimi için kullanılamaz. Aktarım özeti yalnız canlı, host görünür, salt aktarım
tamponlarını kapsar. Ayrı bir readback tamponu bu grupta gözlenmedi.

## Sayfalar ve VFX

23 RGBA8 sRGB sayfası 1088640512 B, 17 RGBA8 UNORM sayfası 1182220288 B,
5 R8 UNORM sayfası 301989888 B. BC4, BC5 ve BC7 sıfır. Sayfalar bu sürümün
vkCmdCopyImage hedefi, kullanım bitleri ve formatıyla tanındı. 523 katmandan 468'ine
kopya kaydedildi. Her hedef katmanda 0 ile son mip arasındaki tüm seviyeler görüldü.
CSV copy_indices bu hedeflerin sıfır tabanlı listesidir. 55 ek kapasite katmanı zaten tahsise
dahildir. Descriptor görünürlüğü, kaynak adı ve normal/maske gibi malzeme rolleri bu kayıttan
çıkarılamaz. 45 fiziksel sayfanın 32 yuvalı viewport tablosuna eşlemesi ayrıca incelenmeli.
T1 öncesi yalnız format üzerinden kayıplı dönüşüm kararı verilmemeli.

RTVFX002 28 B başlık, 256 kare kenarı, 48 kare, 3 yatay varyant, format 0, flags 2.
CRC32 kontrolü başarılı. Lineer RGBA8 atlası 768×256, 144 katman, tek mip, 113246208 B.
Arka plan RGBA16F 17694720 B ve 44³ alan 442368 B. Bunlara staging eklendiğinde
mevcut VFX sayacı 244629504 B açıklanır. Dosya 113246236 B. Bu iki değer de görüntü
toplamına eklenmez. Henüz BC7 kalite veya Android cihaz ölçümü yapılmadı.

## Tekrar

Depo kökünde, mevcut Player kapalıyken ve VULKAN_SDK tanımlıyken çalıştırın.

~~~powershell
python -B scripts/test/roadvalley_texture_capture.py --live
~~~

Betik iki ayrı Player çalıştırır. Geçici api_dump metinlerini siler. Çıktılar
docs/dev/.captures/T0.csv ve T0.json altında kalır. Vulkan SDK metin biçimi, tek cihaz,
mevcut RGBA8 paket ve atlasın hemen ardından oluşturulan 1080p arka plan varsayılır.
Sahne ve paket ölçüm boyunca sabit kalmalıdır. Ham kayıtları çevrimdışı karşılaştırmak
için roadvalley_texture_inventory.py A.txt B.txt --out docs/dev/.captures/T0 kullanılır.
Katman kaydı süreleri etkilediği için bu çalıştırmalar performans kıyasına uygun değildir.

## T1 · Sayfa sınırı ve doğrulama

VulkanMaterialTextureStorage.cpp içinde tam sıkıştırma öncesi yerleştirme, dokuları
format, boyut ve mip sayısına göre gruplar. Büyük gruplar önce gelir.
pageDescriptorImages yalnız ilk 32 sayfayı bağlar. refFor, 0–31 aralığında sayfa ve
katmanı paketler. Diğer sayfalar için referans tablosuna kNoTexture yazılır.
45 sayfalık durumda 13 sayfa bu viewport tablosundan erişilemez. Hangi materyallerin
etkilendiği T0 kaydından belirlenemez. BC formatları grup sırasını ve sayısını değiştirebilir.
Descriptor sınırı ve shader ABI aynı kaldı.

1. Studio ve Player x64 Release artımlı derlemesi yapın. Mevcut Bake Texture Cache
   komutuyla asıl RoadValley için yeni DDS zincirlerini üretin. Eski tek seviyeli
   kayıtlar kullanılmaz. BC7 tam mod araması bake süresini uzatabilir.
2. Studio'yu kapatıp yukarıdaki çift Player ölçümünü çalıştırın. Yeni JSON içinde
   page_formats, page_layers ve gpu_bytes alanlarını T0 ile karşılaştırın. Her BC
   sayfasında mip sayısı en büyük boyutun bit uzunluğu olmalı. Örneğin 2048 için 12.
   Yükleme boyutu değişen önizlemelerde ve desteklenmeyen formatlarda ham yol korunur.
3. Aynı kamerada yol çizgileri, uzaktaki bitki alfa kenarları, normal haritaları,
   metal ve pürüzlülük kanallarını bake öncesiyle karşılaştırın. Günlükteki
   over_viewport_budget değerini de kontrol edin. Eksik materyal veya görünür
   kalite kaybı varsa görsel kabul vermeyin. RTVFX002 atlası hâlen lineer RGBA8.

Çevrimdışı sözleşme testi için `python -B scripts/test/test_texture_bc_mip.py` çalıştırın.
Bu test DDS örneklerini, 45 sayfanın boyutlarını ve kaynak bağlantılarını denetler.
Windows kodlayıcısını ve GPU yüklemesini çalıştırmaz.

## Windows BC4/BC5/BC7 bake · 17 Aralık 2026

Studio x64 Release artımlı derlemesi yeterlidir. Geçerli CPU DDS dosyaları korunur.
GPU yolunu sınamak için ayrı bir klasöre kaydedilmiş proje kopyasında, henüz
cache kaydı bulunmayan bir 2048×2048 albedo ile Bake Texture Cache çalıştırın.
Günlükte `D3D11 BC7 active` ilk doğrulanmış GPU seviyesini gösterir. Aynı projede
ikinci bake geçerli kayıtları kullanır. Soğuk bake sürelerini karşılaştırırken
aynı kaynakları ve boş test cache'lerini kullanın.

Windows varsayılan donanım adaptöründe D3D11 feature level 11.0 gerekir.
4×4 bloklara tam oturan, en az 16.384 piksellik BC7 seviyeleri GPU adayıdır.
Diğer BC7 seviyeleri CPU'da kalır. BC4 ve BC5 tüm seviyelerde GPU kullanır.
Hizasız kenarlarda yalnız geçerli pikseller hata hesabına katılır. İki bake çalışanı
tek GPU bağlamını sırayla kullanır. Aygıt veya GPU kodlama hatası mevcut zinciri
CPU'da yeniden üretir. Aygıt kaybında süreç yeniden başlayana kadar CPU kullanılır.
CPU iş parçacığı sınırı yoktur. Mip üretimi CPU'da kalır. Günlükte gpu_mips,
cpu_mips ve gpu_retries başarılı zincirin dağılımını gösterir.

Her GPU seviyesi açılıp kaynak RGBA8 ile aynı renk uzayında karşılaştırılır.
Başlangıç eşikleri 0–255 ölçeğinde RGB RMS 10, alfa RMS 4 ve mutlak alfa hatası 32.
Aşımda GPU alfa ağırlığını 1'den 19'a çıkararak ikinci bir BC7 adayı üretir.
Compute shader her blok için iki adayı karşılaştırır. Birleşik sonuç hâlâ sınır
dışındaysa DDS yazılmaz, kaynak korunur ve günlükte dosya adı gösterilir.
Arayüzdeki ilerleme sayacı işlenen öğeleri sayar. Bir sonraki bake bu kaynağı
tekrar deneyebilir. Eşikler CPU ile eşdeğer kalite
garantisi vermez. Ağaç kenarları ve uzaktaki yüzeyleri aynı kamerada doğrulayın.
Vulkan DDS okuma yolu, Android geri dönüşü ve viewport shader arayüzü aynı kaldı.
Windows compute shader'ını tek başına derlemek için
`python -B scripts/compile_texture_bc45.py`, donanım testi için
`python -B scripts/test/test_texture_bc_gpu.py -v` çalıştırın.
