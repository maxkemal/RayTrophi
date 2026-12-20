# Dinamik isabet boyası

## Bütçe ve kapsam

PC için varsayılan sınırlar 128 etkin yüzey ve 384 MiB. Android başlangıç değerleri 24 ve 64 MiB. Her iki sınır da uygulanır. Bu profil değerleri performans ölçümü bekliyor. Bir oturumda 4096 adede kadar isabet yüzeyi tanımlanabilir. RTP ilk 24 kaydı `surfaces`, kalanları `additional_surfaces` içinde saklar. 40 yüzey sınırı olan eski Player yeni NPC10 dosyalarında boya bölümünü reddeder.

Her yüzey özel bir malzeme kullanır. Yüklemede CPU geometrisi, katmanlar ve malzeme dokuları hazırlanır. İlk geçerli yerel iz GPU sayfası ister. Kaynak hesabı her piksel için 120 bayt, her karo için 64 bayt ve sayfa başına 64 KiB ayırır. Bu hesapla 512² boyutunda 12 sayfa veya 1024² boyutunda 3 sayfa varsayılan PC bütçesine sığar. 128 küçük sayfa da sığabilir. `estimated_vram_mb` etkin isabet simülasyonu tamponları için ayrılan tahmini paydır. Malzeme dokuları, diğer ıslak boya tuvalleri, sürücü ek yükü, aktarım tamponları ve CPU belleği ayrıca ölçülmelidir.

## Yüzey ömrü

- `SurfaceImpactPaint.cpp` sahne kayıtlarını tutar. `ImpactResidency.h` her kayıt için ayrı bir GPU sayfası yönetir. Sayfa değişiminde komşuların atlası yeniden kurulmaz.
- `ImpactResidencySchedule.h` kamera ile son temas noktasının güncel dünya konumu arasındaki uzaklığı saniyede dört kez örnekler. 45 m dışındaki yüzey son temastan bir saniye sonra dondurulabilir. 30 m içine dönerse bütçede yer olduğunda geri yüklenir. Alan daraldığında uzak, kurumuş ve daha eski sayfalar öncelikle çıkarılır. Kuyruktaki izler ön yüklemeden önce işlenir.
- Simülasyon adımı başına en fazla bir sayfa açılır ve iki isabet sayfası güncellenir. Daraltılan bütçeye geçiş kademelidir. Kuyruk yüzey başına 128 iz alır. Sonradan bütçesi düşürülen bir sayfanın kabul edilmiş izleri tekrar yer açılana kadar bekler.
- `ImpactResidencyTransfer.h` renk, ıslaklık, etkin karo ve çıktı verilerini gecikmeli GPU okumalarıyla alır. Sıkıştırma için aynı anda bir CPU işi yürütülür. Ekrandaki son görünüm tutulur. Dondurma sürerken yeni iz gelirse işlem iptal edilir. Donmuş durum oturuma aittir. Proje açma ve boya sıfırlama işlemleri bu geçmişi temizler.
- Sayfa kurma, kapsama ölçümü, geri yükleme ve gecikmeli okuma başarısız olursa kullanılan eşzamanlı yol kare süresini artırabilir. Vulkan hesaplama desteği gerekir. Android'de tek sayfa bütçeyi aşarsa daha küçük bir kaynak çözünürlüğü seçilmelidir.

## API ve doğrulama

Python üzerinden `rt.viewport.configure_texture_streaming(impact_pool_capacity=128, impact_pool_budget_mb=384, impact_pool_lru_recycle=True)` çağrısı ile Player IPC `viewport.configure_texture_streaming` aynı yapılandırmayı kullanır. Kapasite 8–128 ve bütçe 32–2048 MiB aralığında olmalıdır. Geçersiz değerler uygulanmadan reddedilir.

`viewport.texture_streaming_status` yanıtındaki `impact_paint_pool` alanında `registered_slots`, `active_slots`, `frozen_slots`, `pending_hits`, `estimated_vram_mb`, `total_hits`, `recycled_count`, `restored_count` ve `deferred_count` izlenir. Son sayaç bekleme durumlarını sayar. Tek iz birkaç adım bekleyebilir. `impact_paint_page_exceeds_budget` tek sayfanın sınırı aştığını, `impact_paint_pool_full` geri dönüşüm kapalıyken yer kalmadığını, `impact_paint_queue_full` iz kuyruğunun dolduğunu bildirir.

## RoadValley kabulü

1. Windows x64 Release Player ve Studio derlemesinden sonra yeni Player'da `RoadValley_NPC10.rtp` aç. Eski Player'a yükleme. Ana `RoadValley.rtp` değişmedi.
2. Ayrı terminalde `python -B scripts/test/check_impact_pool_api.py --live` ile 46 kayıt, on bağımsız NPC haritası ve limitleri denetle.
3. Temiz test turunda `python -B scripts/test/roadvalley_npc_impact_ipc.py --live` çalıştır. Yapay olaylar NPC canını ve yüzeyleri değiştirir. Betik bütçeyi 64 MiB'a indirir, dondurma ve iz kapsamını denetler, bütçeyi geri alır ve yeni temasla geri yüklemeyi sınar. Test turunu sonrasında yeniden aç.
4. İç mekândaki altı yüzeyden birinde iz bırak. 45 m dışına çıkıp donmuş sayısını izle. 30 m içine döndüğünde izin rengini ve konumunu karşılaştır. Sınır çevresinde hızlı ileri geri harekette gereksiz sayfa değişimi olmamalı. İlk izde, dondurmada ve geri dönüşte kare süreleri ile gerçek GPU belleğini kaydet.
5. Aynı derlemede `python -B scripts/test/roadvalley_npc_snow.py --duration 15` ve [NPC davranış planındaki](ROADVALLEY_NPC_PLANI.md) kontrolleri çalıştır.

## 16 Aralık 2026 canlı Player sonucu

11.44 x64 Release, dış IPC, RoadValley_NPC10 ve ses için NPC10_sound kullanıldı.

| Kontrol | Ölçüm |
|---|---|
| Sahne | 13 NPC, 10 dış nöbetçi, 46 kayıt, 10 özel gövde dokusu, 24 örnekte animasyon hatası yok |
| Kalabalık | 15 saniyede 124 örnek, dış nöbetçilerde aynı yükseklikte sıfır mesafe ihlali. Ayrı kar testinde bir adımda en çok 39 hareket önerisi reddedildi |
| Kar | 15 saniyede 134 alan güncellemesi, 114 yeni iz, 11 bağlı nesne hariç tutuldu. Paket 65.216 bayt |
| Ses | İki tekrarda da 10 duyan, 1 araştırmacı (04), 9 hareket eden. İç nöbetçi ortak sesi de duydu. İkinci test artık görevine dönmesini bekliyor. Arama ve dönüş geçti |
| Görsel bellek | 06 görüş kaybı sonrası konumu 0,56 s korudu. Seyrek örneklemede bazı konum değişimleri görüldü. Daha sık örnekli 10 saniyelik tekrarda 1.242 ardışık görünmez durum karşılaştırmasında değişim gözlenmedi |
| Paint | 384 MiB hedefte 10 etkin sayfa 300,78 MiB. 64 MiB hedefte 2 etkin sayfa 60,16 MiB, 8 donmuş. Yeni temasla 8 geri yükleme ve on yüzeyde boya kapsamı. Kuyruk boşaldı |
| Altı oda | Ses sahnesinde gerçek üçgenlerden seçilen altı noktada 19–68 boyalı piksel. 45 m dışında altı yüzey de donduruldu |

İkinci bütçe daraltmasında Windows süreç sayacı 3.644,6 MiB'dan 3.327,5 MiB'a indi. Tüm Player belleği dahil. Öncesinde 3 saniyede 43,8, geçişi içeren 6 saniyede 43,4 gönderilen kare/sn ölçüldü. Kısa örnekler performans garantisi vermez. 30 m mesafe ile otomatik geri dönüş, piksel düzeyinde görsel eşleşme ve karın ekrandaki görünümü incelenmedi.

**Açık devriye sorunları.** Sakin ses sahnesinde ilk nöbetçi, 01 ve 05 için son yol noktası ayak konumuyla çakışırken gerçek hedef 0,48–0,53 m uzakta kaldı. Varış eşiği 0,45 m. 07 iki tekrarda da başlangıçta kaldı. XZ (16, 30) noktasında ayak yüksekliği −0,18 m, navigasyon örneği +0,85 m. Ayrı bir geçişte son yol noktası ile gerçek hedefi ve 07 başlangıç desteğini kontrol et. Motor ve RTP dosyaları bu test sırasında değiştirilmedi.
