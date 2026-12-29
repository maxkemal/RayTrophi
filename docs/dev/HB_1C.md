# HB-1c · Rendered prob alanı

> **Durum:** AKTİF — kod teslim, canlı kabul derleme 43 sonrası

`render.set_settings` üzerinden `indirect_source=probe` seçildiğinde RT
adaptörü kendi `MaterialPreviewProbeResources` alanını hazırlar. Sahip ve
tampon çifti aynı adaptörde doğrulanır. Bağlama 48/49 için bu çift yalnız
kendi VulkanDevice anahtarına kaydedilir. İlk kayıt seçilmez. Aynı adaptörde
yayımlanmış bir RayFusion alanı varsa Player da o alanı okur. Alan hazır
değilse iki bit de kapalıdır. Vulkan bağlamaları mevcut material SSBO'yu
erişilmeyen yedek olarak kullanır. Yeni bir boş tampon ayrılmaz.

## İş ve ölçek

- İki adet 8×4×8 pencere kamera ile kayar. Aralıklar 1,5 ve 6 dünya birimi.
  Her RT karesinde 16 prob × 64 yön izlenir. 32 karede 512 yuva taranır.
  Yuva koordinat etiketi eski dünya hücresini reddeder. Eşleşmeyen veya
  henüz boş hücrelerden aydınlatma alınmaz.
- Ayrı RT alanı 528 × 64 × 32 + 160 = 1.081.504 bayt GPU verisi kullanır.
  İlk 512 paket alan, son 16 paket o karenin ara sonucudur. Pasif kipte
  bu ayrım ve iki ek GPU çağrısı yoktur. Kapatılırken önce uçuşta olan
  kullanımlar beklenir. Bağlama özeti yeniden oluşturulur.
- Aynı komut tamponunda önce ikincil yüzey ışınları, sonra kosinüs integrali,
  ardından kamera geçişi çalışır. Aralarında Vulkan bellek bariyeri vardır.
  TLAS, malzemeler, ışıklar ve gökyüzü RT hattına aittir. Prob ışınları
  hacim yürüyüşünü atlar. Sabit gelen radyans L için E = πL ve kamera
  katkısı throughput × E / π olur. Pozlama tekrar uygulanmaz.
- Yalnızca kamera raygen programı ve bu programa özgü include dalları
  değişir. C++ 43 ile birlikte güncel raygen.spv kullanılmalıdır.
  Eski raygen yeni üretim bayraklarını tanımaz.

## Canlı kabul

1. Aynı kamera, ışık, çözünürlük ve örnek ayarında `path` kapalı referansını
   karşılaştırın. İki farklı VkDevice ile doğrulama hatası olmamalı.
2. `probe` ve bir sekmeyle en az 32 kare bekleyin. Trail çamur 30,6 ve
   orman 68,0 ekran referanslarında ±%5, RoadValley iki sekme referansında
   ±%3 hedeflenir. Karanlık iç mekân, duvar kenarı ve hızlı kamera geçişini
   de sınayın. İlk dolumda eksik kapsama ve hareketli ışıkta gecikme olabilir.
3. Sabit 1.024 ışınlık bütçenin ek GPU süresini aynı bir sekmeli path ile
   karşılaştırın. Hedef ≤1 ms. Süre cihazda ölçülmelidir.
4. Probe → path → probe, sahne değişimi ve Player raster/RT geçişinde
   tampon ömrünü, kapalı durumda RT alanının bırakılmasını, descriptor
   yenilenmesini ve aynı cihazda alanın yeniden kullanımını doğrulayın.

Çevrimdışı kontroller için `python -B scripts/test/test_rt_probe_pass.py`
ve `python -B scripts/test/test_restir_r4.py` kullanılır.

## Canlı ölçüm: derleme 43 (Claude, 2026-12-29)

| Durum | Kare | RT |
|---|---:|---:|
| 2 sekme, path | 29,2 ms (34 FPS) | 25,3 ms |
| 1 sekme, path | 15,8 ms (63 FPS) | 10,0 ms |
| 1 sekme, probe | 24,6 ms (41 FPS) | **20,7 ms** |

- **Görüntü RoadValley: GEÇTİ.** Hareketli parlaklık 2 sekmeye göre gündüz +2,6 %, gece +2,0 %, iç −0,3 %.
- **Görüntü Trail: KALDI (sınır ±5 %).** Yakınsamış, yakınsamış referansa göre: çamur 35,3/38,4 (−8 %), orman 68,5/73,3 (−7 %).
- **Maliyet: KALDI.** Prob +10,7 ms; sınır 1 ms. Nedeni ÖLÇÜLMEDİ (alan güncellemesi mi, vuruş başına okuma mı ayrılmalı).
- Varsayılan `path` kalır.
