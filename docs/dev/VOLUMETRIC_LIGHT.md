# Işık hacmi: gölge gören sis, toz ve tanrı ışınları

> **Durum:** AKTİF — 2026-12-25: parti V1 kaynakta (C++ derlemesi bekliyor, canlı bakılmadı). Su altı ve akarsu paketleri panoda (S1–S3).

## Neden

Raster görünümün sisi (`atmosphere_aerial_froxel.comp`) güneşi **gölgesiz** topluyordu ve ilk dilimi 62,5 m idi.
Ağacın ya da duvarın arkasındaki hava hiç kararmadığı için hüzme oluşamıyordu. Stüdyodaki God Rays yalnız ışın
izlemede çalışır, piksel başına gölge ışını atar ve bulutlu sahnede kapalıdır; oyuna taşınmaz.

**Karar:** hüzme, görüntünün üstüne eklenen bir efekt değildir. Havanın kendisi gölgeyi görür; hüzme gölgeler
arasında aydınlık kalan havadır. Tek ortam, tek ışık.

## Nasıl

| Parça | Dosya |
|---|---|
| Izgara 160×90×64, 0–250 m, karesel dilim (6 cm … 7,8 m) | `volumetric_light_common.glsl` |
| 1. geçiş: hücre başına saçılım + sönüm (hava, yükseklik sisi, toz; güneş kademeleri, bulut gölgesi, ay) | `volumetric_light_scatter.comp` |
| 2. geçiş: önden arkaya toplam | `volumetric_light_integrate.comp` |
| Vulkan tarafı, tek örnek | `Viewport/VolumetricLight.{h,cpp}` |
| Ayarlar (projede `light_volume`) | `Atmosphere/VolumetricLightSettings.{h,cpp}` |
| Birleştirme | `raster_post.comp` `sampleHaze` |
| IPC / Python / panel | `world.light_volume.get/set`, `rt.world.light_volume`, World paneli "Light Volume" |

- **Çift sayım yok.** Hacim, sis ızgarasının ilk 250 m'sinin YERİNE geçer; ötesinde ızgaranın yalnız kalan kısmı eklenir.
  250 m, ızgaranın tam bir dilim sonudur (`afSliceEndDepth(1)`); `VL_RANGE` değişirse başka bir dilim sonu seçilmeli.
- **Aynı ışık.** Kademeler ve bulut gölgesi suyun kullandığı çözücüden gelir (`resolveWaterSky`).
- **Gürültü.** Hücre başına kare başına bir örnek, önceki kareden %92 taşınır; geçmişi olmayan hücre dört örnek alır.
- **Heterojenlik.** `patchiness` sisin ortalamasını koruyarak öbekler; bulutla aynı rüzgâr kaymasını kullanır.

## Bilinen sınırlar

- Hüzme güneş gölgesinin menzili kadar uzanır (`shadow_distance_m`, RoadValley'de 80 m). Sırtların vadiye attığı
  büyük hüzme için arazi yüksekliğinden uzak gölge gerekir → **V2**.
- Yerel sis ve yağış (`cloud_scene`) hâlâ kendi ışığını kullanır, hacimdeki ağaç gölgesini görmez → **V2**.
- Bulut gölgesi yalnız ilk 250 m'ye işler; ötesindeki sis eskisi gibi bulutsuz aydınlanır.
- Lambalar hacmi aydınlatmaz (far, el feneri) → **V3**.
- Işın izleme aynı kalır; iki görünüm hüzmede birebir aynı değildir.
- Süre ayrı aşama değil, `aerial_froxel` içinde görünür. Ölçüm: `scripts/test/rt_light_volume.py`.

## Toz ve sis ayrımı (25 Aralık 2026, kullanıcıyla kararlaştırıldı)

- **Sis** mesafe ve hava içindir, bütün sahnededir. **Toz** hüzmeyi göstermek içindir ve güneş gölge menzilinde biter.
- Yoğun toz yerine az toz + yüksek `dust_gain`: varsayılan 0,001 ve 3 (kullanıcı kararı: hüzmeler kendiliğinden açık). Kaydında `light_volume` olmayan proje bunu alır; 0 kaydetmiş proje tozsuz kalır. `dust_height_m` 0 olduğu için yüksek arazide toz seyrelir (y = 100 m'de %13).
- **Sıradaki adım (yapılmadı):** toz yoğunluğunu scatter ağaç sıklığından çıkarmak (orman yoğun, açıklık temiz); bina içi için elle konan alan. C++ ister.
