# Gece gökyüzü: ay, yıldızlar, ışık devri

> **Durum:** AKTİF — 2026-12-23, kod ve shader'lar yazıldı, çevrimdışı testler geçti, C++ derlemesi ve canlı test bekliyor.

## Nasıl çalışır
- **Çekirdek** `Atmosphere/NightSky.{h,cpp}`: güneşin o anki yönü, enlem, takvim tarihi ve ayarlardan `NightState` üretir. Ay, güneşten tutulum çemberi boyunca ayrılma açısı kadar uzaktadır; yalnız gök kutbu etrafında döndürmek dolunayın yüksekliğini yanlış verirdi. Kavuşum ayı 29,53 gün, eğiklik 5,1°.
- **Tek ışık:** sahne ışığı değişmez. Vulkan adapter'ı yükleme anında gökyüzü güneşini izleyen (5° içinde) ilk görünür yönlü ışığın yerine kopyasını koyar (`VulkanBackend_NightSky.cpp`). `m_authoredLights` yazılan, `m_cachedLights` çizilen ışıklardır. Güneş 0° ile −3° arasında söner, yön −6°'de değişir, ay −6,3° ile −11° arasında açılır. Bulut ve hacimler güneşi −5,7°'ye kadar görür.
- **Yumuşak gece** (ay ışığının havada saçılması, gece parıltısı) sky-view LUT'un içindedir. Ortam ışığı, bulut, sis ve su yansıması bu yoldan alır. LUT imzasında ay 0,2° adımla yuvarlanır; güneş −18° altında imzaya girmez. IBL yakalaması artık LUT imzasını da izler.
- **Keskin gece** (yıldız, Samanyolu, ay diski) `shaders/night_sky.glsl`, yalnız kamera ışınlarında.
- **Ayarlar** `World::getNight()`, projede `atmosphere.night`. IPC `world.night.get/set`, Python `rt.world.night`, panel Living World > Night sky. Bloğu olmayan eski proje dolunayla başlar.
- Ana iş parçacığında okuma: `AppRuntime::currentNight(world)` (`src/Core/NightSkySync.h`).

## Parlaklık
Güneş 10, dolunay 35° yükseklikte, ölçüm GPU'da çevrimdışı: gökyüzü 0,005, aysız gece 0,0006, gündüz 0,14. Dolunay güneşin 1/50'si. Aysız taban gündüzün yaklaşık 1/400'ü: istenen 1/2000, gündüz pozlamasında 8 bitin bir adımının altında kalıyor, yani saf siyah oluyordu (`kNightFloor`).

**Otomatik pozlama:** varsayılan mod el ile (EV 0), gece karanlık kalır. Histogram modu EV'yi −12..+12 arasında orta griye çeker, yani geceyi gündüz gibi aydınlatır; gece isteniyorsa `max_ev` 3–4 ile sınırlanmalı. Pozlama kodu değişmedi.

## Bilinen sınırlar
- Aynada ve camda yıldız ya da ay diski yok: raygen'in `BOUNCE_SHARP_SEGMENT` yazması gerekir. Miss tarafı hazır.
- OptiX/CPU yolu gece görmez (dondurulmuş).
- Gürültü gidericinin yıldızlara etkisi denenmedi.
- `ParticleBillboardBuilder` sahnenin yazılı ışığını okur; gece parçacıkları gündüz güneşiyle aydınlanabilir.

## Sonraki derleme: sıralı kontrol
1. `scripts/test/rt_night_sky.py` → `ALL PASS`. `scene_light=-1` ise sahnede güneşi izleyen ışık yok.
2. Güneş +30°: görüntü öncekiyle aynı olmalı. Değiştiyse gündüz kapısı (`_pad4`, `weather.w`) bozuk.
3. Güneş −30°, dolunay, Realtime: koyu mavi gök, yıldızlar, ay diski, zeminde ay gölgesi. Gök var ama zemin siyahsa ışık devri çalışmıyor.
4. Aynı kare RT: ay ve yıldızlar aynı yerde olmalı. Farklıysa world tamponunun gece bloğu kaymış.
5. Takvimle günü hızlı çevir: gölge sıçramamalı. Sabah güneşin şiddeti ve rengi eskisi gibi olmalı.
6. Gece projeyi kaydet, aç: ışık şiddeti gündüz değerinde kalmalı.
7. Bulut ve sis ayı örtmeli.
8. **Sinsi:** ay hareket ederken ortam ışığı eski yerden gelmeye devam edebilir. Ayı ufuktan tepeye taşı, gölgedeki yüzeylerin tonu değişmeli.
