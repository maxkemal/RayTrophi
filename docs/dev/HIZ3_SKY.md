# HIZ-3/6 · İlk RT göğü

> **Durum:** AKTİF — Görsel belirti 21:33 motorundaki eşlenik ölçümde tekrarlanmadı; soğuk LUT yolundaki kaynak hatası dar biçimde giderildi. Yeni derleme / canlı kabul yok.

## 21:33 canlı veri (koordinatörün ayrı Studio örneği)

Aynı sahne, C dörtnal kare 15, Nishita ve aynı `world.get` (güneş 35°/130°, şiddet 10, atmosfer 1). Material→render ile project.new→yeniden aç→render. Ham 1680×945 PNG, üst 200 satırdaki 336.000 piksel:

| Yol | Ortalama R/G/B (8-bit) |
|---|---:|
| Material sonrası ilk render | 57,49057 / 77,46168 / 89,23383 |
| Aynı süreçte sahneyi yeniden aç | 57,49077 / 77,46170 / 89,23370 |

Ortalama mutlak RGB farkı **0,03856 / 255**; iki görüntünün de göğü mavi. Yani bu koşul, panodaki yeşilimsi-gri gök kusurunu yeniden üretmedi. `docs/dev/.captures/hiz3/{sky_after_material.png,sky_warm_reopen.png,sky_old_report.json}`. Sayıları ayrı Python/PIL okuyup doğruladım; uygulamanın ikinci örneğini açmadım.

## Kaynakta kanıtlanmış açık

- `Core/VulkanSceneSync.cpp::syncVulkanWorld`: dünya dirty bayrağı ortak, LUT aygıt başına. Bir raster GPU başarılı olunca `clearLUTDirty()` CPU LUT'unu üretmeden bayrağı temizler. İkinci aygıtın compute hattı yoksa `flushLUT()` eski CPU tablosunu değiştirmez (bayrak false).
- `Backend/VulkanBackend.cpp::generateAtmosphereLUTGPU`: ilk dünya yazımında lazy compute hazırlığı yalnız `RT_PLAYER` dalındaydı. Studio RT aygıtı Material'den geldiğinde ilk `renderProgressive()` henüz çalışmadıysa CPU LUT yedeği mümkündü. CPU LUT yükleme hazır bayrağını ve önceki `m_cachedWorld` imzasını yazar; sonradan compute hattı kurulunca hazır bayrağı baştan üretimi garanti etmiyordu. CPU/GPU üreticileri ayrı integrasyon basamakları kullanır; eski CPU tablosuna düşüş kesin renk değişimi demek değildir. Bu, görüntü farkının doğrulanmış tek nedeni DEĞİL.
- Düzeltme: private `Backend/AtmosphereLutWarmup.h` tek per-device LUT hesap hattını ilk gerçek Nishita üretimi öncesi kurar; Studio ve Player aynı `atmosphere_lut.spv`'yi kullanır. Normal render/viewport init mevcut yardımcının aynı compute kısmına gider. Hazır hattı yeniden kurmaz; eksik/geçersiz SPV veya Vulkan hatasında bir kez dener ve mevcut CPU yedeğine döner. Taze CPU üretimi gerekiyorsa `World::rebuildLUT()` (paylaşılan dirty bayrağından bağımsız nadir fallback); imza o anda istenen dünyaya göre. Sıcak yol ve slider kısıtı değişmedi. Bulut/aerial kurulumunu yeni cold hook'ta çağırmadım; var olan viewport/render cloud çağrıları ve bağımsız cloud publish cache aynen. Bulut, glsl, SPV, yaygın başlık, ABI değişikliği yok.

## Denetimler ve yeni derleme

- Kaynak kablolaması: PASS (Studio lazy #ifdef kaldırılmış, gerçek GPU üretiminden önce aynı helper, CPU yedeğinde zorunlu taze üretim). Dağıtım SPV'si kaynak ve Release dizininde bayt eşit, 18.536 B, SHA-256 `21f12dffd42e12265da15b83f112bcb78fde7f677a7c61966fac8936e826aabe`; `spirv-val --target-env vulkan1.2` PASS. Yeni shader derlemedim.
- `scripts/test/test_atmosphere_lut_warmup.cpp`: gerçek SPV ile bağımsız soğuk raster/RT, tekrar kurulum yok (100 sıcak güncelleme), eksik/hatalı GPU yolu sözleşme testi hazır. Aygıt taklidi kullanır, sürücü çalıştırma kanıtı değildir. Kullanıcının bu oturumdaki açık yetkisinden sonra bağımsız C++ derleme exit=0 (3,219 s), çalışma **PASS** exit=0 (0,083 s); `docs/dev/.captures/hiz3_sky/native_result.json`.
- Koordinatörün ayrı `/Y- /Zs` sözdizimi denetimi **4/4 PASS**, exit=0: Player VulkanBackend 10,24 s / VulkanSceneSync 12,78 s; Studio VulkanBackend 12,56 s / VulkanSceneSync 13,86 s. `docs/dev/.captures/hiz3/sky_checks.json`. İlk alt görev denetimi otomatik onayda reddedilmişti; koordinatör syntax denetimi geçti. Kullanıcı açık yetki verince yalnız bağımsız native spy derleme/çalıştırma da geçti. Studio/Player MSBuild veya link yok.
- Yeni motor canlı test: ayrı, daha önce RT render yapılmamış named Studio üzerinde `python -B scripts/test/rt_hiz3_sky_transition_ipc.py <aynı C gallop.rtp> --output <boş kanıt dizini> --fresh-disposable-instance`. Dünya ve kare aynı olmak zorunda; ham sky ROI MAE ve kanal ortalaması farkları <=1/255 sayısal kapı, iki PNG gözle de bakılmalı. Betik Python syntax PASS; yeni exe ile çalışmadı, burada görsel hata giderildi denmiyor.
