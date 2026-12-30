# K-1A / 6 — Deriye bağlı çocuk kıl kökü

**Durum:** Uygulandı; bağımsız gerçek Vulkan compute ve at roll fixture kabulü PASS. Studio/Player tam derleme, bağlama, sahne/görüntü kabulü bu pakette yapılmadı. SİN-1 başlamadı.

## Yöntem

- `HairChildSurface.h` mevcut scalp binding içinden gerçek indeksli deriyi okur. Pozisyon kaynağı bind `ShapeBase` + normalize vertex LBS; **önce üç köşe skin, sonra barycentric kök**. Eski barycentric karışık matris çarpımının çarpraz terim hatası `HairSystem_Skinning.cpp` kılavuz köklerinde de kaldırıldı. Rijit/skin olmayan editli P/N korunur. `groom.transform` bir kez uygulanır. Bind alanı CDF, uniform barycentric örnek; mevcut `fur_length` yoğunluk çarpanı (1–4x) korunur, çıplak üçgenler atılır, karma çıplak yüzde deterministik 32 deneme; sonraki yoksa gerçek kıl üretilmez. Dinamik pozda tekrar aynı bind üçgen/barycentric örnek gelir.
- Kılavuzun bind köklerinden dengeli KD ağacı; gerçek en yakın 3, inverse-squared mesafe ağırlığı. Her kontrol noktasının root-relative şekli karışır. Derideki çocuk kökünde `fur_dir` / `fur_length` / `coat_color` kendi barycentric örneği, yönün lift ile karışımı ve şeklin kök-relative yön/uzunluk uyumu. Clump için eski radius sınırı (artık kökün konumunu değil uç çekişini sınırlar); frizz yerel deri tangent/bitangent/normal çerçevesinde. CPU materyalleştirme, mevcut CPU Vulkan fallback ve viewport yolu aynı referansı kullanır. Sahipsiz/imported, kullanılabilir scalp olmayan groom eski generator ile devam eder. Tüm map çıplaksa eski halkaya düşmez, boş kalır.
- İlk gerçek GPU testinde kök PASS, CP parity 10.6006 mm FAIL: mevcut genel `Vec3::normalize()` 1 mm altı vektörü sıfırlar. Dar helper 1/sqrt ile GLSL eşiğine alındı; aynı fixture tek düzeltme sonrası PASS. Goz ajanı ilgili bind tangent düzeltmesi / mane kök yüz bağlama ve subset persistence işini kendi dinamik teslimine dahil ediyor.

## GPU sözleşmesi

Mevcut GuideBuf (vec4) + eski push 120 B, descriptor set 0 binding 0, mevcut ping-pong rebasing korunur. Her groom için guideCount*P noktasından sonra 2 vec4 başlık (32B), yüz 1 vec4/16B (CDF+üç uint bitcast indeks), indexed vertex 5 vec4/80B (bind P+map len, posed P, posed N, map dir+flag, color+flag), kılavuz KD node 2 vec4/32B, guide length/clump meta 1 vec4/16B. Ek alan/groom = 32+16F+80V+48G. Header relatif olduğu için `guideOffset` mevcut region base ile birlikte hareket eder. `childRadius=-(radius+1)` yalnız iç dispatch işareti, UI/API değeri değişmez. Kök bulamayan çocuk slotları degenerate yazılır. B-spline end clamp, segment 80 B, AABB 24 B, adaptif span bölme, rezerv block ve yerinde refit değişmedi. Yeni descriptor/struct header/TU yok.

## Ölçüm (RTX 3060, bağımsız headless Vulkan compute)

`make_hair_child_fixture.py`: ONB1B/KAS2 gerçek 95074 vertex/190144 üçgen e0 deri; mevcut `roll` çözücü frame109/219; M1 top4/tight-joints pozlaması; fixture mapleri sentetik varyasyonlu (üretim kürk haritası değil). `test_hair_child_surface.cpp` üretim CPU helper ve gerçek production `hair_expand.spv` çalıştırır; 512 guide × 8 child, P=4, B-spline, K=1. Kök noktaları, bütün CP, radius, bağımsız düzlem uzaklığı, AABB, brute nearest3 karşılaştırması. 100000 analitik area samples 1:3 alan -> küçük yüzde .24986 (hedef .25), max düzlem .000238419 mm. Fixture GPU shader giriş 10,261,312 B/groom; model skin vertices + CDF + 512 guide, çıplak test hooves cull.

| Shader/poz | Kök-deri en büyük mm | CPU/GPU bütün CP en büyük mm | AABB en büyük mm | Dispatch+wait ms |
|---|---:|---:|---:|---:|
| Vulkan 1.2/rest | .000131025 | .00141288 | .000238419 | 3.4189 |
| Vulkan 1.2/roll | .000205357 | .000477768 | .000238419 | 2.0082 |
| Vulkan 1.1/rest | .000131025 | .00141288 | .000238419 | 4.5811 |
| Vulkan 1.1/roll | .000205357 | .000477768 | .000238419 | 2.3088 |

Her 4096 sample'da root mismatch=0; brute-force nearest3 mismatch=0 (her 31. sample). Kök ≤.3 mm PASS; CP ve AABB parity PASS. Bunlar 4k test görünüm/performans ölçümüdür, 0.5–4m üretim ölçeğinin ya da gerçek scene frame refit süresinin yerine geçmez. GPU shader test CPU Surface sampler/KD/CP gerçek kodunu çalıştırır; scalp Scene API bağlama ve GPU sürücüsü altında sahne içi son şekli henüz kullanıcı tam derlemesinde doğrulanacak. GPU coat RGBA8, CPU barycentric color hesaplandı; bağımsız color-channel diff sayacı yok. Full scene OptiX/CPU procedural children mode eskiden olduğu gibi explicit materialization gerekir. Posed normal/yön kısa kıl için gerçek vertex LBS + map. Imported >4 bone weights GPU/CPU farkı bu fixture kapsamında değil, at max4.

## Dosyalar / test

- `source/src/Hair/HairChildSurface.h` (private), `HairSystem.cpp`, `HairSystem_Skinning.cpp`; `source/src/Render/Renderer.cpp` yalnız root upload hunks.
- `source/shaders/hair_expand.comp/.spv`, `x64/Release/shaders/hair_expand.spv`, `x64/Release/shaders_vk11/hair_expand.spv`.
- `scripts/test/make_hair_child_fixture.py`, `scripts/test/test_hair_child_surface.cpp`; local `.captures/k1a_root_review/horse_rest.bin`, `horse_roll.bin` ve test exe.
- İlk shared C++ kaynak Player `cl /Zs /std:c++20` (HairSystem.cpp, HairSystem_Skinning.cpp, Renderer.cpp) PASS. Son ortak dinamik/material hunks ile aynı TUs için goz/ag1 final `cl /Zs` koordinasyonu; bu rapor tarafı tam build/link yapmadı. Vulkan 1.2 ve 1.1 `glslc -O`, `spirv-val` final PASS. Test real GPU 2 variants PASS exit0.

