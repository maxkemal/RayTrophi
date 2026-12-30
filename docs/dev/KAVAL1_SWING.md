# KAVAL-1 madde 2 — darbe salınımı motora (KISMİ: canlı GPU kabulü bekliyor)

## Uygulanan yol
- Yeni private `Animation/FleshSwingMath.h`, `FleshSwing.h`; ayrı TU/link veya geniş başlık değişmedi. `PhysicalAnimation.cpp` mevcut `applySecondary` geçişinde 5 bölgenin tek sönümlü kütle hesabını yapıyor; rig revision/animator değişiminde ve release/clear'da geçici tabanlar kaldırılır. Mevcut renderer `PhysicalAnimation::applySecondary` çağrısından CPU/Vulkan skinning/BLAS yoluna girer. Face aktifken de değişim işareti korunur.
- 4 üst bacak bone konumunun ivmesi ve `spine.2`; online toe konumu bind toe düzeyinin 12 mm/ölçek bandına girince düşüş hızından .40 kendi, .10 karşı, .16 karın impulsu. Bu kinematik temas yaklaşımıdır, Jolt gerçek temas olayı değildir. Hız/ivme koordinatı dünya, taban yönüne dönüşüm anchor palette ile. 5 analitik, sabit ivmeli sönümlü çözüm; 8/8/7/7/4.2 Hz, .20/.20/.20/.20/.16 sönüm, ivme paylaşımı .5/.5/.8/.8/.8, tanh 35 mm (karakter ölçekli); tümü soft_swing.py referansındaki tahminler. Büyük dt/teleport reset, paused pose korunur.
- `Body` mesh bind pozunda ağırlık bölgesi + en yakın mevcut kemik eksen segmentine uzaklık (kemik dış yüzey mesh/SDF değil, ölçülemeyen kalınlık için tahmin) ile 5 pay, head/hoof/tail hariç; karın altına fade; 2 komşu yumuşatma, gradient tabanlı birinci mertebe normal. Bir kere 15 signed XYZ basis `flesh_swing_runtime` morph'u bağlanır; karede vertex deform solver yok, yalnız 5 vektör/15 skaler katsayı. Mevcut `DNA::ShapeBase` CPU ve `VulkanShapePass` GPU toplama + mevcut skinning kullanılır. Shader, descriptor ve asset ABI değiştirilmedi; yeni shader/SPV yok. Var olan GPU shape yolunun her değişen weight için CPU sparse packing/upload ve dispatch maliyeti mevcut; canlı GPU ms ölçülmedi, salt 5 hesap maliyeti olarak sunulmaz. GPU hesap sırası pre-skin; anchor dönüşümü diğer kemiklere bağlı köşelerde yaklaşık.
- Default disabled: runtime mesh shape oluşturulmaz, solver state yok, legacy yol aynen. Disable runtime shape listesini kaldırır, mesh skin hash'i geçersiz kılar; `RtApiPhysicalAnimation.cpp` aynı API dönüşünde bir kez CPU/GPU geometri rebuild planlar (base değişince); diğer authored morph'lar korunur. `RtpShapeSerialization.cpp` yalnız geçici kind'ı atlar; authored RTP v8/v9 değişmedi. Swing enable/ayarları oturumluk, runtime basis projeye yazılmaz. Canlı a/b bit-eşit panel henüz doğrulanmadı.

## IPC + Python (Player uyumlu yol)
Mevcut allowlist'li `anim.physical.secondary` yöntemi eskisi gibi `enabled` ile rigid secondary'yi yönetir; yeni bağımsız `swing` nesnesi bu işlemin ayrı dalıdır. Örnek IPC:
```
{ "character": "Horse", "swing": {"enabled":true,"amount":1.0,"regions":{"left_front":{"frequency":8.0,"damping":0.20},"belly":{"frequency":4.2,"damping":0.16}}} }
```
Python: `rt.anim.physical.secondary({'character':'Horse','swing':{'enabled':False}})`; boş `swing:{}` status. 5 region id: `left_front`, `right_front`, `left_hind`, `right_hind`, `belly`; amount [0,2], frequency [0.5,20] Hz, damping (0.01..0.95), finite tip. Dönüş enabled, amount, her bölge ayarı/masked_vertices, rebind_geometry, confidence estimate. Var olan Python binding/Player method/security kaydı değişmedi. İki Studio/Player proje listesinde tüm ilgili TU zaten var.

## Testler (gerçek)
- `python -B scripts/character/soft_swing.py` PASS.
- `scripts/test/check_flesh_swing.cpp` tek bağımsız C++20 matematik test exe: PASS. 1 m/s strike own 5.795 mm, pair 1.449, belly 4.795; karşı olmayan iki bacak 0, sönüm <5%, clamp 35 mm, sabit ivme eşik/denge, sıfır input sabit. Studio build değil. Exe/obj local ignored `.captures/kaval1_swing`.
- `cl /Zs /std:c++20 /D RT_PLAYER /D RT_NO_CUDA` (VS2022 vcvars64, mevcut proje include yolları), üç değişen TU `PhysicalAnimation.cpp`, `RtApiPhysicalAnimation.cpp`, `RtpShapeSerialization.cpp`: exit 0. Yeni private header'lar bu derlemede kapsandı. Studio tam link / canlı IPC/GPU render çalıştırılmadı.
- `python -B scripts/test/check_rtp_shape_persistence.py` PASS RTP v9 shape persistence/v8 compat.

## Kalan canlı kabul
Canlı Player/Studio'da enable/disable bit-eşit skin frame, GPU morph dispatch/stall ve hooftop darbe görseli; terrain temasının Jolt event'e bağlanması değil, toe eşiğiyle yaklaşım. Geçici morph'ların gerçek GPU maliyetini ölçmeden 5 hesap bütçesi iddia edilmez. ÖNB-1 için `labels`/settings yapısı genişletilebilir. C++ ABI, shader ve mevcut rigid secondary behavior değişmedi.
