# ReSTIR GI: canlı tam RT'de hareket gürültüsü
> **Durum:** REFERANS — 2026-12-29 yazıldı ve ölçüldü; R0 ve R3 KALDI, kod duruyor, varsayılan KAPALI

## Hedef
Oyuncu hareket ederken tam RT görüntüsündeki gürültüyü, SVGF'ye daha iyi örnek vererek azaltmak.
Başlangıç (RTX 3060, RoadValley, SVGF, FSR performans, 2 sekme): Studio 1680x945 38,6 FPS
(RT 21,6 + SVGF 2,9 + FSR 0,9 ms), Player 1920x1080 29,9 FPS. Final render bu işten ETKİLENMEZ.

## Neden önce GI, DI değil
- İkinci sekme 13 ms tutuyor (21,6 → 8,6) ve piksel başına tek yön örnekliyor; örneği komşuyla paylaşmak en çok burada kazandırır (beklenti, R0 doğrular).
- Doğrudan ışık zaten ağırlıklı seçiliyor (`rt_surface_lights.glsl`, L1). 49 ışıkta DI'nın payı daha küçük olabilir.
- DI, `closesthit.rchit` içindeki ışık döngüsünü değiştirir; GI raygen'in sonunda ve ayrı bir compute'ta kalır.

## R0: kapı ölçümü (kod yok, Claude)
Aynı kamera, tek örnek kareler, 64 tekrar; piksel varyansı 1 sekme ve 2 sekme için ayrı.
Görüşler: gündüz dış, gece, iç mekân, orman (Trail). Dolaylı pay = 1 − var(1 sekme)/var(2 sekme).
- Dolaylı pay ≥ %50 olan görüş sayısı ≥ 2: R1'e geç.
- Değilse: önce DI tasarlanır, bu plan bekler.

## Yöntem (kaynak: ReSTIR GI, Ouyang ve ark. 2021; genel çerçeve GRIS, Lin ve ark. 2022)
Kod makalelerden bizim tarafımızdan yazılır; üçüncü taraf SDK kaynağı kopyalanmaz.
1. **Aday (raygen):** ilk yüzey x1, ikinci nokta x2, n2 ve x2'den x1'e gelen ışınım Lo.
   `Lo = (radiance − ilk sekmenin ışınımı) / ilk sekmeden sonraki throughput`.
   Yalnız ilk sekmesi DİFÜZ seçilen pikseller. Ayna, cam, su, hacim, saç: bugünkü yol aynen.
   Işın göğe kaçtıysa x2 yerine yön saklanır, Jacobian 1.
   n2 için yük büyütülmez: ilk isabet kaydedildikten sonra boşa çıkan `primaryARG` alanı kullanılır.
2. **Zaman:** hareket vektörüyle eski rezervuar. Kabul: konum, normal, malzeme (mevcut SVGF kılavuz kuralları). M sınırı 20.
3. **Uzay:** 3 komşu, 16 piksel yarıçap, yeniden bağlanma Jacobian'ı; [0,1–10] dışı reddedilir.
4. **Görünürlük:** çözülen örneğe tek gölge ışını (ışık sızmasını önler).
5. **Çözüm:** `albedo/π · cos · Lo · W` + doğrudan ışık, `denoiserColorImage`a yazılır; SVGF bunu okur.
   Örnekler artık ilişkili olduğundan SVGF geçmişi 24 yerine 8 ve 12 ile de denenir.

Rezervuar 32 bayt (x2 12, n2 4, Lo RGB9E5 4, W 4, M+yaş 4, malzeme 4). İki tampon:
840x472'de 25 MB, 960x540'ta 33 MB.

## Sınırlar
- Işık değişince eski örnek yanlış kalır: her karede piksellerin 1/8'inde örnek yeniden izlenir, fark > %25 ise rezervuar silinir.
- Hareketli nesne, bitki rüzgârı: x2 yaşı > 20 kare ise atılır.
- `RealtimeDenoiser` kapalıyken, final renderde ve birikim sürerken ReSTIR çalışmaz.

## Kabul sayıları (önceden sabit)
| Ölçü | Sınır |
|---|---|
| Ek GPU süresi, 840x472 | ≤ 3,0 ms |
| Hareketli kamerada SVGF sonrası hata (RMSE, 1024 örnekli referansa) | ≥ %35 azalma, 4 görüşün en az 3'ünde; hiçbirinde artış yok |
| Ortalama parlaklık, referansa göre | ±%2 (bugünkü sapma ayrıca yazılır) |
| Kareden kareye titreme, duran kamera | bugünkünden fazla değil |
| Işık söndürme sonrası eski ışığın kalması | ≤ 8 kare |
| Kapalıyken görüntü | bit bit aynı |
| VRAM | ≤ 40 MB (960x540) |

## İş bölümü ve dosyalar
- **R1 Codex, yalnız shader:** `restir_gi_common.glsl`, `restir_gi_temporal.comp`, `restir_gi_spatial.comp`, `raygen.rgen` (aday yazımı, set 0 binding 41-42), `closesthit.rchit` (n2 alanı). CPU testi: `tests/restir_gi_reservoir_test.cpp` (yansızlık, Jacobian, M sınırı).
- **R2 Antigravity, C++:** YENİ `Backend/VulkanRestirGi.{h,cpp}`. `VulkanBackend.h`ye en çok bir ileri bildirim ve bir işaretçi (263 .cpp derletir, tek derlemede toplanır). API/IPC/Python/yetki/overlay: `render.set_restir_gi` (`enabled`, `temporal_m_max`, `spatial_samples`, `visibility_ray`), `render.restir_gi_stats` (süreler, kabul oranı, silinen örnek). Panel: SVGF bölümünün altı. Player sahneden okur.
- **R3 Claude:** kabul ölçümü ve varsayılan kararı.
- Sıra: R0 → R1 ve R2 birlikte (sözleşme bu belge) → derleme → R3. DI ayrı bir plan olur.

## Sonuç (2026-12-29, derleme 39, RoadValley, tam çözünürlük, hareketli kamera)
| Görüş | Önce | Güneş ayrı örnekleme | + ReSTIR GI |
|---|---|---|---|
| Gündüz, gürültü (0-255) | 20,4 | 6,5 | 6,5 |
| Gece | 9,3 | 7,8 | 7,8 |
| İç mekân | 8,4 | 6,8 | 6,2 |

- R0: dolaylı pay ortalama varyansta ,04 / ,14 / ,19 / orman ,68 → kapı KALDI. R3 bunu doğruladı.
- Asıl gürültü güneşin %20 olasılıkla seçilmesiydi (0 ya da 5 kat). `beginRtSurfaceLightsSplit` ilk yüzeyde güneşi ve bir yerel ışığı ayrı örnekler: RT +2 ms.
- `cloudCallSunTransmittance` çağrısı bulut KAPALIYKEN bile 8 ms tutuyordu; `cloudRtEnabled()` koşulu kaldırdı. Bulut açıkken bedel sürüyor (açık iş: RT'ye bulut gölge haritası).
- ReSTIR GI: 3,1 ms geçiş + ~3 ms RT, 101 MB (1680x945 ayrılmış). Orman (R0'da ,68) henüz ölçülmedi.
