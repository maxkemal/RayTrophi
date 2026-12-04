# Kiosk ikinci oyun — gerçek zamanlı fizik ölçümleri (çamur MPM, DEM top havuzu)

> **Durum:** REFERANS — 2026-12-05'te canlı ölçüldü (Studio, RTX 3060, boş sahne, Vulkan). Kod değişmedi. Bir AVM kiosk oyununu 60 Hz'de hangi madde yolunun taşıyabileceğinin kalibrasyonu ve ölçerken bulunan sessiz tuzaklar.

## Bağlam

Balon boyamadan (Boyama Odası) sonra ikinci bir kiosk oyunu arandı. Öncelik PC. Bu oyun motorun tek oyuna bağlı olmadığını gösteren ikinci modül olacak (CLAUDE.md §9).

Konuşulan yapı taşları:
- 3B avatar, kamera kartının yerini alır. İskelet animasyonu kameradan alınan pozla sürülür. Beden vekilinin kapsülleri fizik vekili olarak kalır.
- Toplar partikül küresiyle çizilir; her topun rengi materyal node'unda rastgele üretilir.
- Player'ın ana render yolu RayFusion.

60 Hz'de bir kare 16,7 ms. Render de bu karenin içinde olduğu için fiziğe kalan pay kabaca **≤ 8 ms**.

**Elenen fikir: "Su Yolu"** (kumda kanal açıp suyu yönlendirme). Gerçek tanecikli kum + sıvıyla kayıtlı ölçümlere göre 15–30 kat yavaş:
- DEM kum 74k tane: ~270 ms;
- kar + su karışık 100k: 123–819 ms.

Bu fikir ancak bir yükseklik alanı + sığ su "pipe" modeliyle yapılabilir. Shader'lar var (`terrain_pipe_*.comp`, `terrain_thermal*.comp`), ama bugün yalnızca tek seferlik arazi işinde çalışıyorlar. Asıl eksik, GPU'da yerinde güncellenen bir yükseklik alanı render yolu: 512² bir terrain kurulumu kare döngüsünü ~163 ms tıkıyor.

## 1. Çamur (MPM, `Mud` = Dense Mud preset'i)

Betik: `scripts/test/rt_probe_mud_field_ipc.py`. Kurulum:
- 0,2 m çamur katmanı, dt 1/60, uyku kapalı;
- iki mesh_sdf kutu "ayak" ~2 m/s hızla süpürüyor.

| Kol | Parçacık | Alt adım | GPU | Çözücü `total_ms` | Yükleme / indirme (kare başına) |
|---|---|---|---|---|---|
| 6×6 m, h 0,1, 8 ppc, dinlenik | 86k | 5 | 11,8 ms | 44 ms | — |
| aynısı, ayaklarla | 86k | 5 | 24–30 ms | 55 ms | 33,5 MB / 14 MB |
| 6×6 m, h 0,05, ayaklarla | 576k | 10 | 75 ms | 250 ms | 226 MB / 97 MB |
| **4×4 m, h 0,1, 4 ppc ("oyun")** | **20k** | **5** | **3,5 ms** | **15 ms** | 7,9 MB / 3,8 MB |

- **Alt adım tahmini tuttu.** Formül `elasticStepInfo`: `ceil(sqrt(E/ρ)·dt / (0,35 h))`. E 80 kPa ve ρ 1700 ile h 0,1'de 4 çıkıyor, ölçülen 5. Çamur kardan ~10 kat ucuz; kar ~50 alt adım istiyor.
- **Darboğaz GPU değil, host.** MPM karışık yolunda parçacık durumu her karede host↔GPU gidip geliyor (~390 B/parçacık). `batch_end_ms` GPU süresinin ~2 katı. Bu yük GPU'da kalan durumla kalkar: ölçek planı S1 ve oyunda madde modeli G1, bkz. `OYUNDA_BIRLESIK_MADDE_CALISMA_MODELI.md`. O olmadan çamur oyunu 60 Hz'e sığmıyor.
- `visible=false` iken bile `sim_surface_*` çekirdekleri koşuyor: h 0,1'de ~4–6 ms.
- **Avatara bulaşma MPM ile yapılmamalı.** 10 cm voxel ince bir tabaka için kaba kalır. Önerilen düzen üç katmanlı:
  1. yerde MPM;
  2. hızı aşan parçacıklardan doğan balistik damlalar;
  3. damla avatara çarpınca ıslak boya damgası (Boyama Odası'nın GPU damga yolu).

## 2. DEM top havuzu

Betikler: `scripts/test/rt_probe_ballpit_dem_ipc.py` (maliyet) ve `scripts/test/rt_probe_ballpit_sleep_ipc.py` (uyku).

Top: R 3,5 cm, ~10,4 g, içi boş plastik. Substance'ı `Gravel`'dan türetildi:
- bulk yoğunluk 35, packing 0,6;
- sürtünme 0,3, yuvarlanma 0,02, e 0,5;
- k 300 N/m (`stiffness_scale` 0,0107), contact_resolution 8.

Domain 3×3×2,6 m, h 0,1. Toplar üç noktadan doğuyor.

| Durum | Top | Alt adım (sınır) | GPU | Çözücü `total_ms` |
|---|---|---|---|---|
| küçük havuz, uyanık | 5k | 24–26 (damping) | 3,3–4 ms | ~7 ms |
| 3×3 m, ~0,5 m derin, uyanık | 14,5k | 26 (damping) | 10 ms (`grain_step` 0,33 ms/çağrı) | ~19 ms |
| aynısı, e 0,8 | 14,5k | 22 (damping) | 9,4 ms | ~18 ms |
| 6k, karıştırılan / henüz oturmamış | 6k | 26 | 5,6 ms | ~9 ms |
| **6k, uyumuş (6046/6050)** | 6k | 26 | **2,15 ms** | **~6,3 ms** |

- **DEM yolu GPU'da kalıyor** (`state_resident` true). Dinlenirken host'a yükleme 192 B/kare. Çamurun tersine host trafiği sorun değil.
- **Uyku çalışıyor ama geç devreye giriyor.** Doğum bittikten ~4–5 s sonra yığın oturuyor; sonra 1 s içinde %99,9'u uyuyor. Kare başına temas çözümü 157k'dan 6k'ya iniyor, GPU %62 düşüyor.
  - ★ İlk okumada "uyku çalışmıyor" denmişti. Yanlıştı: ölçüm yığın oturmadan, döküşten ~3 s sonra alınmıştı.
- **Uyku çözücü toplamını az düşürüyor** (9 → 6,3 ms).
  - Uyurken bile 26 alt adım boyunca her alt adımda `grain_step` + `active_classify` + `list_build` koşuyor: ~0,05 ms/çağrı gecikme tabanı.
  - Üstüne ~4 ms sabit host maliyeti biniyor.
  - Bu, MPM'deki "kare alt adım zincirine bağlı, işe değil" dersinin DEM karşılığı.
  - Sonraki kaldıraç: bütün domain uyurken alt adım zincirini atlamak (MPM'deki `matter_asleep` gibi), ya da uyanık top yokken alt adımları birleştirmek.
- **60 Hz için pay:** uyanık ~7–8k top (2,5×2,5×0,35 m). Uyku devreye girdikçe pay rahatlıyor. Çocuklar havuzun yalnızca bir bölümünü uyandırır.
- **Alt adımı damping sınırı belirliyor.** Daha yumuşak top bu sayıyı düşürürdü, ama bkz. tuzak 4.

## 3. Sessiz tuzaklar (ölçerken bulundu)

Hepsi hatasız, makul görünen yanlış sonuç üretir:

1. **`flow_source` varsayılanı `use_mass_limit=true`, `max_emitted_mass_kg` 52,2.** 10 g'lık toplar 5012'de uyarısız durdu. İlk üç DEM ölçümü bu yüzden 12k yerine 5k ile koştu. Hafif tanelerde kütle sınırını kapat.
2. **`flow_source.create`, var olan kaynakların `max_emitted_mass_kg` değerini yeniden yazıyor** (52,2/N). Bir kaynağı eklemek diğerini sessizce değiştiriyor. Bakılmadı; `MatterDomainSources.inl` / flow source oluşturma yolu.
3. **`collider.create` domain'i sıfırlıyor, kaynaklar yeniden doğuruyor.** Biriken havuza sonradan ayak eklemek, ölçümü 4800 yeniden düşen topa çevirdi. Collider'ı doğumdan ÖNCE kur. Tek seferlik tohumun silinmesiyle aynı sınıf.
4. **`fluid.set_grain_settings` `stiffness_scale` tabanı 0,01.** R 3,5 cm'de k ≥ 280 N/m; daha yumuşak top ayarlanamıyor. Fiziksel bir sınır değil, doğrulama aralığı.
5. **Kaynak başına `parcels` 4000 istendi, toplam 14478 doğdu.** `limit_parcels` aşılıyor. Nedenine bakılmadı.
6. **`max_particles` varsayılanı 100k.** Seed'i uyarısız kırpıyor; ilk h 0,05 çamur kolu 576k yerine 100k ile koştu. Ölçekli kollarda `fluid.set_param max_particles` ile yükselt, sonra `particle_count`'u kontrol et.

## 4. Sonraki adımlar (önerilen, karar kullanıcının)

- **Top havuzu prototipi:** DEM (~7k top) + partikül küre + node'da rastgele renk + RayFusion. Collider olarak beden vekili kapsülleri.
- **DEM tam-uyku zincir atlaması:** uyurken kalan ~3–4 ms'yi hedefler.
- **Pozla sürülen avatar (genel motor özelliği):** Bilinmeyenler:
  - skinned BLAS'ın RayFusion'da her karede refit maliyeti;
  - tek kamerada derinlik belirsizliği;
  - algı köprüsünde kimlik kalıcılığı;
  - avatarın çocuğun boyuna ölçeklenmesi.
- **Çamur:** GPU-yerleşik madde yolu derlenince aynı betikle yeniden ölç.

## Betikleri koşmak

Uygulama boş sahneyle açık ve duraklatılmış olmalı (`scripts/ipc/Start-RayTrophi.ps1`). Betikler kendi domain/collider/kaynaklarını kurup siler. Çıktılar `%TEMP%`'e yazılır: `rt_mud_field.json`, `rt_ballpit.json`, `rt_ballpit_sleep.json`.

```powershell
python scripts/test/rt_probe_mud_field_ipc.py tiny h10_rest h10_stomp game
python scripts/test/rt_probe_ballpit_dem_ipc.py pit 300 8 12000 0
python scripts/test/rt_probe_ballpit_sleep_ipc.py 0.5
```
