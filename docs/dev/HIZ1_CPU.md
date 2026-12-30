# HIZ-1 / 3–4 — CPU birikim geçersizliği ve kare sayaçları

**Durum:** kaynak + bağımsız lifecycle testi tamam. Player ve Studio ortak TU `/Zs` PASS; tam Studio/Player build veya canlı HIZ-1 FPS kabulü bu teslimde yapılmadı.

## Değişiklikler

- `source/src/Render/CpuAccumulationLifecycle.h` yeni **private** yardımcı, `Renderer.h` değişmedi. `resetCPUAccumulation` yalnız mevcut `cpu_accumulation_valid`, sample count, camera hash, pixel-list, OIDN ve stylize AOV geçerliliklerini işaretler; görüntü/variance/material/photon hafızasına dokunmaz. GPU Material/RT animasyonunda her kare eski CPU array doldurmaları, photon grid clear yok. CPU yolu mevcut `render_progressive_pass` güvenlik kontrollerinden sonra (stopped/loading/no camera dönüyorsa hiç temizleme yok) `needsClear` ile ilk CPU geçişinde, camera hash veya çözünürlük/boyut değişince 4 Vec4 lane + depth + variance + material (0xffffffff) tam temizler. Aynı boyut/camera geçerli sonraki pass array ve sample count korunur. Aynı pixel sayısı ile aspect değişimi `resetResolution` açık invalidation ile kapsanır; farklı boyut `assign` tek geçiştir. OIDN invalid ve pixel-list yeniden kurulur.
- Photon grid de ertelendi, first CPU clear `frameSeed/passCount/stateHash` sıfır ve grid temiz. Photon tracing camera invalidation/size gate sonrası, tamamlanmış CPU pass'te değil. Zaten clear olmuş grid tekrar temizlenmez; ilk allocation veya dolu state change gerçek clear yapar. Direct `ray_color` geçersiz/boş grid toplamaz. CPU caustic algoritması, shader, örnekleme ve materyal denklemleri değişmedi.
- `PostSurface.cpp`: ortak AOV lane yalnız boyutla değil geçerli CPU veya yeni GPU cache ile kullanılır. `Main.cpp` GPU stylize fallback tek çağrı noktası başarılı `fillStylizeAOVFromBackend` sonucunu geçirir (no camera/failed readback eski CPU AOV kullanmaz). GPU AOV pull CPU sahipliğini geçersiz kılar, CPU pass GPU cache'i geçersiz kılar. `RendererOidn.cpp` ve CPU tone mapping zaten `cpu_accumulation_valid` guard kullandığından ek edit gerekmedi. Kaynak ağacında exact symbol consumer araması bu üç consumer + Renderer dışında başka buffer okuyucusu çıkarmadı.

## Sayaçlar

Hot frame yolunda RSS syscall oluşturmayan mevcut `RTPERF_FRAME_SCOPE` (`perf.list/reset`):
- `render.cpu.accum_invalidate`: invalidation çağrısı, ucuz flag değişimi.
- `render.cpu.accum_clear`: gerçekten CPU lane/grid temizliği; GPU-only Material ölçümünde count=0 beklenir.
- `render.cpu.progressive_pass`, `render.cpu.photons`: CPU render ve gerçek photon pass süreleri.
- `render.stylize.aov_pull`: gerçek GPU fallback AOV readback/CPU hazırlama (cache hit değil).
- `anim.renderer.graph`, `anim.renderer.state`: iki mevcut animation entry noktası. İç içe scope'lar **inclusive**, toplama yapılmaz.
- `render.hair.upload`, `accel.renderer.backend_geometry`: mevcut hair transfer ve backend geometry-list rebuild/defer.
- HIZ-1 #1/#2 ajanları özel Vulkan shape upload/dispatch, CPU author pose, Main animation/scene block sayaçlarını kendi kaynaklarında ekliyor. `rt_cinematic_character_ipc.py` gallop tail ve gerçek benchmark kas ajanı sorumluluğunda.

## Zaman/sentinel bağımsız testi

`python` yok; `scripts/test/test_cpu_accumulation_lifecycle.cpp` production helper'ı gerçek MSVC C++20 ile fake Renderer state / sayılan photon clear, FHD 1920×1080: 178,565,120 B (CPU 7 lane 157,593,600 B + 20,971,520 B test photon). **PASS 240 invalidation, hiçbir lane ve photon grid değişmedi, 0 clear; ilk CPU pass tam 1 clear, unchanged next pass eldeki sample'ı koruyor.** Camera, resize, same-pixel explicit invalidation, GPU AOV→CPU ownership ve tüm sıfırlama değerleri PASS. FHD preallocated first CPU clear 14.9978 ms, eager-fill eşdeğeri 12 tekrar ortalaması 15.5667 ms. Sentetik test gerçek renderer frame time/CPU caustic atomik grid ölçüsü değildir; invalidation mikrozamanı derleyici elision sebebiyle raporlanmaz. User sahnesindeki FPS artışı tam build/canlı test sonrası ölçülecek.

- `Renderer.cpp` + `PostSurface.cpp` Player `cl /Zs /std:c++20` PASS 28.35s; Studio PASS 27.47s. Son üç satır AOV duplicate/empty-photon guard yalnız anlam değişimi dar; ortak Renderer ve Main son scope/handoff goz ajanı final syntax kontrolü ile yeniden doğrulanacak.
- `test_cpu_accumulation_lifecycle.exe`: exit0. Local binary `docs/dev/.captures/hiz1_cpu_review/`.
- Dosyalar: yeni private helper, Renderer.cpp, PostSurface.cpp, Main.cpp (tek AOV fallback hunk), test .cpp ve bu rapor. `Renderer.h`/GPU ABI yok. No full build, no Studio launch, no board/SİN-1.
