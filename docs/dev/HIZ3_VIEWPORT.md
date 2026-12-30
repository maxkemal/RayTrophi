# HIZ-3 — çizim sayaçları / eski canlı taban

DEVİR (30 Aralık): kullanıcı derlemeyi yapar; kaynak ve syntax gate ardından canlı kabul Codex. 21:33 Studio, tam C gallop sahnesi, 25.000+975.000 kısa ve 111.872 uzun tel, 1680×945, Material fast_raster, atıl isimli IPC süreçleri. **Aşağıdaki sayılar yeni HIZ-3 değildir.**

| 21:33 kontrol | FPS (submitted / duvar) | loop.frame ms | viewport_render ms | constraints ms | pack ms | dispatch ms | mesh_pose ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tam / capture | 3,00 | 333,42 | 24,60 | 154,27 | 76,99 | 16,57 | 11,77 |
| Gizli / capture | 3,74 | 263,02 | 35,22 | 140,81 | 0,001 | 0 | 12,20 |
| Tam / async | 3,15 | 330,92 | 2,16 | 165,13 | 79,08 | 14,48 | 11,84 |
| Gizli / async | 4,20 | 238,95 | 1,82 | 146,74 | 0,001 | 0 | 12,56 |
| Gruplar yalnız test sahnesinden çıkarılmış / async | 67,00 | 14,80 | 1,43 | 0 | 0 | 0 | 0 |
| Gruplar yalnız test sahnesinden çıkarılmış / capture | 44,08 | 22,59 | 7,32 | 0 | 0 | 0 | 0 |

İlk iki 5 s pencere tamamlandı; sonraki yanlış hair.delete method nedeniyle betik exit 1 (geçerli ölçümler diske önceden yazılmış); tekrar doğru hair.remove ile dört 4 s pencere exit 0. Her iki testte de kendi Studio örneği normal kapatma talebinde APP_EXIT=1 ve StartupCrash.log Signal 11 yeni yazıldı (DEVİR'de belirtilen, derleme bekleyen kapanış düzeltmesi). Sahneye kayıt yok.

Gizli capture 35,22 ms'nin CPU record son değeri 0,32 ms, slot wait 0,001, host read 0,54, submit 0,03, present 0,49. GPU stage mean (ms): shadow 4,59, depth 1,30, main 11,77, TAA 2,91, aerial 1,67, post 3,59, overlay 0,55, cull 0,07, sky 0,12. GPU başlıkları birbirine/duvar süresine eklenmez. Capture synchronous waitAll() maliyeti GPU tamamlanmasıdır; async normal path 1,82ms CPU. Gizli grubun ağır CPU çalışması varken GPU stage süreleri artıyor; gruplar kaldırılınca shadow 0,59/main 2,92 ve viewport 7,32ms. Dolayısıyla çizim kaynağına yeni görsel/LOD değişikliği güvenli değil: asıl iş sim + pack; capture beklemesi doğru semantiktir. Kaydedilen sahne değişmedi.

Kaynak: VulkanViewportBackend.cpp, mevcut chrono'ya dayalı 8 ayrı frame-only perf kaydı (record_cpu, slot_wait, submit, capture_wait, image_readback, host_read, present, other); waitAll ölçülüyor; cached present/failed submit çizilmiş kare sayılmıyor. GPU stage'leri host wait ile toplamayın. Abi/başlık yok. /Zs Studio 11,09s Player 10,94s exit0, gerçek Release TLog /std:c++20. Yeni build sonrası test bu sayaçların tüm çizilmiş karelerde varlığını doğrular.

Ham: docs/dev/.captures/hiz3/baseline.json ve render_baseline.json; syntax docs/dev/.captures/hiz3/checks.json. Render gök kontrolü ayrı: aynı dörtnal frame15, ilk Material sonrası ve warm project.new reopen, 16spp, 15,63/15,03s. Üst 200 satır RGB ort. 57,4906 / 77,4617 / 89,2338 ve 57,4908 / 77,4617 / 89,2337; MAE 0,0386/255. Gerçek görüntüde iki gök mavi, belirtilen kusur bu koşulda tekrarlanmadı; tüm görüntü MAE 0,7004. APP_EXIT=1; 21:33 kapanış kusuru yeniden. Son sahne görüntüleri: docs/dev/.captures/hiz3/sky_after_material.png ve sky_warm_reopen.png; sky_old_report.json. Yele hâlâ eski spec tint parlaması, yeni derlemeye görsel kabul saklı.

Yeni kabul: scripts/test/rt_hiz3_full_fur_ipc.py iki asenkron ve iki capture 4s tam pencere; hiçbirini hidden kıyasıyla PASS etme. Gizli ve yeniden açılan görünüm kontrolü, fixed_step ortalama ≤2ms, pack ort. ≤5ms, RT defer/fallback/roots/VRAM. Mevcut HIZ2 first-render test ve style/shape/lifecycle testleri ayrıca. Kapanışı çağıran kişi süreç exit code + crash dosyası zamanını doğrular. Yeni exe olmadan canlı PASS yok.
