# SAÇ-GPU-2 — statik guide GPU'da, uzun fizik KISMİ (30.12.2026)

## Karar / sınır

Statik kısa kürk hedefi **kabul**: yalnız procedural child, canonical transient cinematic indexed skin, tek bağlı mesh, identity groom transform, P2–16, rest uzunluğu 0–25 mm, force/wave/curl/frizz/roughness/gravity ve dinamik kapalı. Her guide bind kaydı numeric exact vertex ID + barycentric + bind TBN + iki kenar polar twist + rest offset/radius. Mevcut skinning output → gather → goal → cached child expansion, aynı raster VkDevice, mevcut submission; RT/Player ABI değişmedi. Normal oynatmada GPU point pozisyonları CPU'dan kopyalanmaz (25k ×4×16 = 1.60 MB/pose), bind 25k×9 vec4 = 3.60 MB cold. CPU okuma/edit/serialize/RT/BVH'de mevcut CPU referansı gecikmeli materialize edilir; GPU readback normalde yok. Gölge/renk HDR paritesi ayrı iş.

Uzun guide solver **reddedildi**; CPU 60 Hz fizik ve temas yolu değişmedi. İki aday dışında üçüncü çözüm yok:
- A: ordered serial pair pass, GPU mean 7.678 ms, median 6.739, P95 11.525; CPU 4.672. 60 ticks max p 28.309 mm, prev 28.109 mm, P99 .712 mm; 51,659/2,334,720 >.3 mm. FAIL zaman ve trajektori.
- B: çakışmasız seviyeler (37/26/41, pair counts 3146/543/2143), GPU mean .838 ms, median .596, P95 2.684; CPU 4.306 ms. 60 ticks max p 23.024 mm, prev 26.398 mm, P99 .716 mm; 51,068/2,334,720 >.3 mm. İlk adım .000365 mm, kök 0. **FAIL** .3 mm trajectory despite ~5.1x mean GPU speed; hiçbir tolerans gevşetilmedi. Tek adım yakınlığı uzun zaman doğruluk kanıtı değildir. Float/temas eşiği sapmasının ilk ayrıştığı yer sonraki fizik araştırmasının hedefi.
- Gerçek 61 pose, 2,432 long guide ×16, 24 capsule, 3 groom; persistent p/prev, reset yok. Test-only shader `scripts/test/hair_guide_solve_experimental.comp` üretim shader klasörü dışında; `scripts/test/test_hair_gpu_solve.cpp`, .captures/sac_gpu2/{native_a.log,native_unit.log}. Test shader dağıtılmadı.

## Kabul ölçümleri (RTX 3060)

Native `test_hair_gpu_goal.cpp`: 25,000 guide ×4, gerçek at rest/roll yüzeyi, max .000492/.000534 mm, root .000267/.000274 mm, radius 0. Shader v1.2 + v1.3 spirv-val; source ve Release SPV SHA256 3F2C5DADF187FA4F1BE76264B042D625DB6F22CF24E22977BE0CCD86A3F9F9AC (14,392 B); -O0 ile aynı SHA. 1 SSBO, 24 B push, 64 threads, mevcut gather layout reuse, RT ABI yok.
Canlı `rt_hair_gpu_goal_live_ipc.py` tanı modunda CPU referansını korur: gerçek GPU 2×96 samples max .000429113 mm, gather 48 max .00100005 mm. Held frame CPU switch guide SHA aynı; bright mask IoU .88755, merkez .660 px. İlk IPC çağrısı timeout (iptal, app exit0) sonra tekrar PASS.
Aday 1 normalde 8 FPS: her frame ikinci metadata/poz geçişi materialize+ikinci upload (35/35, 70 dispatch). Aday 2 ikinci upload kaldırıldı ama materialize kaldı (14.08–15.07 FPS); profiler sıra: loop.timeline_post_update → anim.renderer.state → hair.surface.mesh_pose_promote → sim.hair.gpu_goal_materialize. Neden: publishGuideDynamics sadece kapsül mesh ownership için getGroom çağırıyordu. Dar metadata scope, aynı poz iki kez hesaplanmaz, gerçek CPU tüketicileri yine sync. Son aday normal görsel 7/7 + residency: 67 playing goal/defer, 0 CPU materialize, 133 duplicate skip; pause sonrası 1 CPU materialize; held same guide SHA, mask IoU .89857 merkez .903px. Görsel atın yüzeyinde doğru, beyaz LDR yele bilinen HDR parite borcu.

1,111,872 strand (25,000 +975,000 coat, 2,432+109,440 long), full scene unchanged:
| | FPS | CPU materialize / defer / goal | pack ms/frame | surface mesh ms/frame | CPU fixed ms/tick |
|---|---:|---:|---:|---:|---:|
| normal 1 |17.297|0/72/72|2.131|9.935|6.270|
| normal 2 |18.353|0/76/76|1.956|9.564|5.730|
| capture 1 |16.184|0/68/68|1.892|9.342|5.359|
| capture 2 |16.125|0/67/67|1.947|9.650|5.441|
| reappear |18.431|0/76/76|1.993|9.397|5.581|

Full 283/283 goal dispatch; CPU materialize 0, duplicate skips 566. 7/9 inherited HIZ3 gates PASS, 30 FPS and ≤2 ms physics FAIL. Hidden 166.874 FPS (diagnostic only), step0. Reappear roots max .000361 mm; VRAM 2.262 GB. Prior correct GPU1 normal16.37–17.61, capture13.24–14.14; playing steady no CPU static guide data transfer. CPU native solver and remaining long demand still bottleneck. Kullanıcının %4 (hair kapalı), %96 (hair açık) CPU gözlemi ile uyumlu; doğrudan CPU kullanım yüzdesini bu testte ölçmedik. 60 Hz fizik ~2.5–3.5 tick/frame, OpenMP/barrier CPU işini bütünüyle kaldırmadı. Sonraki hedef: uzun guide GPU solver deterministic contact/reference ilk divergence audit, shape+demand GPU reuse; HDR ayrı.

## Derleme / teslim

Full MSBuild HostX86 PCH'yi yeniden oluşturdu ve geniş derlemeye girdi; durduruldu (normal standart tam derleme **PASS DEĞİL**). Sıfır kalan tek PlantPathScene obj aynı kaynak/bayraklarla üretildi. Son başarılı x64 release link command ve mevcut nesnelerle yalnız 7 ilgili Studio TU x64 derlenip izole aday EXE linklendi (Main, Renderer, VulkanViewportBackend, HairSystem, HairSystem_Skinning, BodyMane, RtApiHair); son iki dar düzeltme birim bazında tekrar derlendi/link 6.34 s, 0 hata. Ana `x64/Release/RayTrophiStudio.exe` SHA 2DAC676EFCCC886E7D109B2475E4ADD78DFD2B30F49602F3065610F059150329 **değişmedi**. Final test `x64/Release/RayTrophiStudio_GPU2.exe` SHA 53A8487BC4D3CAB0062E0DB92F17A42F3AB2349EF68F71B1BADA6B98131CED3E (55,190,016 B), visual app exit0, fur app exit0, no crash or forced stop; fur test fails only inherited FPS/physics thresholds. 6 Player ilgili TU /Zs, no Player exe build. Guard/IPC audit.
Kanıtlar: .captures/sac_gpu2/live_retry/visual (sample readback), live_resident/{visual_deferred,fur.json,visual_deferred_process.json,fur_process.json}, goal_native_compile.log ve goal_native_unit.log. Kullanıcı kaynakların normal Studio + Player build'ini sonraki standart derlemede alabilir; ayrı adayla gerçek GPU test yapıldı. BÖL-1 yok, GPU dynamics ve HDR sonrakine.
