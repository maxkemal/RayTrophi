# SAÇ-RT-2 — coat maliyeti ve sinematik RT kesişim

Kullanıcının 31 Aralık 01:12 sorusu: coat tekrar saçılmaya katılıyor mu? Evet, kaynak `hair_closesthit.rchit` her hair material için ayrı `cinematic_bounces` değerini alıyor, sahnedeki coat ve üç uzun groom 3 ve selfShadow=1; hit oluşan coat ışını da R/TT/TRT/MS + direct/deep shadow + continuation yoluna giriyor. Her kıl için ayrı saçılma değil, gerçekten kesişen ışın başına hesap. SAÇ-RT-1 referansı çıplak 22–25ms; coat 36–41ms; uzun 333–592ms (fresh dinamik hash farkı, kesin kıyas değil). 4.875.000 coat AABB slotu (toplam 6.735.480'in %72.38'i) tek dinamik BLAS ile her pozda MODE_BUILD'e giriyor; GPU trace maliyetiyle AS maliyetini ayrı ölçmek gerekir.

## İlk adım: ölçüm doğruluğu

`HairRtPrepassTiming.h`: yalnız `RAYTROPHI_HAIR_RT_PREPASS_TIMING` verilirse VkDevice başına 256 benzersiz 3 timestamp. TOP_OF_PIPE -> COMPUTE_SHADER -> ACCELERATION_STRUCTURE_BUILD; command içi expand ve build/refit birlikte sıralı; TLAS ve RT dispatch bu kapsamlara dahil değil. Kayıt sırasında wait/readback yok, var olan shutdown device idle sonrası availability ile CSV; eksik örnek NA. AS call sonucu false ise sample geçersiz; count/groom dispatch/dynamic/build bilgisi saklanır. RT camera timestamp IPC aynen. Normal üretim yolu yalnız boş token, shader/descriptor/public ABI yok. `VulkanBackend.cpp` sadece hair prepass ve cleanup noktaları. Targeted Studio compile 16.25s + link6.17s ayrı `RayTrophiStudio_RT2Profile.exe`.

`scripts/test/rt_hair_rt_prepass_ipc.py`: durdurulmuş frame15'te görünür coat sabit, 3 bounce/self-shadow A, tek tanısal bounce0, tek tanısal shadow0, orijinal B. `pose` test arasında tekrar edilmez; her render sampled guide SHA, restore material exact. Aynı scene/full-coat-long-full timeline ve gerçek GPU timestamp; no save. Çıktı `.captures/sac_rt2/profile/`. Forced linked; cold pipeline başlangıç süresi render performansından ayrı raporlanır.

## Dar shader adayının amacı

`hair_intersection.rint` bütün shadow/probe adaylarda dahi kübik B-spline derivative ve normalize ile smooth tangent hesaplıyor. `hair_shadow_anyhit.rahit` **yalnız hairAttrib.w** okur; probe hair'i doğrudan ignore eder. `hair_closesthit.rchit` tangent kullanır, fakat SkipClosestHitShader bayrağı olan ışın en yakın hit shader'ına girmez. Aday yalnız skip-closest-hit ray için hit t, u ve reportIntersection aynı iken kullanılmayan xyz tangent'i sıfırlar. Degenerate sphere de yalnız xyz hesabını atlar. Camera/bounce tangent formülü bit aynı kaynak. Geometri, BSDF, RNG, alpha, shadow attenuation, opacity, bounce sayısı, AABB, SBT/SSBO/layout aynı. İzole glslc Vulkan1.3 -O + spirv-val PASS; aday üretim SPV'sine henüz dağıtılmadı. Gerçek A/B aynı saç guide SHA, fixed frame15, 3 bounce/deep-shadow, gerçek 8 spp örnekleri; görüntü korunmaz veya hız tekrarlanmazsa reddet.

## Gerçek ölçüm — coat sorusunun kesin cevabı

Aynı pause frame15, **aynı coat guide SHA dört koşulda**, 975.000 child, 4.875.000 AABB, 1680×945, 8 spp. Her ölçümde gerçek sample index 0..7 ardışık GPU timestamp (önceki viewport örneği dışarıda). Material restore exact; no save, app/test exit0.

| Durum | GPU trace mean ms |
|---|---:|
| Coat A, 3 cinematic + deep shadow | 38.789 |
| Tanı: yalnız cinematic_bounces=0 | 27.486 |
| Tanı: yalnız selfShadow=0, 3 cinematic | 38.601 |
| Coat B, bütün orijinal ayarlar geri | 38.501 |

Coat'ta tekrar saçılma yolunun farkı yaklaşık **11.2 ms (~29%)**. Deep shadow burada ~0.2ms, anlamlı ayrım yok. Bütün kalite ayarı orijinal 3 + 1.0; azaltma yalnız tanı. İlk render wall 318.172s içinde cold linked library compile 317.716s; sıcak 8 spp 0.954–1.125s. Pipeline cold maliyeti ölçüme katılmadı.

## GPU expand/BLAS ayrı, 134/134 geçerli

| Groom / mode | AABB | n | expand med ms | BLAS med ms |
|---|---:|---:|---:|---:|
| Tam, dinamik MODE_BUILD | 6.735.480 | 39 | 28.999 | 37.251 |
| Coat-only, MODE_UPDATE | 4.875.000 | 67 | 29.262 | 4.883 |
| Coat-only, periyodik MODE_BUILD | 4.875.000 | 1 | 25.489 | 27.292 |
| Uzun-only, MODE_BUILD | 1.860.480 | 21 | 3.281 | 10.367 |

Kalan 6 kayıt görünürlük transition kısmi grooms; 0 NA. Timestamp scope, expand ve BLAS arası gerçek GPU sırası, TLAS/trace hariç. 37.25 ms tam full build'e karşı coat refit + uzun build ölçüleri 4.88+10.37 ≈15.25ms; bölünmüş BLAS için **teorik** fırsat ~22ms, gerçek kombinasyon henüz kurulup kanıtlanmadı. Coat expand durumu ayrıca ~29ms; raster cached RootBinding'in aynı bind-space RNG/bary/nearest-three kaydını RT compute'a taşıma bir sonraki yüksek öncelik. 64B×1.084.440 rooted child ≈69.4MB tek buffer; private descriptor, geniş başlık yok, cache key gerçek statik bind değişimleri; GPU submission tamamlanmadan key geçerli sayılmamalı.

Live timeline authored pose/s: full 2.166, coat 10.169, uzun 2.506, full tekrar 2.175. Bu ayrı görünürlük koşulları performans tanısı, görüntü kalite acceptance değil. Güvenli ayırma: segment SSBO tek kalabilir, BLAS AABB subrange'leri; global segment index tüm hair closest/intersection/anyhit shader'larında doğru (stochastic seed dahil), 24bit instance ID sınırı/legacy fallback, TLAS güncellemesi hair BLAS build SONRASI mevcut allowUpdate in-place yolu ve fence ile; eski TLAS destroy/recreate hazard geri getirilmemeli.

## Gölge tangent shader A/B — aday RED

İlk izole süreçte `hair.update` IPC isteği yürütülmeden iptal oldu; retry yalnız bu kesin cancel için, önce Material modunda pose, uzun guide dinamiğini yalnız disposable donmuş optical fixture için kapat (gerçek dinamik render performansı değil). Tek named device, `project.new/open` ile isolated shader runtime'da baseline → candidate → baseline; production `hair_intersection.spv` ve ana exe hiç değiştirilmedi. Bütün üç variant SHA'da tam aynı sampled guide geometry, 12 render boyunca guide hash aynen eş, same density + 3 cinematic + selfShadow=1. Linked build count 1→2→3, gerçek build_seconds **.396→.0775→.0246**; yalnız hair değişimi sıcak çok hızlı (kullanıcı hatırlattığı linked yöntem kesin). A/B source proof: shadow any-hit yalnız hairAttrib.w; candidate t,u ve shading'i koruyor.

| Variant | 2× full trace mean ms | 2× coat trace mean ms |
|---|---:|---:|
| Reference | 444.743 | 38.645 |
| Candidate | 441.817 | 38.824 |
| Reference tekrar | 447.843 | 38.612 |

Full reference iki ölçü 349.022/540.464ms, repeat 443.313/452.372ms; aday 426.298/457.337ms (~1% median kazanç, varyans içinde). Coat aday 38.777/38.871 vs 38.737/38.553 ve 38.642/38.582ms; anlamlı iyileşme yok. Aday image MAE .532–.533/255, reference repeat .533/255 (stokastik gürültü; bit eş PNG iddiası yok). **Hız kabul edilmedi**, bu nedenle candidate shader production'a dağıtılmadı, isolated shader da baseline'a döndü. App/test exit0 no crash; `.captures/sac_rt2/shader_ab_retry/`; `shader_runtime` ayrı future test için hazır.

## Devir

SAÇ-RT-2 ölçüm ve güvenli tanı teslimi; shader optimizasyonu RED, sinematik RT genel hedef KISMİ. Kullanıcı sorusu kesin ölçümle yanıtlandı. Sıradaki gerçek kazanım önceliği coat bind-root GPU cache: raster'ın 64B immutable root binding kayıtlarını RT compute'a taşımak, ~69.4MB tek device-local buffer, private descriptor beşinci binding (hit ABI aynı), gerçek statik sürüm/epoch ile invalidation. GPU tarafında per-record epoch doğrulama ve zero-init (host submission oldu diye cache valid sayma), same queue compute write→read barrier, unsupported/budget fallback, dynamic/root count değişimi ve project.new teardown testleri. Ardından ayrı short/long BLAS + TLAS ordering. Long trace matematiğinde de candidate ancak fixed-guide matched A/B (> ölçüm varyansı) ile alınır; 3 cinematic ve deep shadow korunur.
