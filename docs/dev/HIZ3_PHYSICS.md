# HIZ-3 / 1 · Görünür saç grupları için ortak fizik adımı

30 Aralık 2026. Kaynak B adayı bırakıldı. 4a01d402 kontrollü referans. **Fizik ≤2 ms kapısı henüz geçmedi**; canlı yeni-binary sonucu bekliyor. İki algoritma denemesi yapıldı; üçüncüye geçilmedi. Kullanıcının açık uygulamasına dokunulmadı, MSBuild, linkli Studio/Player veya commit yok.

## Kaynak yolu

- `HairGuideDynamicsMath.h`: gerçek kapsül AABB'leri bir kere hazırlanır. Her kılavuzun mevcut kontrol kutusu küçük güvenlik payıyla genişletilir. Kutuyla kesişmeyen kapsüller maskeden çıkar; kapsül sırası aynen korunur. Temas sonucu kontrol kutunun dışına taşarsa maske O ANDA tazelenir ve yalnız orijinal sıradaki daha sonraki kapsüllerden devam edilir. Komşu/uzunluk değişimleri her tur başında kutu içinde denetlenir. 64 üzeri kapsüller için eski sırayı dolaşan fallback var. Dar çarpışma çözümü, sürtünme ve ilk segmentin sabit kökü değişmedi. Yuvarlama paylı kare-mesafe erken çıkışı yalnız kesin ayrık çiftleri atlar.
- Kılavuzlar arası PGS sıra bağımlılığı korunur: aynı boyuna kontrol seviyesinde çiftlerin sırası aynı, farklı seviyeler birbirinden bağımsız. B'de geçici yeniden kullanılan nokta-seviyesi dizilişi, iki farklı thread'in bitişik Vec3'lerde sürekli cache hattını paylaşmasını önler. Boy/temas adımları birbirinden bağımsız bütün görünür kılavuzlar üzerinde bir OpenMP takımıyla koşar.
- `HairGuideDynamicsRuntime.h`: aynı saç sistemindeki görünür groom'lar önce serial olarak gerçek poz hazırlığı ve skin destek örneğini alır; ardından ortak batch bütün grupların 60Hz adımlarını birlikte işler. Böylece frame-local yüzey cache'i işçi thread'lerine taşınmaz. B'de mevcut boyun temas düzlemleri de aynı takımda kılavuzun son kapsül adımından hemen sonra uygulanır. Eski simülasyonun kuvvet çağrısı, temas ve tick zamanı korunur.
- Sabit 30 tick listesi stack/inline; hedef/uzunluk/aktif/root/normal, kapsül hazırlama, kutu/repulsion scratch, batch job/task dizileri groom/system durumunda kalıcı ve kapasite gerektikçe büyür. Başlangıç/bağ değişiminde tahsis yapılabilir; sıcak matematik adımında yeni vektör yok. `std::function` çağrısı sıcak fizik yolundan çıkarıldı; gerçek force-provider varsa açık zaman alan küçük function pointer view; alan yokken işlemci çağrısı yok. Geniş HairSystem.h değişmemesi için özel eski restyle imza kabuğu boş function argümanı alır.
- `HairSystem.cpp`, `HairSystem_Skinning.cpp`: gizli groom'lar, poz yüzeyi ve kılavuz hazırlığından ÖNCE atlanır (yalnız sim atlamak yeterli değildi). Gizli durum clock/pose hash geçerliliğini siler; tekrar görünürken o anki gerçek pozdan `p=prev=goals` ve clock rebase, geçmiş görünmeyen adımları yakalamaya çalışmaz. Pozu/capsule/child ilişkisi eski sistemden; çocuk yenilemesi batch'in sonuna ertelendi. Statik gizli groom tekrar görünürken de ilk poz hash'i yeniden çalışır.

## Gerçek sayı

Fixture `docs/dev/.captures/hiz3/physics/horse_all_groups.bin`: HIZ-2 son yele+perçem+kuyruk, 1312+224+896 = **2.432 gerçek kılavuz**, 16 kontrol, 24 gerçek at kapsülü. 61 dörtnal pozu; SİN-1 gerçek anahtarları 60Hz'de enterpole, HIZ-2 deri verisi. Boyun temas girdisi mevcut gerçek deri destekleri. Baseline, çalışma başındaki 4a01d402 saç matematiğinin ayrı namespace kopyası; iki çözücüye aynı Float32 giriş. C++ /O2 /GL /LTCG /openmp; her karede `memcmp` ile hem gerçek kontrol noktaları hem önceki Verlet konumları karşılaştırıldı. Sadece benchmark, başka eşzamanlı işlerin etkisi olabilir.

| Aday/thread | Önceki çözücü ms/tick | Yeni ortak batch ms/tick | p ve prev |
|---|---:|---:|---|
| A / 8 | 30,63 | 5,57 | bit eşit |
| A / 16 | 26,29 | 4,13 | bit eşit |
| B / 8 | 29,92 | 4,85 | bit eşit |
| **B / 16** | **29,37** | **3,85** | **bit eşit** |

A ölçümünün yeni temas sonrası bölümü serialdi. B hem yeni fizik hem yeni paralel final boyun temasını içerir. B maksimum 6,99ms. Her test **14.241.792 float değer** (61 × 2432 × 16 × 3 × 2) eski çözücüyle bit eşit. Aynı eski ve yeni kök/hareket/temas sonucu; kare başına poz enterpolasyonu veya renderer maliyeti bu matematik fixture süresinden çıkarılamaz. Önceki gerçek Studio adım süresi 6,7ms olduğundan bu bağımsız fixture'ın ~29ms baseline'ı Studio sonucu değildir; canlı adımın iyileşme oranını garanti etmez.

Test kaynağı `scripts/test/check_hiz3_hair_physics.cpp`; `bench_8.txt`, `bench_16.txt`, `bench_b_8.txt`, `bench_b_16.txt` aynı fixture klasöründe. Fixture compile/test ve iki karşılaştırma sonucu başarıyla alındı. Ek sıcak heap sayacı / adversarial 64+ kapsül / görünürlük runtime testi tamamlanmış sayılmaz: Guardian ek test çağrısını durdurdu. Sıfır steady-state tahsis kaynak tasarımıdır, bağımsız heap sayaç ölçümü değildir.

## Yeni canlı sayaç ve kabul

- `sim.hair.fixed_step`: *bir gerçek 60Hz crossing'de o anda adımı olan bütün görünür grupların* hedef/kapsül enterpolasyonu, ortak constraint+Verlet+temas wall time; count gerçek batch tick sayısıdır. `sim.hair.constraints`: updateAllTransforms başına bütün batch ve son sunum. Gösterilen count farkı ve total_ms farkı ile gerçek ortalama adım ölç. Hidden-only playback adım sayısı artmamalı. Görünürlük açılması ilk karede geçmiş tick'leri koşmamalı, kök yerinde ve yapay hız yok. Hedef ≤2 ms canlı henüz doğrulanmadı.
- `check_file_growth.py` çalıştırıldı: OK.
- HairSystem.cpp gerçek iki Release tlog ile **Studio 13,37s, Player 13,33s /Y- /Zs PASS**. Bundan hemen sonra null force-provider/static zero vektörünü eskiyle tam uyumlu koruyan küçük iki satır düzeltmesi saklandı; final /Zs yinelemesi gerekir. HairSystem_Skinning.cpp final /Zs araç onayı tarafından durduruldu; PASS yazılmadı. Ana ajan kullanıcıdan ek bağımsız test ve denetim onayını istiyor.
- Shader/SPV, HairSurfaceFrame, GPU packing, görünür tel/LOD sayısına müdahale yok. Tam kürk canlı kabulü ve kalan HIZ-3 maddeleri ana teslimin sorumluluğundadır.

## Son 22:00 Studio kabulü

Son kaynak HairSystem/HairSystem_Skinning Studio/Player /Zs dört TU PASS, pack check JSON. Yeni gerçek Studio full fur fixed_step 5,49–5,54ms (≤2 FAIL), constraints15,23–15,37ms/kare, gizli step/mesh_pose0. Kökler≤0,000353mm, render tekrarı history kapısı ayrı FAIL. Kapanış temiz saçlı scene APP_EXIT0. Ayrıntı HIZ3.md, .captures/hiz3/live/fur.json.
