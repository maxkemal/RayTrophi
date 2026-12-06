# Oyunda birleşik madde: sürekli çalışan oyunda sim nasıl yaşamalı

> **Durum:** G0/G1b/G1a/G2/G3a/G4 CANLI DOĞRULANDI — **2026-12-04: 4 Sütunlu Canlı Oyun Paketi (Indirect `liquid_transfer` + G3b GPU Player Splat/Alpha Interp + G3c `Device`/`Host` Tek Sahiplik & GPU Sıvı Probe + `GameRealtime` CFL Alt-Adım Bütçesi)** kodlama, shader (`6` shader × `vk1.2`/`vk1.1` = `18` `.spv` `spirv-val`) ve tüm statik denetimlerde (`763/763` temiz Player TU, `866` IPC metodu, `gen_player_vcxproj`/`gen_player_android_cmake`/`gen_ipc_descriptors` `--check`) **PASS**; Windows Studio + Player tek derleme sonrası canlı doğrulamaya hazır. Sıradaki: **G3d** (asenkron sim→render semafor) ve **G5** (dekor döngüsü).

Bağlı belgeler: [GAME_DOMAIN_INTERACTIONS_PLAN.md](GAME_DOMAIN_INTERACTIONS_PLAN.md) (Kıvılcım Odası, uyku
kuralları), [BIRLESIK_MADDE_DOMAIN_TASARIMI.md](BIRLESIK_MADDE_DOMAIN_TASARIMI.md),
[MATTER_SPARSE_S1_SIVI_GPU.md](MATTER_SPARSE_S1_SIVI_GPU.md), [OLCEK_MILYON_PARCACIK.md](OLCEK_MILYON_PARCACIK.md).

---

## 0. Kısa cevap

**Film simi "zaman çizelgesi + kare önbelleği" modeliyle çalışır. Oyun simi ise "bütçe + uyku + sonucu
kalıcılaştırma" modeliyle çalışmalıdır.** Bugünkü Player birincisinin canlı moduyla çalışıyor: sahnedeki her
domain açılıştan itibaren her karede adım alıyor. Bütçe, uzaklık veya uyku politikası yok, her kare de tam
bir GPU→CPU geri okumasıyla bitiyor.

Önbellek konusundaki sezgin kısmen doğru:

- **Kare dizisi önbelleği (bake) etkileşimli simde anlamsız.** Oyuncu her seferinde farklı bir girdi veriyor.
  Bugünkü `.simcache` zaten yalnız render içindir. Hız ve affine saklamaz, kaldığı yerden sürdürülemez.
- **Ama üç önbellek türü oyunda tam olarak gerekli:**
  1. **Isınmış başlangıç durumu (warm start).** Oturmuş kar, dinlenik su gibi durumlar sahne açılışında
     yeniden çözülmez, kaydedilmiş *sürdürülebilir* bir durumdan başlar. Bunun için hız ve affine gerekir,
     yani bugünkü önbellekten ayrı bir format.
  2. **Sonucun kalıcılaştırılması (outcome commit).** Sim bitince ve uyuduğunda sonucu statik bir varlığa
     dönüştürülür: kar yığını → mesh/height, boya → decal veya doku, eriyen nesne → yeni mesh. Oyunun hafızası
     grid değil, sonuçtur.
  3. **Dekor döngüsü.** Kimsenin dokunmadığı şelale, baca dumanı ve yağan kar simülasyon değildir. Bake edilmiş
     bir döngü veya shader efekti olarak çalışır.

---

## 1. Bugün kodda ne var (denetim, 2026-12-03)

### 1.1 Kare zinciri

`PlayerMain` döngüsü sırasıyla `RuntimeSceneViewer::advanceRuntime(dt)`, `stepRuntimeFrame`,
`SimulationClock::tick` ve `Game::tickRuntime` çağırır. Kurallar simden önce çalışır, bu yüzden aynı tick'te
etki ederler. Sonra `updateSimulationTimeline(live_mode=true)` ve `simulation_world.stepOnce(dt)` gelir.

- **dt değişkendir ve en fazla 1/30 s olabilir. Sabit adım ya da biriktirici yok.** 30 fps altında sim yavaş
  çekime düşer. `SimulationWorld::advance()` (sabit 1/60, en çok 8 alt adım) yazılmış ama hiçbir yerden
  çağrılmıyor.
- Her şey ana thread'de çalışır. GPU işi tick başına bir asenkron gönderimdir (`defer_compute_submit`).
- **Madde GPU adımı her karede tam bir geri okumayla biter**
  (`MatterGpuStep.inl` ~1010–1030, `endTransferBatch` çiti). Bütün parsellerin konum, hız ve affine verisi
  indirilir, NaN taraması yapılır ve host'a yazılır. Kompakt değilse yoğun MAC hızı da iner. Madde GPU'da
  yerleşik değildir. Maliyet N ile doğrusal büyür ve kare kendi içinde senkronlaşır.

### 1.2 Başlatma ve uyku

- **Sahne açılınca her domain otomatik başlar.** Bunun için domain'in geçerli olması yeter:
  `enabled && res>0`. Oyun katmanından açıp kapatma, uyutma veya uyandırma yolu yok.
- Var olan boşta kapıları fizikseldir, oyuna ait değildir:
  - **Boş sıvı** atlanır.
  - **Kaynaksız ve içeriksiz gaz** atlanır. Gaz şeridinin GPU tamponları boşken bile her karede `ensure` edilir.
  - **MPM domain uykusu** (`MatterMpmSleep`) devrededir. Bütün parseller üç kare dinlenince alt adım
    çalışmaz. Ölçüm: 83k kar uyurken 16,7 ms, uyanıkken 123 ms. Kuvvet alanı, sıvı, elastik parsel veya
    hareketli collider varsa domain uyumaz. Oyuncu kapsülü kinematik collider olduğu için oyuncu yakınken
    MPM uyumaz.
  - **DEM tane uykusu** zayıftır: 1,3M tanede 1,125× kazanç.
- `RuntimeQualityTier` simi hiç etkilemiyor. Yalnız gölge, TAA ve RT ayarlarını değiştiriyor.

### 1.3 Bellek

- **VRAM içerikle değil çözünürlüğün küpüyle ölçeklenir.** Bir domain için 25–30 yoğun grid tamponu açılır.
  Model hücre başına yaklaşık 224 B (sıvı) ve 128 B (gaz) varsayıyor, pratikte daha fazla tutuyor:
  100k kar, 222³ grid ile 4,2 GB grid tamponu kullandı.
- Parçacık akışları küçüktür (parsel başına ~160–200 B). Büyürken 1,5× genişler, hiç küçülmez.
- Sparse tile yalnız kısmen bağlı. Kompakt sahip yalnızca sıvı şeridinde basınç, viskozite RHS ve
  MAC/FLIP'i kapsar. Hücre alanları, gaz ve host `FluidGrid` yoğun kalır.
- `enabled=false` VRAM bırakmıyor. Tamponlar ancak bütün domain'ler silinince serbest kalır.

### 1.4 Sim → oyun

- `SimBridge::tick` 5 Hz'de çalışır ve yalnız host AABB'lerine bakar.
  - `fluid.submerged` yalnız **eski** `fluid_objects` kutularını yokluyor.
  - `hazard.fire` yalnız **eski** `gas_volumes` kutularını yokluyor ve
    `kGasVolumeRuntimeEnabled=false` olduğu için **hiç ateşlenemez**.
  - **Birleşik domain'ler hiç yoklanmıyor.**
- `structure.melted` kayıtlı bir olay türü ama hiçbir yer onu üretmiyor.

### 1.5 Kurallar → sim

- `sim.set_force_field`, `sim.emit_burst` ve `msf.ignite` uygulanmış durumda. Ama domain başlatma, durdurma,
  uyutma veya tohumlama eylemi yok.

### 1.6 ★★★ İki sessiz arıza (okumayla, canlı doğrulanmadı)

1. **Canlı oyunda kuvvet alanına dokunmak BÜTÜN akışkan/madde domain'lerini başa sarıyor.** Zincir şöyle:
   - `touchForceFields()` → `invalidateSimCacheAfterCurrentFrame()`.
   - Canlı modda `sim_timeline_frame_ == -1` olduğu için bu `invalidateRigidBodySimulationCache()`'e düşer
     ve `last_sim_config_sig_ = 0` olur.
   - Sonraki tick imza değişikliği görür ve `resetSimulationToStart(true,true)` çağırır
     (`scene_data.h` ~7265–7308).
   - Bu yüzden `msf.ignite` iki kez başa sardırır: geçici termal alanı açarken bir kez, süpürürken bir kez.
     `sim.set_force_field` da başa sardırır. Tek seferlik tohumu olan domain'ler silinir. Player
     `rewind_to_start` isteğini yok sayar.
   - **Kıvılcım Odası tasarımı tam olarak bu yola basacak.** Belirti "ateş yakınca su/kar kayboldu" ya da
     "ateş hiç tutmadı" olur, ve makul göründüğü için bug diye raporlanmaz.
2. **Gaz envanteri hatası bütün OYUNU dondurur.** Hata gelince `simulation_stopped_` set edilir.
   `advanceRuntime` bundan sonra `stepRuntimeFrame`'den önce döner, yani oyuncu kontrolcüsü ve kurallar da
   durur. Proje yeniden açılana kadar böyle kalır.

Ayrıca Playtest anlık görüntüsü sim durumunu kaydetmiyor. Stop sonrası simin başlangıca dönmesi bilinçli bir
tasarım değil, timeline yolunun yan etkisi.

---

## 2. Önerilen model: sim bir "oyun sistemi"dir, timeline değil

### 2.1 Maddenin oyundaki üç rolü (yazar seçer, motor ona göre çalıştırır)

| Rol | Örnek | Çalıştırma | Bellek |
|---|---|---|---|
| **Dekor** | Şelale, baca dumanı, uzak kar yağışı | Sim yok. Bake edilmiş döngü (flipbook/VDB/splat dizisi) veya shader. | Sabit ve küçük; önbellek burada anlamlı. |
| **Olay** | Kibrit → ateş, balon patlaması → boya sıçraması, kırılma tozu | Olay yerinde canlı başlar, N saniye sonra yerleşir, uyur, sonucu kalıcılaştırır ve domain bırakılır. | Havuzdan alınır, geri verilir. |
| **Kalıcı etkileşimli** | Oyuncunun yürüdüğü su birikintisi, kar alanı | Canlı çalışır. Oyuncu uzaklaşınca uyur, sonra derin uykuya geçer. | Küçük grid (≤64³), oyuncu bölgesinde. |

Bugün her şey üçüncü satır gibi davranıyor, hatta onun da uykusuz hali gibi. Oyun maliyetinin büyük kısmı ilk
iki rolü canlı sim olmaktan çıkarınca kendiliğinden düşer.

### 2.2 Domain çalışma durumları (fiziksel süreç durumundan AYRI)

`GAME_DOMAIN_INTERACTIONS_PLAN.md`'deki ayrımı genişletiyorum:

```
Dormant ──wake──▶ Active ──settle/far──▶ Asleep ──far+timeout──▶ Dormant
   ▲                 ▲                      │
   └──── release ────┴──────── wake ────────┘
```

- **Active:** her sim adımında adım alır.
- **Asleep:** VRAM yerinde kalır, adım yoktur. Uyanması anlıktır. Bugünkü MPM uykusu bu durumun fiziksel
  alt kümesidir.
- **Dormant:** grid VRAM'i bırakılır. Parçacık durumu host RAM'de (parsel başına ~200 B) veya sürdürülebilir
  anlık görüntüde tutulur. Uyanınca bir kerelik yükleme maliyeti ödenir. Bu maliyet ölçülüp bütçeye
  yazılmalı.
- **Geri dönüşte açık kural:** uykuda geçen süre GPU'da tek büyük adımla telafi **edilmez**. Bu kural planda
  zaten yazıyor.

### 2.3 Uyandırma kararı (tek yer, oyun katmanında)

Uyanıklık için puan, şu sinyallerin birleşimi:

- oyuncuya uzaklık ve görünürlük,
- etkin bir etkileşim (kibrit tutuluyor),
- bekleyen solver işi (yanma sürüyor, sıvı hâlâ akıyor),
- yakında etkilenen bir aktör.

Giriş ve çıkış eşikleri ayrıdır (histerezis). Puan sırasına göre **global sim bütçesi** dağıtılır:
`RuntimeQualityTier` başına ms/kare ve en fazla etkin domain sayısı. Android için ilk hedef 1 etkin domain,
masaüstü için 2–3. Bütçe aşılınca en düşük puanlı domain önce "yarı hız"a düşer, sonra uyur.

### 2.4 Sabit adım

Oyun simi sabit dt ile ilerlemeli (1/60 ya da maliyetli domain için 1/30) ve biriktirici kullanmalı.
Tick başına alt adım sınırı olmalı. Sınır aşılınca yavaş çekim kabul edilir ve sarmal (spiral of death)
engellenir. `SimulationWorld::advance()` bunun hazır iskeleti.

Domain başına **sim hızı ≠ render hızı**. 30 Hz'de adım atan bir sıvı, splat konumları ara değerlenerek
60 Hz'de gösterilebilir. Bu, sıvının kendi saati (multirate) fikrinin oyun ölçeğindeki karşılığı.

### 2.5 GPU'da yerleşiklik (en büyük yapısal kalem)

Oyunda her karede tam geri okuma kabul edilemez. Hedef şu:

- render splat/hacim verisini doğrudan GPU tamponundan okur;
- host'a yalnız **toplu küçük sonuçlar** iner: bölge başına en yüksek sıcaklık, doluluk oranı, yanma var/yok,
  ortalama akış;
- bu iniş asenkron ve 1–2 kare gecikmeli olur, ve 5 Hz yeter.

Tam parsel geri okuması yalnız Studio, kaydetme ve hata ayıklama için kalır. Bu iş S1 (cihazda yerleşik durum)
planının oyun tarafından istenen hali. Sparse genişletmesinden **önce** gelmeli, çünkü oyunda maliyetin
çoğu grid aritmetiği değil, N'e bağlı host işi ve kare içi senkronizasyon.

### 2.6 Bellek politikası

- Oyun domain'i **küçük ve yerel** olmalı. VRAM çözünürlüğün küpüyle büyüdüğü için tek bir büyük domain
  yerine olay yerinde açılan küçük domain'ler kullanılmalı (ör. 48³–64³, 5–10 cm voxel).
- **Domain havuzu:** sabit sayıda önceden ayrılmış grid yuvası olur ve "olay" rolündeki domain'ler buradan
  kiralanır. Oyun ortasında `vkDeviceWaitIdle` çeken tampon yeniden boyutlandırması olmaz. Bu, büyüme ve
  küçülme sırasındaki çit beklemesini oyun döngüsünden çıkarır.
- `enabled=false`/Dormant gerçekten VRAM bırakmalı. Bugün bırakmıyor.

### 2.7 Oyun kayıtları

Kayıt grid tutmaz. `game_design` kayıtları zaten öyle çalışıyor, sonuç tutuluyor (ateş söndü, kapı eridi).
Kalıcılaştırılmış sonuçlar (mesh, decal, doku) sahne varlığı olarak kaydedilir. Isınmış başlangıç durumu
sahneyle birlikte paketlenir.

---

## 3. İş sırası (öneri)

Her madde CLAUDE.md §1'e göre IPC/Python/yetki/tarifle birlikte gelir.

| Parti | İş | Neden bu sırada |
|---|---|---|
| **G0** | §1.6'daki iki arızayı düzelt. (a) Canlı modda kuvvet alanı ve ignite düzenlemesi başa sarmamalı; canlıda "önbelleği düşür" ile "başa sar" ayrı işler. (b) Gaz hatası yalnız o domain'i durdurmalı, oyunu değil. (c) Playtest Start sim durumunu da yakalamalı, Stop onu geri yüklemeli. | Kıvılcım Odası kabulü (`msf.ignite`) bunlar olmadan sessizce yanlış sonuç verir. |
| **G1** | Domain çalışma durumları (Active/Asleep/Dormant) + uyandırma puanı + global bütçe + sabit adım biriktirici. IPC: `sim.runtime_status` (etkin domain, adım sayısı, ms, durum), `sim.domain_policy` (rol, eşikler, bütçe). | Plan'daki "uyuyan domain adım almaz, IPC izinde görülür" kabulünün altyapısı. |
| **G2** | Birleşik domain'ler için oyun probları: GPU'da bölge indirgeme ve asenkron okuma. `hazard.fire` sıcaklık/yanmadan, `fluid.submerged` doluluktan, `structure.melted` MSF'den üretilir. Eski kutu probları sökülür. | Bugün sim → oyun bağı birleşik domain için ölü. |
| **G3** | GPU yerleşikliği: host tüketicisi yoksa tam parsel geri okuması atlanır, render GPU tamponundan okur. | N'e bağlı en büyük maliyet. Önce ölç (`rt.perf`), sonra sök. |
| **G4** | Sürdürülebilir durum anlık görüntüsü (hız + affine + MPM/DEM durumu) + sonucu kalıcılaştırma (uyuyan domain → mesh/decal/doku, sonra domain bırakılır). | Isınmış başlangıç + olay rolünün kapanışı. |
| **G5** | Dekor rolü: domain'i döngü olarak bake edip Player'da sim'siz oynatmak. | Kolay ve görsel kazanç; ama önce G1'de rol alanı gerekiyor. |
| **G6** | Android bütçe ölçümü: tek etkin domain, uyanma süresi, kare süresi. | Plan §4. Sayıları buradan alıp tier tablosuna yaz. |

### Kabul ölçütü örneği (G0+G1, Kıvılcım Odası)

1. Oyuncu kibriti uygular. `sim.runtime_status` ilgili domain'i `Active` gösterir ve diğer domain'lerin
   seed/parsel sayısı **değişmez**. Bu, başa sarmanın olmadığını kanıtlar.
2. Oyuncu komşu odaya geçer. Gecikmeden sonra domain `Asleep` olur ve adım sayacı artmaz.
   Sınırda gidip gelince durum titreşmez.
3. Oyuncu geri döner. Aynı sıcaklık ve yakıt alanından sürer, ignite tekrar uygulanmaz.
4. ★ Sinsi başarısızlık: domain `Asleep` görünüyor ama GPU zamanı düşmüyor. Bayrak durumu ölçmüyor demektir.
   Durum alanıyla `gpu_kernel_timings`'i birlikte oku.

---

## 4. Açık sorular (kullanıcı kararı)

1. İlk hedef oyun hangi rolü istiyor: yalnız olay (ateş, boya) mı, kalıcı etkileşimli (su/kar alanı) mı?
   G4/G5 sırası buna bağlı.
2. Android'de sim hiç olacak mı, yoksa Android "dekor + kalıcılaştırılmış sonuç" ile mi yetinecek?
   Bu, G3'ün önceliğini belirler.
3. Sabit sim hızı: varsayılan 60 Hz mi, maliyetli domain'ler için 30 Hz + ara değerleme mi?

### G0 uygulama (2026-12-03, YAZILDI derlenmedi)

Üç sessiz arıza kapatıldı (Zs PASS: RtApiGame, RtApiFluid, RuntimeSceneViewer, Studio+Player).

1. **Canlı modda örtük geri sarma.** Zincir doğrulandı: `touchForceFields()` -> `invalidateSimCacheAfterCurrentFrame()`
   (`sim_timeline_frame_==-1` iken) -> `invalidateRigidBodySimulationCache()` imzaları sıfırlar -> sonraki tick imza
   bloğu `resetSimulationToStart(true,true)` -> bütün domain'ler tohuma döner, tek seferlik tohumlar silinir.
   `msf.ignite` ve `sim.set_force_field` böyle sıfırlıyordu. Düzeltme `scene_data.h` imza bloğunda
   (`updateSimulationTimeline`, "GAME RUNTIME'S LIVE FREE-RUN NEVER REWINDS"): `live_mode && !playing &&
   sim_live_never_rewinds_` ise değişiklik yerinde benimsenir (yeni taban imza, RAM önbelleği düşer, sim devam eder),
   `last_sim_rewind_.absorbed=true` ile IPC rewind geçmişinde görünür. Bayrak (`setSimLiveNeverRewinds`) Player'da
   her tick (`RuntimeSceneViewer.cpp`), Studio'da Playtest Start/Stop arasında (`RtApiGame.cpp`) açık; Studio'nun
   kendi Live Update'i ve zaman çizelgesi davranışı DEĞİŞMEDİ. Diğer tetikleyiciler: `sim.emit_burst`
   (`spawnParticle` -> `invalidateScriptSimulation`: yalnız önbellek + resync, geri sarma YOK), `deleteObject`/
   `instantiatePrefab`/`updateWorldClimate`/ışık/physics imza değiştirirse artık aynı kapıdan benimsenir.
   Seed-drift ve fps_changed: canlıda fps sabit 24, drift koruması zaten geri sarmaz.
2. **Gaz hatası oyunu donduruyordu.** `RuntimeSceneViewer.cpp`: `simulation_stopped_` (alan silindi) ve erken
   `return` kaldırıldı. Hata domain'e özgüdür (`gas_inventory_error` -> ParticleSimulation.cpp ~8470 held domain'i
   kendisi atlar); artık hata mesajı değişince bir kez loglanır, `simulationStatus()` `error` verir ve `stopped`
   = hata var. Kontrolcü/kurallar/HUD akar. Studio `scene_ui.cpp` yalnız zaman çizelgesi oynatmasını duraklatır
   (oyun zaten akıyor). Saat değişikliği gerekmedi.
3. **Playtest Stop temiz başlangıç.** `RtApiGame.cpp` stop: snapshot restore sonrası `msfClearIgnitionFields()`
   (yeni, `RtApiFluid.cpp`: izlenen ignite alanlarını siler, `g_igniteFields` temizler; snapshot yalnız Play
   anındaki alanları geri yazdığı için bunlar kalıyordu) + `resetFluidSimulation()` (sim.reset ile aynı) +
   bayrak kapatılır.

**Test:** (a) Player/Playtest'te `msf.ignite` sonrası bir sıvı domain'in parçacıkları yerinde kalmalı; `sim_cache.status`/rewind
geçmişinde `absorbed:true` kaydı. (b) Gaz hatası enjekte et (held domain): oyuncu hareketi/HUD/kurallar sürmeli,
log'da tek satır. (c) Playtest Stop: tohum durumu, `force_fields` içinde `MsfIgnite*` yok.
**Sinsi başarısızlık:** `absorbed:true` her imza değişiminde yazar — sıvı bir kural eylemiyle SESSİZCE yeni ayarla
devam eder; "tohuma dön" bekleyen bir test artık geri sarılmadığı için yanlış-pozitif geçebilir. Ayrıca Studio
Playtest sırasında zaman çizelgesi `playing` ise bayrak devre dışı kalır (canlı dal çalışmaz).

### G1b uygulama (2026-12-03, YAZILDI derlenmedi)

**Ne:** canlı sim artık sabit adımlı. `SimulationClock::tick` (`RuntimeSimulationClock.cpp`) gerçek dt'yi
biriktirir, `1/sim_hz` boyunca tam adımlar atar (varsayılan 60 Hz; `MobileLowPower` katmanında 30 Hz), tick başına
en çok `max_steps_per_tick` (=2) adım. Üst sınırı aşan süre **atılır** (yavaş çekim, sarmal yok) ve
`dropped_seconds_total`'a yazılır. Bir tick'te hiç adım çıkmazsa sim tarafı SIFIR iş yapar: GPU bekleme çiti,
`updateSimulationTimeline`, `stepOnce`, geri okuma, `submitAsync` yok; kurallar/`live_tick` kancaları/wet paint
yine her karede çalışır (sıra sözleşmesi aynı: kurallar sim adımından önce). Timeline/bake yolu DEĞİŞMEDİ
(`!live_mode || playing`). Paused Playtest tek adım `kStudioPlaytestStepSeconds` ile tam 1 adım atar,
biriktiriciyi atlar.
`SimulationWorld::advance()` + `accumulator_` SÖKÜLDÜ (tek yol: saatteki biriktirici). `updateSimulationTimeline`
yeni `live_steps` parametresi alır, canlı dalda döngüyle `stepOnce` + parça/yapısal impuls işleme adım başına, render
hacim senkronu tick başına bir kez. Saat her canlı tick'te dünyanın `fixed_dt`'sini gerçek adıma eşitler (msf.ignite
`span = duration/fixed_dt` karelerini artık doğru sayar; önceden 60 Hz varsayardı ama kare = render karesiydi).

**Render ara değerleme:** `alpha = biriktirici/adım`. `SceneData::captureSplatInterpolationPrev()` (scene_data.h,
tanım `DomainSplatRenderBridge.inl`) her tick'in SON adımından önce her splat domain'in konum+`particle_id`'sini
kopyalar (yalnız domain gerçekten ilerlediyse, `state.version` değiştiyse). `syncDomainFluidParticleInstances`
`lerp(önceki, şimdiki, alpha)` çizer. **Parçacık sırası KARARLI DEĞİL:** `FluidParticles::removeSwap` son parçacığı
deliğe taşır, `orderMatterGrainsByCell` taneleri yeniden sıralar, `gatherFrom` seçilmiş sıra kullanır. Bu yüzden
eşleme **kimlikle** (`particle_id`); sıra aynıysa doğrudan indeks, değilse bir kez (snapshot,sürüm) çifti başına kurulan
`prev_index` tablosu. Yeni doğan parçacık kendi konumunda çizilir (sayı değişimi tüm domain'i kesmez); bir adımda >2 voxel
giden parçacık (ışınlanma: reseed, rewind) lerp edilmez. Atlanan adım olursa alpha=1. Görsel örnek (visual samples)
domain'leri, köpük/whitewater, gaz ve hacim ızgaraları ara değerlenmez (adım hızında kalır). `alpha` değişince sync
atlama testi (`FluidSourceState::interp_key`) açılır; yani adımlar arası kareler parçacık gezisini yeniden yapar
(CPU, geri okuma yok).

**IPC / Python:** `sim.runtime_config` (parametresiz = oku; `sim_hz` (0=otomatik veya 1..1000), `max_steps_per_tick`
(1..16), `interpolate`) -> `{config, status}`; `status`: `steps_last_tick`, `steps_total`, `idle_ticks`,
`dropped_seconds_total`, `dropped_seconds_last_tick`, `accumulator_seconds`, `alpha`, `interpolated_domains`.
Python `rt.sim.runtime_config(sim_hz=, max_steps_per_tick=, interpolate=)`. Çekirdek `rtapi::simRuntimeConfig`
(`RtApiSimulationTransport.cpp`); yetki `sim.` önekiyle SceneWrite (okuma da). G1a `sim.runtime_status` ekleyince
aynı alanlar oraya da taşınabilir.

**Adım-başına-kare varsayan şeyler (denetim):** `live_tick` kancaları, `Game::tickRuntime`, SimBridge 5 Hz yoklaması
duvar saatiyle çalışır, etkilenmez. `msf.ignite` kare aralığı yukarıda düzeltildi. Kırılma etkisi (`processFractureImpacts`)
adım başına çalışır. ★ Açık: kinematik collider sağlayıcısı hareket geçmişini ADIM başına örnekler; render <60 fps iken
tick'te 2 adım çıkar, oyuncu kapsülünün tüm yer değiştirmesi birinci adımda (2x hız), ikincisinde 0 görünür.
Gerçek canlı doğrulama gerek (hızlı oyuncu + akışkan).

**Test:** (1) Player'da `sim.runtime_config` oku: `steps_last_tick` 144 Hz render'da çoğu tick 0/1, `idle_ticks`
artmalı; `perf.list`'te `simulation.timeline` yalnız adım tick'lerinde dolu. (2) `interpolate` false/true A/B:
`interpolated_domains` 0 -> N; sıvıda 60 Hz altı titreşme azalmalı. (3) `sim_hz`=30 ile `steps_total` ~yarıya düşer, hareket
hızı (duvar saati) aynı kalmalı. (4) Playtest duraklat + Step: tam bir adım (`steps_total` +1).
**Sinsi başarısızlık:** ara değerleme gerçek zamandan yavaş çalışan simi GİZLER (sim adım tavanına çarpıyor, hareket
yine akıcı görünür). Resme değil `dropped_seconds_total` büyüyor mu / `steps_total` duvar saatini yakalıyor mu diye bak.
İkincisi: parçacık sayısı/sırası her adım değişen domain'de lerp kimlik tablosunu her adım yeniden kurar (O(N) hash)
ve bu maliyet "interpolate" A/B'sinde görünür; `alpha` hep 1 kalıyorsa (`dropped` sürekli) ara değerleme hiç çalışmaz.

### G1a uygulama (2026-12-03, YAZILDI derlenmedi)

**Ne:** oyun çalışma zamanı için domain zamanlayıcısı. Yalnız CANLI çalışma zamanında (Player, Studio Playtest) devrede;
Studio editörü/timeline yolu etkilenmez, playtest bitince bütün domain'ler Active'e döner.
**Nerede:** `include/Physics/SimDomainScheduler.h` + `src/Physics/SimDomainScheduler.cpp` (oyun adı bilmez; odak noktası
`registerFocusProvider`, kamera her zaman odak; oyuncu kapsülünü `src/Game/GameDomainFocus.cpp` kaydeder). Tek çağrı satırı
`RuntimeSimulationClock.cpp` tick başında. Domain başına yazılı politika `SimulationGridDomainDesc`'te
(`runtime_policy` AlwaysActive/Proximity/Manual, `wake_radius_m`, `sleep_radius_m` > wake, `sleep_delay_s`, `dormant_after_s`
0=asla, `runtime_priority`); proje dosyasında `runtime_policy` nesnesi (ProjectManager + SceneSerializer), panelde
"Runtime Policy (Game)". Canlı durum `ParticleSimulationSystem::gridDomainRuntimeSlots()` (serileşmez, geri sarmada kaybolmaz).
Adım döngüsü (`stepGridDomains`): Asleep/Dormant domain için HİÇ upload/dispatch/okuma yok, parçacıklar ve render sürer;
Dormant ayrıca GPU grid tamponlarını bir kez bırakır (parçacıklar host'ta). Uyanışta uykuda geçen süre telafi edilmez.
Odak mesafesi = domain AABB'sinden en yakın odak noktasına. Etkileşim uyandırması: etkin, sonsuz olmayan bir kuvvet
alanı (msf.ignite'ın termal darbesi dahil) AABB'ye `falloff_radius` içinde değiyorsa domain var oldukça uyanık kalır.
Sınır: `max_active_domains` uygulanır (öncelik, sonra mesafe); AlwaysActive/etkileşim/açık-uyandırılmış domain'ler limitle
uyutulmaz, aşarlarsa `over_limit` raporlanır. `sim_budget_ms` v1'de YALNIZ raporlanır (`over_budget`, son
`simulation.timeline` host süresine göre), uygulanmaz. Tier varsayılanları: MobileLowPower 1/8 ms, DesktopBalanced 2/12,
DesktopHigh 4/20; tier değişince elle değerler silinir.
**IPC / Python:** `sim.runtime_status` (domain başına durum + global), `sim.runtime_config` (G1b'nin yöntemi genişletildi:
`max_active_domains`, `sim_budget_ms`, `reset_to_tier_defaults`; cevapta `scheduler` alanı), `sim.domain_policy` get/set,
`sim.domain_wake`, `sim.domain_sleep`. Python `rt.sim.runtime_status/domain_policy/domain_wake/domain_sleep` +
`runtime_config(max_active_domains=,...)`. Kural eylemleri `sim.domain_wake` / `sim.domain_sleep` {domain}. Hepsi Player IPC
politikasında açık (Player'da test şart; yazılan politika Player'da kalıcı değil).
**G3 notu:** Dormant bırakmadan önce host kopyasını güncelleyecek tek çağrı yeri `ParticleSimulation.cpp`
`stepGridDomains` içinde "G3 hook" yorumunun olduğu yerdir; bugün host kopya her adım indirildiği için geçerli.
**Test (IPC):** (1) `sim.domain_policy domain=D policy=proximity wake_radius_m=5 sleep_radius_m=8 sleep_delay_s=1
dormant_after_s=3`; Player'da uzaklaş: `sim.runtime_status` -> `state` active -> asleep -> dormant, `steps` DURMALI.
(2) Yaklaş: active, `wake_reason=proximity`. (3) `policy=manual`: açılışta asleep; `msf.ignite` yakınında `wake_reason=interaction`,
alan silinince tekrar uyur. (4) `sim.runtime_config max_active_domains=1` iki yakın domain: düşük öncelikli `budget_limit`.
(5) Studio editörde (playtest yok) hepsi active, `global.live=false`.
- **2026-12-03 denetim düzeltmesi:** `src/Physics/Fluid/MatterDomainSources.inl` içindeki üç akış/doğum noktasına (`liquidSourceActive`, planlama döngüsü, ana yayım döngüsü) `gridDomainRuntimeSkipped(...)` koruması eklendi (`Asleep`/`Dormant` domain'lere kaynak sızıntısı önlendi); `android/app/src/main/cpp/player_sources.cmake` 4 yeni G1a `.cpp` dosyası için yenilendi.
**Sinsi başarısızlık:** domain `asleep` görünür ama GPU süresi (`perf.gpu_kernel_timings`) düşmez: başka tüketici
(RT köprüsü, MSF ambient, buharlaşma, hacim yayını) hâlâ o domain'e dokunuyor, `steps` ise sabit kalıp durumu temiz gösterir.
`steps` ile GPU süresine BİRLİKTE bak. İkincisi: `Manual` domain açılışta uyur, tohumu adım döngüsünde uygulanıyorsa hiç
tohumlanmaz (beklenen: önce `sim.domain_wake`). Üçüncüsü: kamera de odaktır; serbest kamera uzaktaki domain'i uyandırır.

### G2 uygulama (2026-12-03, YAZILDI derlenmedi)

**Ne:** Oyun probları artık kutu testi değil, birleşik domain'lerden ÖRNEKLENEN değer. Motor tarafında oyundan habersiz
bir probe servisi (`Fluid::DomainProbe`), üstünde `Game::SimBridge`.

**Nerede:**
- `include/Fluid/DomainProbe.h`, `src/Physics/Fluid/DomainProbe.cpp` — servis. `sampleDomainProbe(scene, id, merkez, yarıçap)`,
  `sampleMeltedStructures(scene, readback_iste)`, adım kancası `domainProbeGasStep` (ParticleSimulation.cpp `stepGridDomains`
  döngüsünde `publishGas`'tan hemen sonra tek çağrı).
- `shaders/sim_domain_probe.comp` (+ `.spv` iki yere, `compile_sim_shaders.bat`, `SimulationComputeVulkan.cpp` kayıt satırı:
  4 tampon, 60 B push). Tek workgroup, atomik yok, host temizliği yok: yarıçaplı bir KÜRE'yi (en çok 96³ hücre kutusu)
  indirger -> max/ort. sıcaklık, max alev (interaction alanı), max yakıt, hücre sayısı, sonlu olmayan sayısı.
- `src/Game/GameSimBridge.*` — yeniden yazıldı; `src/Game/GameModule.cpp` — `hazard.fire_exit`, `fluid.surfaced` kayıtlı.
- IPC/Python: `sim.probe {position, radius?, probe?}` (`Api/SimProbeApi.h`, `RtApiSimProbe.cpp`, `RtIpcSimProbe.cpp`,
  `RtPythonSimProbe.cpp` -> `rt.sim.probe`), yetki `Read`, overlay satırı, `audit_ipc_capabilities.py` aynasına eklendi.
  Dönüş: `liquid` / `heat` / `surface` blokları, `melted_structures`, `bridge` (köprünün son değerleri), `bridge_config`.

**Veri kaynağı ve gecikme (değer başına):**
| Değer | Kaynak | Gecikme |
|---|---|---|
| `liquid.fraction/depth_m/particles` | host parçacık KONUMLARI (hız/affine/sıcaklık OKUNMAZ; G3 ile uyumlu), yalnız küreyle örtüşen domain'lerin doğrusal taraması; sıvı ayrımı `constitutive_model`, don/yanmış parsel elenir | aynı kare |
| `heat.temperature_k_*`, `flame_max`, `fuel_max` | GPU küre indirgemesi + `submitWithReadback/collectReadback` (32 B), probe başına en çok 10 Hz; CPU/yerel-grid'de aynı indirgeme host gridde | 1-2 kare (+ <=0,1 s) |
| `surface.temperature_k_max` | MSF host aynası (readback'e bağlı) | son readback (köprü 2 Hz ister) |
| `structure.melted` | MSF `state[5]` (melt) host aynası, yalnız `meltable` madde | son readback, 2 Hz |

Gaz host aynası AÇILMADI. Parçacık sıcaklığı (erimiş metal, sıcak DEM) örneklenmiyor: G3 sonrası host'ta garanti değil;
sıcak parçacık için ileride aynı küre indirgemesinin parçacık sürümü gerekir.

**Olaylar:** `fluid.submerged` / `fluid.surfaced` (ayaktaki 0,3 m küre: açılış >= 0,30, kapanış <= 0,10 doluluk; `value` =
doluluk, eskiden sabit 1.0'dı), `hazard.fire` / `hazard.fire_exit` (gövde+ayak kürelerinde alev >= 0,15 / sıcaklık >= 450 K
veya gövdedeki en sıcak MSF yüzeyi; kapanış 0,05 / 400 K), `structure.melted` (eriyen yüzey payı >= 0,25, yeniden silah <= 0,10;
`target` = nesne, `position` = erimiş elemanların ağırlık merkezi). Eşikler `SimBridgeConfig` (`bridge_config` olarak okunur).
**Blackboard (scene):** `sim.liquid_depth`, `sim.liquid_fraction`, `sim.temperature_k`, `sim.fire_intensity`,
`sim.surface_temperature_k`, `sim.probe_status`. Ölçülemeyen kanalın anahtarı SİLİNİR (eski değer bırakılmaz).

**Legacy kararı (§5):** `scene.gas_volumes` yolu SÖKÜLDÜ (`kGasVolumeRuntimeEnabled=false`, hiç ateşlenemezdi).
`scene.fluid_objects` YAŞAYAN bir özellik (UI + `rt.fluid` ekliyor) ama kutu testi söküldü; gerçek parçacıklarından örneklenir
(`domain_state="legacy"`).

**Durum dizgesi (her kanalda):** `measured` | `pending` | `no_sources` (o kanalı simüle eden hiçbir şey küre içinde yok: kesin yokluk)
| `no_data:<neden>` (`domain_dormant`, `asleep_never_measured`, `gas_never_stepped`, `gas_field_not_resident_and_host_stale`,
`msf_not_read_back`, `domain_not_built`, `domain_dormant_no_particles`, ...). Köprü: `no_sources` = kesin yok (0 yazar, çıkış
olayı verir); `no_data` = durumu TUTAR, olay üretmez. Uyuyan (Asleep) domain son durumundan cevap verir (`domain_state` raporlanır).

**Test (IPC, boş sahnede, Studio ve Player):**
1. `sim.probe position=[x,y,z] radius=0.5 probe=t1` iki kez (arada >=3 kare). Sıvı havuzunun içinde: `liquid.status=measured`,
   `fraction` > 0,3, `depth_m` ~ su sütunu. Havuzdan 2 m yukarıda: `depth_m=0` (hâlâ `measured`). Domain dışında: `no_sources`.
2. Yanan bir gaz domain'inde (ör. odun ignite): ilk çağrı `heat.status=pending`, ikincisi `measured`, `temperature_k_max` > 450,
   `age_s` < 0,5, `source=gpu_reduction`. Soğuk/boş domain: `measured` ve `flame_max=0` — ya da `no_data:gas_never_stepped`.
3. `sim.domain_sleep` ile yanan domain'i uyut: `heat` ESKİ değeri `domain_state=asleep` ile vermeli, `age_s` artmalı.
4. Oyuncu: `game.blackboard` `sim.probe_status`; havuza gir/çık -> `fluid.submerged`/`fluid.surfaced` bir kez; alevden geç ->
   `hazard.fire` / `hazard.fire_exit`; eriyebilir nesneyi (demir) ısıt -> `structure.melted` bir kez.
5. `render` yok iken bile çalışmalı (probe render'dan bağımsız).

**★ Sinsi başarısızlık:** probe uyuyan, boşaltılmış (Dormant) ya da hiç adım atmamış bir domain'i "0 = güvenli" diye okur —
oysa orada VERİ yok. Çıplak `liquid.fraction=0` / `temperature_k_max=0` yalnızca `status=measured` ile bir ölçümdür; yanında
`pending`/`no_data:*` varsa o bir varsayılandır (CLAUDE.md "Varsayılan bir ölçüm değildir"). Köprü bu yüzden `no_data`'da
durumu tutar ve sayıyı blackboard'dan siler. İkinci tuzak: `heat` 1-2 kare geriden gelir ve probe 2 sn çağrılmazsa düşer; oyuncu
hızlı geçerken ilk karelerde `pending` görmek normaldir, ölçüm değildir. Üçüncüsü: `liquid.fraction` bir TAHMİNDİR
(parsel x voxel^3 / parsel-başına-hücre); gerçek yoğunluk farklı tohumlanmışsa eşik kayar, `liquid_particles` ile birlikte oku.

- **2026-12-03 denetim düzeltmesi:** `src/Api/RtPlayerIpcPolicy.h` içine `"sim.probe"` eklendi (Player artık prob çağrılarını reddetmez); `src/Physics/Fluid/DomainProbe.cpp` içinde `flame_max`/`fuel_max` güncellemeleri `g.tmax > best_tmax` koşulunun dışına çıkarıldı ve boş (`count==0`) birleşik domain'in legacy `FluidObject` adını engellememesi için `scan.count > best_count || r.liquid_domain.empty()` kullanıldı; `x64/Release/shaders_vk11/sim_domain_probe.spv` (`vulkan1.1`) derlenip `spirv-val` ile doğrulandı; `RayTrophiPlayer.vcxproj` + `player_sources.cmake` üretici betiklerle eşitlendi.
**Açık:** GPU yerleşik parçacık sıcaklığı yok (erimiş metal teması); MSF readback köprüden 2 Hz istenir (yalnız eriyebilir alan
varsa); `domain_state` Dormant iken gaz için daima `no_data:domain_dormant` (grid VRAM'i bırakılmış).

### G3 durum ve yeniden tasarım (2026-12-03)

**İlk deneme neden başarısız oldu:**
- `src/Physics/Fluid/MatterGpuStep.inl` hiç değiştirilemedi; sadece `include/Fluid/MatterGpuRuntime.h` (`MatterHostMirror`) ve `include/ParticleSimulation.h` (tanımsız `matterGpuResidentEnabled` / `setMatterGpuResidentEnabled` / `MatterHostMirrorStatus` / `syncMatterHostMirror` / `matterHostMirrorStatus`) içine yarım kalan iskelet yazıldı. Bu kullanılmayan/tanımsız başlık artıkları temizlendi; `include/SimulationCompute.h` ve `src/Physics/SimulationCompute.cpp` içindeki bağımsız `TransferStats::fence_waits` sayacı ise G3a ölçümüne hizmet etmek üzere korundu.
- **Kök neden:** Yalnız MAC hız (`grid.vel_*`) geri okumasını ertelemek PCIe baytını azaltır ama `MatterGpuStep.inl` `Stage::Publication` (`endTransferBatch()` → `synchronize()`) kare içi çit beklemesini **kaldırmaz**. Çünkü `DomainSplatRenderBridge.inl` (splat eşleme + G1b ara değerleme), `measureFrameMotion`, `Fluid::stepFoam`, `Fluid::updateParticleLabels`, `Fluid::applyMistGasDrag`, `Fluid::exchangeLiquidSurfaceWater`, `Fluid::buildFluidGasMovingBoundary`, G2 `DomainProbe` sıvı taraması, `snow_adaptive` geri alma kontrolü ve NaN kontrolü hâlâ her adımda host parçacık dizilerini (`position`/`velocity`/`affine`/sidecar) okuyor. Ayrıca `FluidGpuPressure.inl` (her 8 iterasyonda cihaz-skaler yakınsama okuması) ve `SparseMacTransferGpu.cpp` adım ortasında senkron çit bekliyor; ~40 host yazıcıyı içerik hash'i veya kirli bayrakla izlemek ise tek unutulan yerde sessiz bozulma riski doğuruyor.

**Yeni aşamalı G3 planı (aşırı maliyeti kıran yol):**
1. **G3a — Önce ölç, ucuz çitleri sök:** `TransferStats::fence_waits` ve aktarılan bayt sayaçlarını `fluid.step_stats` IPC'sine bağla; `cikolata.rtp` ve Kıvılcım Odası'nda (1) GPU→CPU transfer/çit, (2) CPU `DomainSplatRenderBridge` döngüsü + `InstanceTransform` upload, (3) MGPCG basınç iterasyon çiti paylarını ölç. Hemen kazanım: canlı oyun modunda `FluidGpuPressure.inl` her-8-iterasyon CPU yakınsama çitini kapatıp tier-bazlı sabit iterasyon bütçesi kullan; MPM parsel yoksa sidecar/`snow_adaptive` readback'ini atla; NaN denetimini GPU atomik bayrağa indir; canlı oyunda MAC `grid.vel_*` indirmeyi kapat.
2. **G3b — GPU-doğrudan splat render + GPU G1b ara değerleme (en büyük kazanç):** `GPU fluid_positions -> PCIe download -> CPU DomainSplatRenderBridge -> InstanceTransform -> PCIe upload` gidiş-dönüşünü kaldır. Mevcut `SimulationGpuFoamRenderBuffer` / GPU küre vekili desenini birleşik domain splat'larına genişlet: önceki adım konumları VRAM içi `vkCmdCopyBuffer` ile `prev_fluid_positions` içinde tutulur, `sim_splat_pack.comp` ara değerlemeyi (`alpha`) ve render SSBO'sunu doğrudan GPU'da yazar (CPU `O(N)` `particle_id` hash ve host kopyası = 0).
3. **G3c — `Device` / `Host` tek sahiplik fast-path (40 yazıcı sorununun çözümü):** Canlı oyun modunda uyanık bir domain'in yetkili kopyası `Device` olur; akış doğumu/kuvvet alanı eklemeleri küçük komut kuyruğuyla GPU'ya beslenir, G2 sıvı probu da `sim_domain_probe_particles.comp` (tek workgroup, 32 B asenkron `submitWithReadback` @ 5–10 Hz) üzerinden okur. Host sahipliğine yalnız nadir geçişlerde (`acquireHostOwnership(reason)`: G1a `Dormant` buffer bırakma öncesi, Playtest Stop, kayıt/snapshot, Studio denetimi) tek çitle dönülür.
4. **G3d — Asenkron sim→render GPU senkronu (0 kare içi `vkWaitForFences`):** Host'a senkron inen veri 0 bayt olunca simülasyon compute işi render ile GPU-içi bariyer/semafor üzerinden bağlanır; CPU kare içinde simülasyon çiti beklemez. Android/düşük güç tier'da G5 (dekor döngüsü) + G4 (sonucu kalıcılaştırma) ile aynı anda canlı domain 1–2 küçük (48³–64³) hacimle sınırlanır.

**Ölçülen temel maliyet (2026-12-03, mevcut `x64\Release\RayTrophiStudio.exe` + `RayTrophiPlayer.exe`):**

| Sahne | Çözünürlük / Parçacık | `fluid.step_stats` `total_ms` | `batch_end` (çit) | Upload / Download (MB/kare) | En büyük kalemler & Player gözlemi |
|---|---|---:|---:|---:|---|
| **`E:\rt_k\cikolata.rtp`** (Studio 2.5k→Player akış) | 100³ / 2.500 (başlangıç) | 81,88 ms (Studio) | 9 çağrı / 28,96 ms | 48,83 / 16,52 MB | Studio `Publication`: **40,81 ms** (27,57 ms çit + 12,51 MB), `setup`: 19,43 ms. **Player canlı:** **4,41 FPS** (`advance=209,7 ms`, `sim.timeline=181,5 ms`, `thermal_cool_freeze=38,3 ms`, `splat_instances=11,6 ms`, `raster=17,2 ms`). |
| **`GameLiquid64`** (Studio, saf Water) | 64³ / 153.600 | 77,07 ms | 40 çağrı / 17,98 ms (2 `sync` / 1,15 ms) | 29,56 / 22,31 MB | `pressure_ms`: **17,83 ms**, `batch_end`: **17,98 ms**, `p2g`: 7,75 ms, `splat_instances`: 3,15–6,0 ms, `thermal_cool_freeze`: 3,45 ms. |
| **`GameMixed64`** (Studio, Water + Snow MPM) | 64³ / 147.200 (100 substep, 15 sıvı) | **458,66 ms** | **266 çağrı / 223,60 ms** | **113,75 / 28,83 MB** | `pressure`: **245,84 ms** (225 çit / 90,84 ms + **47,2 MB** upload), `liquid_transfer`: **120,12 ms** (15 çit / 118,31 ms), `setup`: 18,76 ms (**37,9 MB** upload), `publication`: 18,77 ms (24,0 MB download). |
| **`E:\rt_k\matter4emiter.rtp`** (Studio, Water + Snow MPM + Sand DEM + Gas) | 86³ / 9.999 (86 substep, 15 sıvı + 172 DEM) | **641,80 ms** (+58,48 ms Gas) | **170 çağrı / 213,30 ms** | **176,05 / 15,57 MB** | `pressure`: **323,66 ms** (90 çit / 35,31 ms + **114,57 MB** upload), `liquid_transfer`: **166,89 ms** (15 çit / **137,66 ms**), `viscosity`: **49,80 ms** (45 çit / 30,89 ms + 10,18 MB upload), `setup`: 23,99 ms (**32,41 MB** upload), `publication`: 16,79 ms. |

*Not:* `GameLiquid64`, `GameMixed64` ve `matter4emiter.rtp` sahnelerinde hiç `TriangleMesh` olmadığı için mevcut Player `[Player] project has no flat mesh geometry to display` uyarısıyla (`idle: true`) döngüyü başlatmadı; gerçek oyun sahnelerinde en az bir zemin mesh'i bulunduğundan `cikolata.rtp` Player verisi canlı oranı doğrudan göstermektedir.

**Ölçümün kanıtladığı öncelik sırası (G3 + G4 kaldıraçları):**
1. **Karma/Çoklu çözücüde #1 katil: `pressure` + `liquid_transfer` adım içi senkron çitleri ve tekrarlı PCIe upload'ları.** `GameMixed64`'te sürenin **%49'u** (`223,6 / 458,7 ms`), `matter4emiter.rtp`'de **%33'ü** (`213,3 / 641,8 ms`) doğrudan `batch_end` beklemelerine ve her kare **114–176 MB** tekrar upload'a gidiyor; bunun içinde `liquid_transfer` adımındaki tek 60 B okuma (`15` çit = **118–138 ms**) ve `pressure` aşamasındaki yakınsama okuma çitleri + sabit tampon yeniden upload'ları başı çekiyor.
2. **Saf sıvı / tek-model sahnelerde #2 katil: `Publication` + CPU `splat_instances` + `thermal_cool_freeze`.** `cikolata.rtp` başlangıcında `Publication` (`40,81 ms` = sürenin yarısı), Player akışında ise `sim.fluid.grid` (`177,1 ms`) yanında `thermal_cool_freeze` (`38,3 ms`) ve `fluid_splat_instances` (`11,6 ms` = 60 Hz kare bütçesinin %70'i) doğrudan CPU-GPU gidiş-dönüşünden doğuyor.
3. **Oyun motoru sonucu (G4 kaldıraçı):** `matter4emiter.rtp` tek `86³` alanda 9.999 parçacıkla bile **700 ms/adım (~1,4 Hz)** tutuyor; bu yüzden **G3a–G3c** bu çitleri/upload'ları sökerken, gerçek 60 Hz oyun deneyimi için **G4 (sonucu statik mesh/decal'e kilitleyip domain'i bırakma) + G5 (dekor döngüsü)** ile karma çözücülü olayların yalnızca kısa olay anlarında çalışması şart.

### G3a uygulama (2026-12-04, DERLENDİ ve CANLI DOĞRULANDI — PASS)

**Ne:** Yukarıdaki canlı ölçümlerde ortaya çıkan tekrarlı `var_sv*` / `u/v/w_weight` upload'larını ve sık CG yakınsama çitlerini kaldırma + `fence_waits` telemetrisi.
**Nerede:**
- `include/Fluid/MatterGpuModelView.h` (`solid_vel_uploaded` bayrağı `pressure_statics_uploaded`'tan ayrıldı), `src/Physics/Fluid/MatterGpuStep.inl` (`var_sv*` upload sonrası `solid_vel_uploaded=true`, çarpıştırıcısız MPM gözeneklilik ağırlıkları alt-adım döngüsünden çıkarılıp kare başına `MpmPorosityWeightsGuard` içine alındı).
- `src/Physics/Fluid/FluidGpuPressure.inl`, `src/Physics/Fluid/FluidGpuViscosity.inl` (boş `beginTransferBatch/endTransferBatch` atlanır; `solid_vel_uploaded` ve `viscosity_statics_uploaded` bağımsız önbelleklenir; yapışkan çarpıştırıcı `~LiquidBandRestore` her iki bayrağı temizler).
- `include/Physics/SimDomainScheduler.h`, `src/Physics/SimDomainScheduler.cpp`, `src/Physics/Fluid/SparsePressureGpu.cpp`, `FluidGpuPressure.inl`, `Rt*SimulationTransport.cpp`: `pressureCheckInterval()` (varsayılan `8`, `sim.runtime_config pressure_check_interval` ile `0..64` aralığında değiştirilebilir; `reset_to_tier_defaults: true` artık hem scheduler hem `rateConfig()` alanlarını sıfırlar).
- `shaders/sim_sparse_pressure.glsl` (`SPARSE_ZPBY` artık `scalars[6] == 0.0LF` erken yakınsama dondurmasıyla korunur; `sim_sparse_pressure_zpby.spv` `vulkan1.2` + `vulkan1.1` derlenip doğrulandı).
- `include/Api/RtApi.h`, `include/Fluid/MixedGpuStageStats.h`, `include/Fluid/MixedGpuStageDiagnostics.h`, `src/Api/RtApiParticle.cpp`, `src/Api/RtIpc.cpp`, `src/Api/RtPython.cpp`: `TransferStats::fence_waits` alanı `fluid.step_stats` ve `mixed_stages` çıktısına bağlandı.

**Canlı ölçüm sonuçları (2026-12-04, `x64\Release\RayTrophiStudio.exe` + `RayTrophiPlayer.exe`):**
- **`E:\rt_k\matter4emiter.rtp` (Studio, 86³ karma 4 emitter):**
  - Baz: `641,80 ms` adım | `176,05 MiB` upload | `170` `batch_end`
  - **G3a (`CI=8`):** **`247,87 ms`** (**2,59× hızlanma**), **`51,09 MiB`** (`53.575.572 B` — **%71 düşüş**; `pressure.upload_bytes` `114,57 MiB → 5.324 B`), `127` `batch_end` / `118` `fence_waits` (vs `CI=24`: `338,11 ms`, `87` `fence_waits`).
- **`GameMixed64` (Studio, 64³ 147.200 Water+Snow MPM):**
  - Baz: `458,66 ms` adım | `113,75 MiB` upload | `266` `batch_end` | `pressure` `245,84 ms` (`47,2 MiB` upload)
  - **`pressure_check_interval` taraması:** `CI=4` `415,99 ms` (`392` çit), **`CI=8` `239,07 ms` (1,92× hızlanma; `pressure` `56,45 ms` [4,36× hızlanma], `130` çit / `139` `batch_end`, `63,46 MiB` upload, `pressure.upload_bytes` `2.048 B`)**, `CI=12` `281,86 ms` (`169` çit), `CI=16` `291,04 ms` (`116` çit), `CI=24` `376,85 ms` (`88` çit — yakınsama sonrası fazladan SpMV nedeniyle daha yavaş).
- **`E:\rt_k\cikolata.rtp` (Player canlı):** Baz `4,41 FPS` (`simulation.timeline` `181,5 ms`) → **`6,35 FPS`** (`simulation.timeline` **`153,34 ms`**, `splat_instances` `0,84 ms`).
- **Kalan G3b/G3c hedefi:** Mevcut `239–248 ms` içinde `liquid_transfer` adımındaki 60 B aktif-tile okuma çitleri (~`92–114 ms` eşzamanlı GPU boşaltma beklemesi) ve `setup` + `Publication` CPU↔GPU parsel gidiş-dönüşü (`31–36 ms`) kalıyor; sonraki kaldıracın **G3b/G3c** (GPU-doğrudan splat + device-resident tek sahiplik) olduğu doğrulandı.

#### G3a sonrası gerçek darboğaz analizi: CPU↔GPU transferi vs saf GPU alt-adım maliyeti (2026-12-04)

G3a ile gereksiz çitler/tekrarlı upload'lar %44–71 azalsa da canlı oyunda neden hâlâ `16,6 ms` (60 FPS) hedefinin üstünde kalındığı, ölçülen **duvar saati (`wall_step_ms`)** ile **`perf.gpu_kernel_timings / kare` (saf GPU donanım süresi)** kıyaslandığında netleşiyor:

| Sahne | Ölçülen Adım Süresi | Saf GPU Kernel (`perf.gpu_kernel_timings`) | `setup` + `publication` (CPU↔GPU Parçacık) | Ara Çit / Host İşi ve Kalan Engeller |
|---|---:|---:|---:|---|
| **`GameLiquid64`** (64³, 153.6k Water) | `77,07 ms` (baz) | **`11,57 ms`** | Baskın (`%85` CPU↔GPU/çit/host) | Tek `setup`+`publication` gidiş-dönüşü ve senkron çitler kaldırılınca (**G3b/G3c**) doğrudan **60 FPS bandına** iner. |
| **`E:\rt_k\cikolata.rtp`** (100³ termal sıvı) | `81,88 ms` Studio / `153,34 ms` Player (`2×` adım = `6,35 FPS`) | **`24,10 ms`** | `~60,2 ms` (`Publication 40,8` + `setup 19,4`) + Player CPU `thermal_cool_freeze` (`11,7–38,3 ms`) | `max_steps_per_tick=2` nedeniyle karede 2 adım atıyor; **G3b/G3c + GPU thermal + `sim_hz=30 / max_steps_per_tick=1`** ile doğrudan **30–60 FPS** bandına iner. |
| **`GameMixed64`** (64³, 147.2k Water+Snow, `100` MPM + `8` sıvı alt-adım) | `239,07 ms` (G3a) | **`161,03 ms`** | `30,72 ms` (`setup 17,0` [`36,15 MiB`] + `pub 13,72` [`22,84 MiB`]) | Kalan `~47 ms` ara çit/dispatch (`8112` GPU çağrısı); transfer `0` olsa bile **161 ms saf GPU shader** süresi `100` alt-adımdan geliyor. |
| **`E:\rt_k\matter4emiter.rtp`** (86³, Su+Kar+Kum+Gaz, `86` MPM/DEM + `15` sıvı) | `247,87 ms` (G3a) | **`177,83 ms`** | `35,62 ms` (`setup 22,93` [`30,73 MiB`] + `pub 12,69`) | Kalan `~34 ms` ara çit/dispatch (`7513` GPU çağrısı + `50 ms` Gaz); **178 ms saf GPU shader** süresi `86` alt-adımdan geliyor. |

**Mühendislik sonucu — Oyun içi 60 FPS için tek başına ne yetmez, ne gerekir:**
1. **Kaldıraç A — G3b + G3c (Tam GPU-Yerleşiklik = `0 B` CPU↔GPU parçacık indirme/yükleme + indirect dispatch ile `0` ara çit):**
   - İlk ajanın yarım bıraktığı nokta (`MatterHostMirror` + 40 host yazıcı sorunu) tam olarak bu kalemi hedefliyordu.
   - `G3b` (GPU-doğrudan splat + G1b ara değerleme) ve `G3c` (`Device`/`Host` tek sahiplik fast-path, `indirect dispatch` ile `liquid_transfer` / `pressure` / `viscosity` 4 B okuma çitlerinin sökülmesi, termal donmanın GPU'da tutulması) **saf ve termal sıvı sahnelerini (`GameLiquid64`, `cikolata.rtp`) doğrudan gerçek zamanlıya (30–60 FPS)** taşır. Karma sahnelerde ise `~70–80 ms` transfer/çit ek yükünü sıfırlar.
2. **Kaldıraç B — Oyun Fiziği Alt-Adım Bütçesi (`GameRealtime` profili + `32³–48³` yerel domain + `sim_hz=30 / max_steps_per_tick=1`):**
   - CPU↔GPU transferi `0 ms`'ye inse dahi tek karede `86–100` film-kalitesi MPM/DEM alt-adımı (`7.500–8.100` GPU dispatch) donanımda tek başına **`161–178 ms`** yakıyor.
   - Bu yüzden karma MPM+DEM'li oyun sahnelerinin gerçek zamanlı çalışması için **G3b/G3c'ye ek olarak**: (i) `GameRealtime` kalite profilinde sert MPM/DEM alt-adım tavanı (`8–16` substep, stabilize ses hızı/sertlik), (ii) küçük yerel domain'ler (`32³–48³`, olay yerinde açılıp bitince **G4 `sim.domain_commit_outcome`** ile mesh'e kilitlenen) ve (iii) `sim_hz=30, max_steps_per_tick=1` + ara değerleme birlikte kullanılmalıdır.

### G4 uygulama (2026-12-04, DERLENDİ ve CANLI DOĞRULANDI — PASS)

**Ne:** Birleşik domain'in canlı parçacık sonucunu statik düz `TriangleMesh`'e kilitleme (Outcome Commit + anında Dormant/VRAM bırakma) ve tam sürdürülebilir ikili anlık görüntü (`save` / `load` warm start).
**Nerede:**
- `include/ParticleSimulation.h`, `src/Physics/ParticleSimulation.cpp`: `releaseGridDomainBuffers`, `gridDomainStatesMutable()`, ayrıca `stepGridDomains` içinde `!desc.enabled` domain'lerin GPU tamponu sızdırmaması düzeltildi; `SimDomainScheduler::requestDormant` anında `Dormant` + VRAM bırakma sağlar.
- `include/Fluid/FluidParticles.h` (`forEachStorageColumn`), yeni `include/Fluid/DomainOutcome.h` + `src/Physics/Fluid/DomainOutcome.cpp`:
  - `commitDomainOutcome`: `buildLevelSet` + yerleşik Paul Bourke Marching Cubes çıkarıcısı (`SurfaceMesh`, legacy `FoamSurface.cpp`'den bağımsız) → kanonik düz `TriangleMesh` (`DNA::GeometryDetail`: `P`, `P_orig`, `N`, `N_orig`, `uv`, `materialID`, `indices`, `build_local_bvh()`) → `scene.world.objects` ve Studio+Player kirli bayrakları; `retire_domain=true` iken `retireDomainSurfaceRepresentation` + `requestDormant` + `releaseGridDomainBuffers` + parçacık temizliği + `desc.enabled = false`.
  - `saveDomainSnapshot` / `loadDomainSnapshot` (`RTDOMSN1` ikili format): `FluidParticles`'ın 35 SoA sütununun tamamı (hız, `affine`, sıcaklık, ergime, tüm 16 MPM yan sütunu), `DemBond` ağı (`DemBondCache`) ve `gasGrid(state)` alanları (skalerler + MAC `vel_x/y/z`).
- `include/Api/SimOutcomeApi.h`, `src/Api/RtSimOutcome.h`, `src/Api/RtApiSimOutcome.cpp`, `src/Api/RtIpcSimOutcome.cpp`, `src/Api/RtPythonSimOutcome.cpp`, `src/Game/GameCoreActionsWorld.cpp`, `RtIpc.cpp`, `RtPython.cpp`, `RtIpcSecurity.cpp`, `RtPlayerIpcPolicy.h`, `scripts/audit_ipc_capabilities.py`, `scripts/ipc_descriptor_overlay.json`:
  - IPC & Python: `sim.domain_commit_outcome` (`SceneWrite`, Player açık), `sim.domain_snapshot` (`SceneWrite|FilesRead|FilesWrite`, Player açık).
  - Kural eylemi (`game.core`): `sim.domain_commit_outcome` `{domain, object_name?, replace_existing?, retire_domain?, clear_particles?}`.

**Canlı doğrulama (2026-12-04, Studio + Player — PASS):**
1. **Studio (`GameMixed64`):** `sim.domain_snapshot save` (`44.042.444 B`, `147.200` partikül, `has_mpm_sidecars: true`) → adım → `load` (`ok: true`, `147.200` partikül geri yüklendi) → `sim.domain_commit_outcome` (`ok: true`, `GameMixed64_Baked` sahnede, `20.290` üçgen / `60.870` tepe, `dormant`, `gpu_buffers_released: true`, `cleared_particles: true`, `enabled: false`).
2. **Player (`verify_live_player.rtp` — G0/G1b/G1a/G2/G4 birlikte):** `sim.runtime_config` (`sim_hz` 0↔30 + `reset_to_tier_defaults`), `ProximityDomain` otomatik `dormant` (`steps=0`, `buffers_released: true`), `LiveTestDomain` (`manual`) `asleep (0) → wake → active (53 adım) → sim.probe measured (1123 partikül, depth=0.313 m) → sleep (75 adım donduruldu)` → `sim.domain_snapshot save/load` (`1.957.377 B`, `4.125` partikül, `ok: true`) → `sim.domain_commit_outcome` (`PlayerBakedMesh`, `3.284` üçgen / `9.852` tepe, `gpu_buffers_released: true`, `cleared_particles: true`, `ok: true`).

---

### 4 Sütunlu Canlı Oyun Paketi (2026-12-04, KOD + SHADER + DENETİMLER TAMAM — TEK DERLEME BEKLİYOR)

1. **Sütun 1 — Indirect `liquid_transfer` (`0` ara okuma çiti):** `sim_sparse_mac_indirect.comp` (`tile_list[0]*576` → `groups256` 2D grup sayıları), `sim_sparse_mac_solid_weights.comp` (`tiles[0]` doğrudan okuma), `SparseMacTransferGpu.{h,cpp}`, `SparseMacSolidWeightsGpu.cpp`, `FluidGpuPressure.inl` ve `ParticleSimulation.cpp` üzerinde `vkCmdDispatchIndirect` entegrasyonu (`publishCompactMacToHost` hariç sıfır adım içi `active` readback çiti).
2. **Sütun 2 — G3b GPU-Doğrudan Player Splat + GPU G1b `alpha` Ara Değerleme:** `solid_shading.glsl` (`useMatcap = -2` materyal albedo tonlama), `fluid_sphere_proxy.vert` (`set=1, binding=1` `prev_positions`, `196 B` push constant + ışınlama koruması), `ParticleBillboardBuilder.cpp` (`MaterialPreview` + `Device`-yerleşik `cachedAllSplat` / `fluid_sphere_proxies`), `VulkanViewportParticles.cpp` ve `DomainSplatRenderBridge.inl` (GPU-pull modunda CPU transform döngüsü atlama).
3. **Sütun 3 — G3c `Device`/`Host` Tek Sahiplik (`0 B/kare` transfer) + Statik Çarpıştırıcı Önbelleği + GPU Sıvı Probe:** `Fluid/MatterDeviceResidency.{h,cpp}` (`ParticleDataOwner`, `canKeepDomainDeviceResident`, `computeColliderUploadHash`, `syncDomainParticlesToHost`, `readbackDomainParticlesIntoCopy`, `captureGpuFluidPrevPositions`), `MatterGpuStep.inl` / `FluidDomainStep.inl` / `FluidGpuP2G.inl` / `FluidGpuPressure.inl` / `FluidGpuViscosity.inl` / `FluidGpuTransferStages.inl` (saf sıvı ve karma domain'lerde `Device` yerleşik hızlı yolu, Host sınırlarında `syncDomainParticlesToHost`), `sim_domain_probe_particles.comp` + `DomainProbe.cpp` (`domainProbeLiquidStep`).
4. **Sütun 4 — `GameRealtime` CFL-Uyumlu Alt-Adım Bütçesi:** `SimDomainScheduler::{maxLiveSubsteps, gpuResidentEnabled}` (`MobileLowPower: 8`, `DesktopBalanced: 16`, `DesktopHigh: 24`), `MatterGpuStep.inl` + `FluidDomainStep.inl` (`E_eff = min(E, rho * (0.35*h/substep_dt)^2)` CFL ölçekleme), `sim.runtime_config` (`max_live_substeps`, `gpu_resident`) ve `sim.runtime_status` (`particle_owner`).
