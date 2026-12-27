# Tam karakter sistemi: sözleşme ve iş paketleri

> **Durum:** AKTİF — 2026-12-27. Kullanıcı kararı: hayvan ve insan için tek, bütüncül sistem. Koordinasyon ve kalite kontrol Claude'da. Sıra [FAUNA_CREATOR_STUDIO_MASTER_PLAN.md](FAUNA_CREATOR_STUDIO_MASTER_PLAN.md) §11'de. İskelet ve sekiz hareket motora taşındı (P3), uygulama derlemesi bekliyor.

## 1. Değişmez kurallar

1. **Tek çekirdek.** Sınıf, dosya ve alan adında "quadruped", "wolf" ya da "human" geçiyorsa o şey veridir; koda gömülmez. İnsan yeni bir tanım dosyası olarak girer.
2. **Var olanı genişlet.** Eklem sınırı `RigJointRules`, IK `RigIK`/`RigChainIK`, anatomi `RigAnatomy`, hareket yayı `PhysicalAnimation`. İkinci bir rig sistemi yazılmaz.
3. **Sabit köşe düzeni.** Bir kafesten üretilen bütün bireylerde köşe numarası ve UV aynıdır. Ağırlık, ifade, düzeltme, sculpt ve boya buna dayanır.
4. **Durum çekirdekte.** Panel kendine ait taslak tutmaz. Her işlem IPC ve Python'dan da yapılır, beş dokunuş (CLAUDE.md §1) her pakette zorunlu.
5. **Üç yol aynı görüntü.** Raster, Vulkan RT ve Player aynı şekli çizer. OptiX dondurulmuş, yeni özellik almaz.
6. **Studio simüle eder, oyun oynatır.** Sürü simülasyon koşturmaz.
7. **Kullanıcı onayı gelmeyen görünüş bitmiş sayılmaz.** 26 Aralık'taki iki kurt taslağı reddedildi; `QuadrupedFamily.cpp` ve kürk shader'larına yeni gövde onaylanana kadar dokunulmaz.

## 2. İskelet sözleşmesi

Tanımlar: `RayTrophiStudio/assets/characters/rigs/wolf.json` ve `motions/quadruped.json`; Python ile C++ aynı dosyaları okur. Başvuru: `scripts/character/rig_motion.py`, `rig_actions.py`. C++: `RigMotionSolver.*` (motordan bağımsız çözüm), `RigBodyMotion.*` (sahnedeki iskelete bağlama ve klip), `RigTemplates.cpp` (tanım dosyası şablon listesine girer). C++ aynı sayıları vermek zorundadır: `check_port.py`.

Kullanım: `rig.create` şablon `wolf` → `rig.set_mode pose` → `rig.create_motion_clip`; ölçüm `rig.preview_motion`, liste `rig.list_motions`. Panel: Quick Motion → Animal motion.

**Bugünkü sınır:** `wolf` yalnız iskelettir. Eski gövde bu iskeletin eklemlerini taşımaz, `quadruped` şablonu bu hareketleri oynatmaz (`rig_motion_missing_role`). İnteraktif bacak denetimi topuğa kadar gider; parmak ucu tutamağı yok.

| Zincir | Eklemler |
|---|---|
| Gövde | pelvis, spine.1–3, chest, neck.1–2, head, jaw |
| Ön bacak | scapula, upper, lower, wrist, toe, tip |
| Arka bacak | upper, lower, wrist (topuk), toe, tip |
| Kuyruk, kulak | tail.1–4 ve uç; ear ve uç |

- Bacak girdisi: ayak hedefi, tarak eğimi, topuk kalkışı. Üst iki kemik analitik çözülür; kürek ayağın ileri geri yerine göre döner.
- Basan nokta **parmak ucudur**. Topuk kalkarken patinin kökü yükselir.
- Sonradan eklenecek: burulma ve kas yardımcı kemikleri, `role` alanı `helper.*`. IK ve hareket üreticisi bunları görmez.

**Yeni gövde bağlanırken kırılacak yerler (P5, kod okumasından):**
- `RtApiFaunaCharacter.cpp` `mapAnatomy`: `.paw` için `.upper` + `.lower` bitişikliği ister; araya topuk girince denetim kurulmaz.
- `RigAnatomy.cpp` `buildLimbIKControls`: kürek artık atlanıyor (yapıldı); üç kemik çözer, topukta durur.
- `SourceChecks.cpp`: basmayı `.paw`/`.toe` ekleminin y ≤ 0,1 mm olmasıyla tanır; yükselen pati kökünü yanlış okur. Ölçüm `tip` üzerinden yapılmalı.
- `CreatureManeCards.cpp` yalnız `neck` rolünü tanır; `CreatureEditLayer.cpp` bölgeleri rol adıyla eşler.

### 2.1 Boyun, kulak ve davranış katmanları

Kullanıcı yürüyüşü onayladı (2026-12-27); `walk` ayarı değiştirilmez.

**Boyun:** neck.1 (dip), neck.2 (orta), neck.3 (kafa altı), head.
- Uzanma ve alçalmanın çoğu dipte; orta kısım kendi eğrisini korur; kafa altı bakışı düzeltir.
- Sırt dalgalanınca boyun gövde açısının %85'ini geri verir, kalanı kafa eklemi kapatır. Hedef: bakış oynaması dörtnalda ≤ 5°.
- Öncelik: bakış hedefi > davranış duruşu > adım sallanması. Hedef 70°'yi geçerse önce boyun, sonra göğüs döner.

**Kulak:** ear (kas), ear.mid ve ear.tip (kıkırdak).
- Duruşu kas belirler: yürüyüş 0°, tırıs 18°, dörtnal 48°, tam hız 78° geride, sinsi yürüyüş 8° önde. Açılar görsel karar, ölçüm değil.
- Üstüne sönümlü yay: kafanın gerçek ivmesiyle sürülür, uçta gecikir, her parçada ±9° ile sınırlı. Sürekli sinüs sallaması yasak; kafa durunca kulak durur.
- Sol ve sağ kulak ayrı ses kaynağına dönebilir. Korku, tehdit ve ses, hıza bağlı duruşun önüne geçer.

**Katman sırası:** yürüyüş → gövde duruşu → bakış → duygu (kulak, kuyruk, yüz) → ikincil yay → ayak IK → eklem sınırı. Davranış yeni klip kopyası değil, bu katmanların ayarıdır.

### 2.2 Bütün gövde hareketleri: zıplama, yatma, yuvarlanma

Başvuru: `scripts/character/rig_actions.py` (60 kare/sn, düz zemin). Yürüyüş üreticisinden ayrı; aynı iskelet ve bacak çözücüsü. Denemenin öğrettiği, C++'ta baştan bulunması gereken kurallar:

1. **Diz yönü dünyaya sabitlenmez.** Havadaki bacakta gövdenin kendi eksenini, basan bacakta patinin yönünü izler.
2. **Eklem sınırı çözücünün içindedir.** Bugün `RigIK` sınırı çözümden sonra uyguluyor; ayak o zaman kayar.
3. **Tam katlanan bacak gövdeyi taşır.** Pati yere gömülecekse gövde yükselir.
4. **Gövdenin temas küreleri vardır:** göğüs, bel, kalça, omuz, boyun, baş. En alttaki küre zemini tutar, değen deri noktası yerinde kalır (kaymadan yuvarlanma).
5. **Ağırlık en az iki yere dağılır.** Gövde, omuz ve kalça grubu aynı anda değecek kadar eğilir. Bu kural olmadan kurt kısa süre yalnız başının üstünde duruyordu; sayılar temizdi, hatayı temas şeridi gösterdi.
6. **Otururken ve yatarken topuk kalçanın önündedir.** Arkasında olursa diz yere doğru kırılır.
7. **Uçuş yerçekimine uyar:** kalkış ve iniş hızı uçuş süresinden hesaplanır, elle anahtarlanmaz.
8. **Kuyruk ve kulak** zemine yatar, yön değişimi yaklaşık 0,1 sn'ye yayılır.
9. **Sol ve sağ aynı anda aynı şeyi yapmaz.** Bir pati önce basar, yatarken kalça bir yana düşer, havada bacaklar ayrı çalışır. Ölçü: `left_right_gap_mm`. Çok büyük zaman farkı otururken gövdeyi kaldırıp ön patiyi kaydırır (arka bacakta 0,22 sn denendi, 4,2 mm; 0,12 sn'ye indirildi).

| Hareket | Süre | Basan ayak kayması (en çok) | Zemine girme (en çok) | Sınır dışı |
|---|---|---|---|---|
| Zıplama | 1,75 sn | 0 mm/kare | 0 mm | yok; uçuşta ölçülen ivme 9,81 m/s² |
| Yatma ve kalkma | 6 sn | 0,88 mm/kare (hedefi en çok 5,8 mm ıskalama, 3,77 sn sol arka) | 0 mm | yok |
| Yuvarlanma | 5 sn | 0,45 mm/kare | 11,1 mm (3,42 sn, sağ arka parmak) | ön bacak 2,7° fazla içeri |

**Açık:** sınırlar içinde bacağın yana açılması (-20..35° ön, -20..60° arka) tahmindir. Temas küreleri gövde kafesinden değil elle verildi; kafes gelince yeniden ölçülecek. Eğimli zemin, yürüyüşten zıplamaya geçiş, yandan kalkış ve kavga yazılmadı. Kavga iki karakter eşlemesi ister, gövde ve kas onayından sonra.

### 2.3 Gövde kafesi (P5; gri siluet kullanıcı onaylı, 2026-12-27)

Tanım: `RayTrophiStudio/assets/characters/bodies/wolf.json`. Başvuru: `scripts/character/body_cage.py`; ölçüm ve 3B önizleme `body_viewer.py`. C++ karşılığı `Animation/BodyCage.{h,cpp}`; `check_body_port.py` ile köşe, üçgen ve ağırlık birebir (PASS), üretim 36 ms.

- **Tek parça dörtgen kafes.** Gövde, boyun, baş ve kuyruk tek kesit dizisidir. Bacak ayrı boru değildir: gövdenin 8 yüzü kalkar, açıklığın 12 köşesi bacağın ilk halkası olur. Dört parmak, kulak, göz kapağı, burun deliği ve ağız içi aynı yüzeyden çıkar. Göz küresi ile tırnak ayrı parçadır.
- Köşe sayısı yalnız kesit sayısına bağlıdır: sayı ve sıra aynı kaldıkça ölçü değişse de köşe numarası değişmez (§1.3).
- Kesit satırı, üst ve alt çizgiyi doğrudan verir; yan siluet veriden okunur. Kas ve kemik biçimleri (`muscles`) iki nokta arasında normal yönünde kabartıdır; kas simülasyonu aynı kayıtları kullanacak.
- Ağırlık halkanın iskelet üzerindeki yerinden gelir, kafesle birlikte bölünür. Dörde indirirken beşinci ağırlık hepsinden düşülür; doğrudan kesmek böğürde görünür basamak yaptı.
- Sahneye giriş: `rig.create_body` (IPC, Python, Rig panelinde "Create Wolf with body"): iskelet, üç mesh ve kendi ağırlıkları tek geri alma adımı. `rig.get_binding` → `algorithm: authored`.
- Kafes 1.523 köşe, iki bölmeden sonra 24.314 köşe, 53,7 litre (kürksüz gerçek kurttan dolgun).

| Hareket | Hacim (duruşa göre en az) | 0,3'ün altına sıkışan yüz | Derinin zemine girmesi |
|---|---|---|---|
| Yürüyüş | 0,96 | %0,2 | 0,2 mm |
| Dörtnal / tam hız | 0,86 / 0,84 | %0,6 / %0,6 | 0,8 mm |
| Zıplama | 0,86 | %0,7 | 0,1 mm |
| Yatma | 0,83 | %1,6 | 0 mm |
| Yuvarlanma | 0,80 | %1,8 | 2,6 mm |

**Açık:** (1) temas küreleri yeni gövdeden küçük, yatma ve yuvarlanmada deri zemine giriyor; küreler bu mesh'ten yeniden ölçülecek. (2) Omuz ve göğüs: ilk ağırlıkta göğüs derisi yalnız kürek kemiğini, bacak ise üst kol kemiğini izliyordu. Deri artık yüksekliğine göre ikisi arasında paylaşılıyor. Yuvarlanmada sıkışan omuz yüzü %12,4 → %8,7, kıvrılan kenar 162 → 67; yatmada %7,0 → %5,9 ve 141 → 55. Ön bacağın payı geriye 1,2 sıradan fazla uzatılmaz: 3,5 sırada böğür derisi tam hızda kendi üstüne katlanıyordu (kıvrılan kenar 60, şimdi 17). Pozlara iki yandan da bak. Bedeli gövde hacminin biraz daha azalması. Kalan buruşma ağırlıkla gitmiyor (dört ayar denendi, aynı yerde takıldı): sert göğüs kafesi hacmi + bacak açısına bağlı düzeltme şekli (P2 kanalı) sıradaki iş. Kalça ve böğürde ağırlığı genişletmek tırtıklı kıvrım yaptı, dar geçişte kaldı. (3) UV, uzak kademeler, dişler, dil, pati yastığı ve kürk yok.

## 3. Şekil kanalı sözleşmesi

- Bir şekil: ad, tür (`expression`, `corrective`, `body`), seyrek (köşe, konum farkı, normal farkı) listesi. Farklar dinlenme pozunda, metre.
- Sıra: temel mesh + Σ ağırlık × fark, **sonra** kemik karışımı.
- **Karar: ayrı bir ön geçiş** farkları uygulayıp şekillenmiş temel tampon yazar. `skinning.comp`'un 7 bağlaması ve 8 baytlık push'u değişmez. Şekli olmayan mesh için geçiş ve ek tampon yoktur.
- Şekil ağırlığı poz karmasına girer. Bugün `TriangleMesh.cpp:40-52` ve `RayFusionSceneAS.cpp:1074-1100` yalnız kemik matrisine bakıyor: duran bir kafada gülümseme değişirse gölge, BLAS ve hareket vektörü eskide kalır. **En sinsi hata budur.**
- Raster tamponu köşe başına değil üçgen köşesi başına tutulur; farklar bu düzene eşlenir.
- Düzeltme şekli sürücüsü veridir: eklem, eksen, başlangıç ve bitiş açısı.
- Sürü şekil kanalını kullanmaz; kas sonucu yardımcı kemiklerle pozuna pişer.

### 3.1 Şekil kanalı API sözleşmesi (P2)

The canonical shape state is exposed through the same service to Studio IPC and
embedded Python. `mesh.shapes.list(object)` returns each channel's `name`,
`kind`, `weight`, sparse `delta_count`, and corrective metadata (`joint`,
`axis`, `start_degrees`, `end_degrees`). `mesh.shapes.set_weight(object, shape,
weight)` accepts a finite weight in `[0, 1]` and schedules the normal scene
geometry refresh. `mesh.shapes.add(object, shape)` accepts `name`, optional
`kind` (default `expression`), `weight`, `deltas` (`vertex`, `position`,
`normal`), and optional corrective metadata. Duplicate names, out-of-range
vertices, non-finite deltas, and invalid weights fail without mutating the mesh.

IPC uses the equivalent methods `mesh.shapes.list`, `mesh.shapes.set_weight`,
and `mesh.shapes.add`; IPC `add` carries the shape object under `shape`.
All deltas are local bind-space metre offsets and indices address the canonical
flat SoA vertex buffer. A successful write invalidates the same CPU BVH, raster,
Vulkan and ray-tracing refresh path as other flat mesh edits.

## 4. Panel düzeni

Studio ana viewport'u, tam sol, sağ ve alt paneller. Yüzen "Creature Creator Studio" penceresi ve içindeki küçük önizleme **sökülür**.

| Bölge | İçerik |
|---|---|
| **Sol (≈ 300 px)** | Üstte canlı arama ve küçük resimli tür kartları. Altında aşama rayı, ikonlu ve dikey: İskelet, Biçim, Kas, Yüzey, Yüz, Hareket, Davranış. Arkasında yetenek olmayan aşama gösterilmez |
| **Orta** | Gerçek karakter, motorun kendi çizimiyle. Sol üstte görünüm düğmeleri: gri / malzeme / iskelet / ağırlık. Sağ üstte yan, ön, üst, çapraz. Sahne/Stüdyo anahtarı |
| **Sağ (≈ 340 px)** | Yalnız seçili bölge. Üstte bölgenin adı ve küçük silueti, altında gruplanmış sürgüler. Her satırda değer, kilit, sıfırla. Ölçü alanında gerçek aralık işareti |
| **Alt (≈ 180 px)** | Hareket aşamasında: klip düğmeleri, hız, dört ayak basma şeridi, oynatma çizgisi, kayma ve sınır dışı eklem göstergesi. Biçim aşamasında: aynı şerit varyasyon kartlarına döner |

**Etkileşim**
- Gövdede üzerine gelinen bölge hafif parlar, tıklayınca sağ panel oraya geçer. İskelette eklem tıklanır.
- Stüdyo kipi: sahne gizlenir, nötr zemin ve yumuşak ışık gelir; çıkınca sahne, kamera ve seçim aynen geri döner. Sahne verisine yazılmaz, geri al geçmişini kirletmez.
- Sürgü sürüklenirken hızlı taslak, bırakınca tam üretim. Eski iş yeni sonucu ezmez.
- Boş, hesaplanıyor ve hata durumları ayrı tasarlanır; hata alanın yanında yazılır.

**Görsel dil:** mevcut tema ve `UI::Authoring` kartları; renkli düğme yok. Tek vurgu rengi yalnız seçim içindir. Sol ve sağ uzuv renkleri her yerde aynı: sol turuncu, sağ mavi. 4/8/16 px boşluk, tek satırda tek ayar. 1280 px altında sağ panel sol panelde sekmeye iner.

## 5. İş paketleri

### P1 · Çalışma alanı — Antigravity (hemen başlayabilir)
**Yap:** §4. Taslağı `Editor` yapısından çekirdeğe taşı (`Vegetation/VegetationDraft.h` örnek: revision, undo/redo, busy). IPC ve Python `fauna.author.draft` (oku, aç, kapat, düzenle, geri al, yinele, aşama ve bölge seç). Canlı mesh için `PlantLiveScene.h` gibi hazırla/yerinde değiştir yolu; her sürgüde yeni GLB içe aktarma yok.
**Dosyalar:** `src/UI/Creature*`, yeni `Fauna/Authoring/CreatureDraft.*`, `scene_ui.cpp` sekme bağları, `RtApiFaunaAuthor.cpp`, `RtIpcFauna.cpp`, `RtPythonFauna.cpp`, `RtIpcSecurity.cpp`, overlay.
**Dikkat:** `rig.set_mode` sekmeyi 14'e zorlar (`RtApiRig.cpp:19`); kemik katmanında tek nesne süzgeci yok; `kPropertyTabCount` artmalı. Bugünkü üreticiyle çalışsın, yeni gövdeyi bekleme.
**Kabul:** IPC'den değişen değer panelde, panelden değişen değer IPC'de görünür. 100 sürgü değişiminden sonra sahnede tek taslak nesnesi vardır. Aç/kapat sonrası sahne nesneleri, kamera ve kayıt dosyası aynıdır.

### P2 · Şekil kanalı — Codex (hemen başlayabilir)
**Yap:** §3'ün tamamı: veri, CPU, raster, Vulkan RT, hareket vektörü, Player, RTP v9 kaydı (v8 açılır), glTF morph target okuma ve yazma, ufbx blend shape okuma. IPC ve Python: `mesh.shapes.list`, `mesh.shapes.set_weight`, `mesh.shapes.add`.
**Dosyalar:** `GeometryDetail.h`, `TriangleMesh.cpp`, `VulkanBackend.cpp` ve `VulkanSkinningBatch.cpp`, `RasterSkinningBatch.h`, `VulkanViewportBackend.cpp`, `RayFusionSceneAS.cpp`, `ProjectManager.cpp`, içe/dışa aktarıcılar, yeni shader.
**Dikkat:** `VulkanViewportBackend.*` "Claude render" satırında beklemede, `GeometryDetail.h` ve `ProjectManager.cpp` düzeni geniş derleme ister; tek TAM derlemede topla. `material_preview_*` dosyalarına dokunma. CPU normali ters devrik matrisle, GPU doğrudan matrisle döndürüyor; farkı ölç ve yaz.
**Kabul:** hareketsiz iskelette yalnız şekil ağırlığı değişir; CPU ve GPU konum farkı ≤ 0,05 mm; raster, gölge ve RT aynı karede değişir. Kaydet/aç aynı farkları verir. Şekilsiz sahnede ek GPU süresi ve bellek 0.

### P3 · İskeletin motora taşınması — Claude (YAZILDI 2026-12-27, uygulama derlemesi bekliyor)
Motorun kendi klip okuyucusu ve eklem sınırlarıyla, uygulama dışında: 8 hareket × 3 boy (0,4 / 1 / 2,5) PASS, en büyük fark 0,001 mm. Eklem sınırına yalnız 0,4 boydaki zıplamada, arka topukta 3–4 karede değiyor. Kabul betiği: `scripts/test/rt_rig_motion_ipc.py`.

### P4 · İkincil hareket — Codex (P2'den sonra)
**Yap:** kuyruk, kulak, yanak ve `helper.*` kemikleri için harekete bağlı yay. `PhysicalAnimation::apply` ile aynı noktada (`Renderer.cpp:1151`), Studio ve Player'da. Ayar tanım dosyasından.
**Kabul:** 30, 60 ve 120 FPS'te aynı salınım (tepe farkı ≤ %3); duraklatınca durur, ışınlanmada patlamaz; 32 karakterde CPU ≤ 0,3 ms.

### P5 · Kafes, ağırlık, kas ve doku — Claude (T2, T4)
Kullanıcı onay kapıları: gri siluet (ONAYLANDI 27 Aralık); sonra kas, baş, pati, **diş, dil, diş eti ve göz kapağı ağı**; sonra uç pozlar. Yüz ağının eklemleri P10 §1'deki adlardır; o eklemler gelmeden ağ eklenmez.

### P6 · Ölçü kaynakları — Claude alt ajanı
Kürek, ön ve arka tarak, yürüyüş süreleri, adım boyu, eklem açıları; sonra insan. Kaynağı bulunmayan değer "tahmin" etiketiyle kalır.

### P7 · Hareket aşaması paneli — Antigravity (P1'den sonra)
**Yap:** §4'teki alt panel: klip düğmeleri, dört ayak basma şeridi, faz adları, oynatma çizgisi, kayma ve sınır göstergesi. `RigMotionRecipeUI.cpp` içindeki "Animal motion" bölümü buraya taşınır, orada kopyası kalmaz.
**Dosyalar:** `src/UI/Creature*`, `RigMotionRecipeUI.cpp`; `RigBodyMotion.cpp` içinde yalnız `inspectBodyMotion`'a ayak başına basma aralıkları (`contacts`).
**Kabul:** şeritteki her aralık IPC `contacts` ile aynı; IPC'den seçilen hareket panelde de seçili görünür.

### P8 · Adım farkı ve ters yan — Codex (P2'den sonra)
**Sorun:** koşularda sol ile sağ arasında küçük bir zaman farkı var ama her adım birbirinin aynısı.
**Yap:** `variation` 0..1 ve `seed` (adımdan adıma küçük zamanlama, boy, yükseklik ve gövde farkı; klip yine kapanır) ile `mirror` (sol ve sağı değiştir; yatma ve yuvarlanma öbür yana). Önce Python başvurusu, sonra C++, API, IPC, Python, panel.
**Dosyalar:** `scripts/character/rig_motion.py`, `rig_actions.py`, `RigMotionSolver.*`, `RigBodyMotion.*`, `RtIpcRigIK.cpp`, `RtPythonRigIK.cpp`, overlay.
**Kabul:** `variation = 0` ve `mirror = false` bugünkü sayıları birebir verir (onaylı yürüyüş değişmez). `variation = 1`'de basan ayak kayması ≤ 0,5 mm/kare, sınır dışı eklem 0. `check_port.py` yeni ayarlarla da PASS, bozuk girdiyle FAIL.

### P9 · Eğim, dönüş, geçiş — Codex (P8'den sonra)
**Yap:** zemin yüksekliği fonksiyonu (düz zemin varsayılan), yay boyunca yürüyüş, yürüyüşten koşuya ve koşudan zıplamaya ayak fazı eşlenmiş geçiş.
**Kabul:** 20° eğimde ve 3 m yarıçaplı dönüşte basan ayak kayması ≤ 0,5 mm/kare; geçişte hiçbir ayak basılıyken sıçramaz; düz zemin sonuçları birebir aynı.

### P10 · Yüz: göz, çene, dil, kapak — Codex (hemen başlayabilir)
**1. İskelet.** `rigs/wolf.json`'a şu eklemler girer, adlar sabittir, ağ bunlara göre ağırlık alacak:

| Eklem | Üst | Konum (sol yan) |
|---|---|---|
| `left_eye` | `head` | 0.0372, 0.7885, 0.6325 (göz küresi merkezi) |
| `left_lid.upper`, `left_lid.lower` | `head` | göz merkeziyle aynı; kapak bu merkez etrafında döner |
| `tongue.1`, `tongue.2`, `tongue.tip` | `jaw`, sonra zincir | 0, 0.720, 0.655 · 0, 0.716, 0.700 · 0, 0.717, 0.742 |

Eklem eklenince sürüm artar, eski kayıtlı kurt açılır ve yüz katmanı onda sessizce değil, durum alanında "eklem yok" diye boş geçer.

**2. Temas küreleri.** Aynı dosyada küreleri gövdeye göre yeniden ölç: `body_viewer.py` yatma ve yuvarlanmada bugün 41 ve 52 mm gömülme gösteriyor, hedef ≤ 5 mm. Yürüyüş sayıları değişmez.

**3. Yüz katmanı.** Yeni `Animation/FaceMotion.{h,cpp}`: herhangi bir yürüyüş ya da hareketin üstüne biner, onu bozmaz.
- Bakış: hedef nokta; önce göz (sınır yatay ±25°, dikey ±15°), kalanı baş ve boyun, gecikmeli. Küçük göz sıçramaları ve göz kırpma.
- Çene açısı 0..35°, dil (dinlenme, soluma, yalama), kulak yönü.
- Hazır ifadeler veri dosyasında, kodda tür adı yok: sakin, dikkatli, soluma, hırlama, ısırma, uluma, acı. İki ifade arasında yumuşak geçiş. Dudak kaldırma P2 şekil kanalını kullanır (`lip_raise`, ağı Claude verir); şekil yoksa atlanır.
- API `rtapi::` + IPC ve Python `rig.face.get` / `rig.face.set` (hedef, ifade, güç, çene, dil) + yetki + overlay. Studio ve Player aynı çağrı.

**4. Saldırı hareketleri.** `raytrophi.motions` içine `lunge_bite` (atılıp ısırma), `snap` (yerinde kapma), `hold_shake` (tutup sarsma), `recoil` (geri çekilme), `hit` (darbe alma), `death`. Önce Python başvurusu, sonra C++; klibin ısırma anı `events: [{name:"bite", time, joint:"jaw.tip"}]` olarak okunur.

**Kabul:** ifade kapalıyken bütün eski hareketler birebir aynı. Göz sınır dışına çıkmaz, bakış hedefi arkaya geçince baş ters dönmez. Isırma anında `jaw.tip` hedefe ≤ 3 cm. 30/60/120 FPS aynı sonuç. `check_port.py` yeni hareketlerle PASS, bozuk girdiyle FAIL.

### P11 · Saldırı davranışı — Codex (P10'dan sonra)
**Yap:** yaşayan dünyada avcı döngüsü: fark et → sokul → kovala → atıl → ısır → tut ya da çekil → vazgeç. Hedef oyuncu ya da başka hayvan olabilir. Hasar yalnız `bite` olayında ve gerçekten değiyorsa, oyunun var olan can sistemine gider; hayvanın kendi canı, korkup kaçması ve ölmesi de aynı yoldan. Sürüde aynı anda en çok iki saldıran, diğerleri çevreler.
**Dikkat:** hangi hayvanın neye saldırdığı, menzil, hasar ve bekleme süresi tür dosyasında; kodda "wolf" yazmaz. Oyuncuya saldırı varsayılan KAPALI, IPC ve panelden açılır. Oyun çekirdeği hayvanı tanımaz (CLAUDE.md §9): bağlantı modül kancasından geçer.
**Kabul:** boş sahnede betikle: ısırık menzil dışındayken hasar 0; menzildeyken hasar olay başına bir kez; hedef ölünce saldırı biter; 32 hayvanda davranış ≤ 0,3 ms.

### P13 · Diğer canlı aileleri — kedigiller başladı (Claude), kalanı öneri

**Puma taslak 1 (27 Aralık):** `rigs/puma.json`, `bodies/puma.json`; yalnız veri, kod dalı yok. Silüet kullanıcıya gösterildi ("kedi giller güzel oldu"). Vaşak ve ev kedisi sırada. Kemik boyları bir erkek And pumasından (Rev Inv Vet Perú 2017, tablo 1); baş, kulak, genişlikler ve tarak kemikleri göz kararı.

- **Katlanan ön bilek (bütün türler):** eklem halkası iki kemiğe yarı yarıya bağlıydı, tam katlanınca kalınlığı kurtta %32'ye, pumada %16'ya iniyordu. Bacakta geçiş artık dar (0,12) ve eklemin altında (1,2 yarı genişlik); her halka tek kemikte kalıyor. İç kıvrımdaki keskin çizgi duruyor, açıya bağlı düzeltme şekli ister.
- **Zemin:** `fit_contacts.py TÜR [--write]` temas kürelerini gövdeden ölçer. Pumada kuyruk ve gövde ≤ 3 mm (ölümde bacak 7). **Açık:** yatma 54, yuvarlanma 60 mm; dirsek yerin altına giriyor, çözücü dirseği zeminden korumuyor (Antigravity).
- **Kedi hareketleri:** `motions/feline.json`. İskelet dosyası `"motions": "feline"` der; dosyada `"base": "quadruped"` olduğu için yalnız değişen ve eklenen hareketler yazılır (yeni: `pounce`, `swipe`, `stretch`). Yeni alanlar: yürüyüşte `tail_pose` (dört kuyruk eklemi, derece), harekette `curl` kanalı (kuyruk ucu). `rig.list_motions {definition}` türün listesini verir.
- **Tür seçimi:** `definition` verilmezse karakterin kendi şablonu kullanılır. Eskiden ailenin ilk dosyası alınıyordu; `dog.json` gelince kurt köpeğin sınırlarıyla oynardı.
- **Kaynak:** çita 9 m/sn'de saniyede 2,4 adım (Hudson 2012); alçalan kedinin ayak sırası tırısa yaklaşır (Bishop 2008). Diğer bütün değerler ve eklem sınırları göz kararı.
- **Açık:** hareket dosyaları metre cinsinden, kurt boyuna göre. Küçük tür aynı metreyi oynar: tilkide zıplamada bilek 158, yuvarlanmada arka eklem 196 derece sınır dışı. Tür ölçeği gerekiyor (uzunluklar boyla, süreler boyun karekökü ile); ev kedisinden önce şart.
- **Açık:** pumanın yuvarlanmasında ön ayak bir an 14 mm iniyor, omuz açılması sınırı 24 derece aşıyor; sıçrama öncesi kuyruk 19 mm yerin altında. Yatarken arka diz üstünde deri kıvrımı var.

Ortak çekirdek hazır: kafes, bölme, ağırlığın aynı bölmeden geçmesi, bağlama, geri alma. `BodyCage` içindeki yerleşim (iki çift bacak, kulak, ağız, pati) ise dört ayaklıya özel. Aile başına yeni yerleşim gerekir:

| Aile | Gereken |
|---|---|
| Köpekgiller | Yalnız veri (P12). |
| Kedigiller | Veri + kısa burun, çekilen tırnak. |
| Toynaklılar | Pati yerine toynak parçası, boynuz. |
| Kuş | Kanat, gaga, iki bacak; tüy kartları ayrı. |
| Balık, yılan | Bacaksız gövde + yüzgeç. |
| Böcek | Sert parçalar, altı bacak, eklemde açık halka; deri kayması yok. Hareketi de ayrı. |
| İnsan | El, yüz ve omuz için ayrı kafes. |

### P12 · Köpekgiller: tilki, çakal, köpek ölçü dosyaları — Antigravity (hemen başlayabilir)
**Yap:** `assets/characters/rigs/` ve `bodies/` altına `fox.json`, `jackal.json`, `dog.json` (orta boy, dik kulaklı). C++ ve `wolf.json` değişmez; yalnız veri. Kesit SAYISI ve sırası kurtla aynı kalır: köşe numaraları ortak olur, türler arasında geçiş ve ortak kürk haritası bunun üstüne kurulur.
**Ölçü:** omuz yüksekliği, gövde ve kuyruk boyu, kafatası ve burun boyu, kulak boyu, bacak kemik boyları yayımlanmış kaynaktan, kaynağı `notes` içinde; bulunamayan değer "tahmin" diye yazılır. Tilkide ince burun, büyük kulak, uzun dolgun kuyruk, kısa bacak; çakalda uzun bacak, ince gövde.
**Komut:** `python scripts/character/body_viewer.py RayTrophiStudio/assets/characters/bodies/fox.json --out <geçici klasör>`.
**Kabul:** gövde kapalı ve tek parça (üretici kendisi denetler); köşe sayısı kurtla aynı (24.314); sekiz harekette sıkışan yüz ≤ %3, yürüyüşte zemine girme ≤ 1 mm, sınır dışı eklem 0. Yandan, önden ve çapraz görüntü kullanıcıya gösterilir; görünüşü yalnız kullanıcı onaylar.
**Kedigiller ve toynaklılar bu pakette YOK:** kedi kısa yüz, geri çekilen tırnak ve kendi hareketlerini; toynaklı yeni ayak ucu (toynak) ve yürüyüş ister. Üretici buna Claude tarafından açılacak.

### P17 · Derleme sonrası denetim ve canlı düzeltme — Antigravity

`NEXT_BUILD_CHECKS.md` en üst bölümünü sırayla koş, FAIL'i kaynağında düzelt, sonucu sayıyla yaz. Ayrıca: Player'da kurt ve kedi; kaydet-aç sonrası yedi parça, ağırlık ve kürk haritası; Animals panelinde saldırı seçeneği; CPU/GPU şekil farkı. Yuvarlanmada bacak batması (kedi 9, vaşak 16 mm) `actions.roll` verisinden giderilir. **Dokunma:** kurt yürüyüşü ve silueti onaylı; `body_cage.py` ile `BodyCage.cpp` birlikte değişir ve `check_body_port.py` PASS kalır.

### P16 · Yüz meshi, vaşak ve ev kedisi — Claude (YAZILDI 27 Aralık, derleme bekliyor)

- **Parçalar:** `rig.create_body` artık yedi mesh verir: Body, Mouth, Nose, Eyes, Claws, Teeth, Tongue. Dişler 36 adet, boyları köpek dişinden (`"teeth": {"canine": m}`, yoksa ağız boyunun %23'ü). Dil üç dil kemiğine bağlı.
- **Göz:** küre artık `left_eye`/`right_eye` kemiğinde; önceden başa bağlıydı, bakış gözü döndürmüyordu. Kapaklar kapak kemiklerinde. Dönme ekseni ve açılar iskelet dosyasında (`"lids"`, `body_cage.lids()` üretir): kapalıyken gözün açıkta kalan payı kurtta %40'tan %0,6'ya, pumada %0'a indi; tilkide %3.
- **Kürk haritası:** `Body` üzerinde `fur_length`, `fur_dir`, `coat_color`; renk ve boy gövde dosyasındaki `"coat"` bölümünden.
- **Yeni türler:** `lynx`, `cat`; pumadan oran değiştirilerek türetildi, ölçüler yayımlanmış ortalama boylara göre, gerisi göz kararı. Ev kedisinin ağız-burnu kullanıcı isteğiyle küçültüldü. Yürüyüşte kayma 0; ayak ucu yedi türde de yere tam basıyor (10 mm'lik sabit alt sınır küçük hayvanı 5 mm havada tutuyordu, iskelet ölçüsüne bağlandı: `RigMotionSolver.cpp`, `rig_actions.py`); yuvarlanmada bacak kedide 9, vaşakta 16 mm batıyor.
- **Denetim:** `check_body_port.py` yedi türde C++ = Python. Uygulamada henüz koşmadı.

### P14 · Kürk — karar ve iş bölümü (27 Aralık)

**Karar:** Yeni kürk sistemi yazılmaz. Studio'nun saç sistemi (`Hair/`, `hair.*`) üretilen kurt gövdesinde canlı denendi: 12.000 kılavuz, deriye tutunuyor ve yatma klibinde onunla geliyor. Eksik olan bölgesel boy, yön ve renk.

**Ortak sözleşme — kürk haritası.** Gövde üretici (Claude) `Body` mesh'ine üç köşe özniteliği yazar, dinlenme pozunda, metre cinsinden:

| Öznitelik | Tür | Anlam |
|---|---|---|
| `fur_length` | float | Kıl boyu; 0,001'den kısaysa kıl çıkmaz |
| `fur_dir` | Vec3 | Deriye teğet birim yön, kökten uca |
| `coat_color` | Vec3 | Doğrusal renk |

Ağız içi, burun, göz kenarı, diş, dil ayrı parçadır (`Mouth`, `Nose`, `Teeth`, `Tongue`); kıl yalnız `Body`'ye ekilir.

**Kullanıcı kararı (27 Aralık):** sinematikte saç sistemi, oyunda ondan pişirilen kartlar. Üretim Antigravity'de, kabul Claude'da. Bugünkü kalite hedefin çok altında: burun ve bacaklar kısmen çıplak, boy, yön ve renk haritaya bağlı değil.

**Görsel kabul (P14a ve P14b, teslimden önce üretici kendisi bakar):** kurt, tilki ve puma; yandan 3 m, yüze 0,7 m, sırta 0,5 m; ayakta ve `lie` klibinde. (1) `Body` üzerinde çıplak deri görünmez. (2) Kıl burundan kuyruğa ve bacaktan aşağı yatar, dik durmaz. (3) Yüz ve bacak kısa, yele ve kuyruk uzun; puma kısa tüylü okunur. (4) Sırt koyu, karın açık, geçiş yumuşak. (5) Kartlarda düz kenar ya da şerit seçilmez; 3 m'de saç sistemiyle yan yana aynı hayvan görünür. Claude'a yalnız sayılar ve tek karşılaştırma görüntüsünün yolu gelir.

- **P14a · Antigravity (hemen; harita kodda hazır, `rig.create_body` derlemeden sonra yazar).** `Hair/*` ve `hair.create`: `use_mesh_map` (varsayılan kapalı). Açıkken kılavuz boyu = `length` × `fur_length`, ilk yön `fur_dir` ile deri normalinin karışımı (`lift` 0..1), kök rengi `coat_color`, yoğunluk alana göre. Proje kaydı, panel, IPC, Python, overlay. **Kabul:** burun ucunda kıl yok, yele sırttan uzun; öznitelik yokken sonuç bugünküyle bit bit aynı; kurt `lie` ve `roll` klibinde kökler deriden ≤ 1 mm.
- **P14b · oyun yolu kürk kartları (`hair.bake_cards`, hazır) — P14a'yı yapan sürdürür.** Kurtta canlı denendi: 12.000 kart, 48.000 üçgen, tek mesh, 0,5 sn'de pişti, yatma klibinde deriyle geliyor. Yeni çizici yazılmaz. Gereken: kart boyu, yönü ve rengi haritadan; deriye yakın dip katmanı (aralıkta çıplak deri görünmesin); 3 LOD (12.000 / 4.000 / 1.000 kart). **Kabul:** 3,5 m'de tek hayvanın GPU ek süresi ölçülür (hedef ≤ 0,5 ms; ilk ölçüm RT derlemesi sürerken alındığı için geçersiz), yakından deri görünmez, Player'da aynı görüntü. `fauna_fur.*` kabukları yalnız kartlar kısa tüyde (puma, 1–2 cm) yetmezse gündeme gelir; dondurması sürer.

### P15 · Toynaklılar: iskelet ve hareket — Antigravity (P14a'dan sonra) ya da Codex
`rigs/red_deer.json` ve `rigs/horse.json` (yeni `plan` değil, `quadruped`): kemik boyları kaynaklı, eklem adları kurtla aynı, `toe`/`tip` toynak. `motions/ungulate.json` (`"base": "quadruped"`): walk, trot, gallop, otlama, irkilme, yatma, çifte. Gövde dosyaları (`bodies/red_deer.json`, `horse.json`) kurttan oranla türetilir; kafese yeni parça (toynak, boynuz) gerekirse Claude'a yazılır. **Kabul:** `check_port.py` PASS, yürüyüş kayması 0, eklemler sınır içinde; bilinen kaynak yoksa "göz kararı" yaz.

### Kabul turu 1 (27 Aralık, 15:52 derlemesi) — sıradaki işler Antigravity'de

**Kabul:** P15 hareketleri ve C++ eşliği (74/74); P14a yön, bölgesel boy, kaydet-aç. **Ret ve düzeltme listesi, sırayla:**

1. **P14c · kürk rengi ve kapatıcılık.** (a) `coat_color` yalnız kart yolunda okunuyor; saç telinde bütün türler tek koyu kahve. Tel başına renk Material görünümünde, Vulkan RT'de ve kartta aynı kaynaktan gelsin. (b) Yüz, pati ve puma gövdesinde gri deri görünüyor: `Body` derisi kürkün altında `coat_color` × ~0,6 ile boyansın (köşe rengi ya da eşdeğeri; yeni doku değil), yoğunluk alana ve 1/boy oranına göre artsın (yüz ve pati en az 3 kat). (c) `children_per_guide=4` verince `child_count` 0 dönüyor. **Kabul:** tilki turuncu, karnı beyaz, bacağı siyah okunur; pumada 3 m'de deri seçilmez.
2. **P15b · geyik ve at gövdesi.** Şu an ikisi de uzun boyunlu köpek. Hareketlere dokunma. Omuz yüksekliğine (H) oranla hedefler, göz kararı değil fotoğraf ölçüsüyle sına: at kafa boyu 0,40 H, geyik 0,33 H; atın boynu kafa boyuna yakın, dipte 0,30 H, boğazda 0,17 H derinlikte, geyiğinki dipte 0,22 H; boyun sırttan 45–50 derece çıkar. Kafa yandan küt kama: çene arkası derin (at 0,17 H), ağız ucu 0,08 H ve küt; alından buruna düz çizgi, köpekteki alın basamağı yok. Göz yanda, kafanın üstten 1/3'ünde, koyu kahve; göz bebeği yatay (`"pupil": [0.6, 0.25]`). Ağız yarığı kafa boyunun 1/4'ü. Köpek dişi yok (`"teeth": {"canine": 0.008}` ya da daha kısa). Atın kuyruk kemiği kısa ve ince (0,2 H), hacmi kürkten. Toynak: öne eğik kesik koni, tabanı düz ve geniş. İç bacaktaki kırışık, dörtnalda çıkan ince sivri deri ve yatışta düğümlenen arka bacak giderilsin. Gövde dosyasına isteğe bağlı `"colors": {"Nose": [r,g,b], "Eyes": [...]}` ekle (`RtApiRigBody.cpp` okur, bozuk değer reddedilir). Boynuz sonra. **Kabul:** kürksüz gri siluette, yazı olmadan at ve geyik diye tanınır; `check_body_port.py` PASS.
3. **P14d · Player.** Player `hair runtime` olan projeyi açmıyor. Kartı pişirilmiş kürk varsa tel kısmını atlayıp kartları göstersin; kart yoksa anlaşılır hata versin.
4. **P14b kartlar:** kod geldi, derleme bekliyor; kabul sonraki turda.

**Teslim kuralı:** görüntüyü `%USERPROFILE%/AppData/Local/Temp/rt_antigravity_p15b/` gibi mutlak yola yaz ve silme; bu turdaki `scratch/*.png` yerinde yoktu. `body_cage.py` ve `BodyCage.*` şu an Claude'da; kafese yeni parça gerekirse `SORU:` yaz.

### Kabul turu 2 (27 Aralık, 16:20 derlemesi) — Antigravity

**Kabul:** ağızlar yedi türde temiz; yüz ayarı duraklatılmışken de uygulanıyor; kart kürkü gövdede kürk gibi okunuyor, deriyle ve yürüyüşle geliyor; Player kartlı projeyi açıyor (9 mesh). P15b önizlemesi iyi, canlı bakılacak (kafa hâlâ ince olabilir).

**Ret, P14c'ye eklendi:**
1. **Kart rengi kayıp:** Studio ve Player'da bütün kartlar beyaz/gri. Güçlü aday: `VulkanViewportBackend.cpp` `refitRasterMeshSoA` malzeme sözcüğünü `C` renginden paketlemiyor; yükleme yolları paketliyor, deri hareket edince renk siliniyor. Aynı ayrım RT yolunda da denetlensin. **Claude raster yolunu düzeltti (4. derleme);** RT yolu sende.
2. **Yüz ve kulak pul gibi:** kart genişliği ve boyu haritadaki kıl boyuna göre küçülsün (yüz kartı en çok 3 mm geniş), sayı artsın; kart yüz normalini deriden alsın. Parlaklık düşsün: yüzde ışık parıldıyor, pürüz ≥ 0,75.
3. **Üçgen sayısı 216.000 / 96.000 / 24.000**, ilk denemede 48.000 idi. LOD0 en çok 80.000, LOD1 25.000, LOD2 6.000 (dip katmanı dahil).
4. **GPU süresi ölçülemedi:** üç turda fark 0,24 / 0,55 / 0,05 ms, gürültü etkiden büyük. Ölçüm Claude'da, kart hafifleyince.
5. `rt_player_bootstrap_ipc.py` satır 57 (`agent.discover` sonucu METHODS dışı metot döndürüyor) ve `rt_player_scene_ipc.py` ilk karede sıfır görünür üçgen okuyor: ikisi de test hatası gibi görünüyor, doğrulayıp düzelt.

### P18 · Karakter üretim paneli — Codex (hemen başlayabilir; P1 ve P7'nin panel kısmı buraya geçti)

**Sorun:** dokuz türün gövdesi yalnız script'ten üretiliyor (`rig.create_body`). Panelde yok; yani kullanıcı kullanamıyor.
**Yap:** yeni `src/UI/CharacterStudioPanel.{h,cpp}` (aşama başına ayrı dosya olabilir), yerleşim ve görsel dil §4. Panel yalnız `rtapi` çağırır, kendine ait durum tutmaz.
- **Sol:** `rig.list_bodies` ile aranabilir tür kartları, ad, boy, "Üret". Altında yalnız çalışan aşamalar: İskelet, Yüzey, Yüz, Hareket.
- **Sağ, Yüzey:** kürk aç/kapat, yoğunluk, `lift`, uzunluk çarpanı, "Oyun için kart pişir" (`hair.create` `use_mesh_map`, `hair.bake_cards`). **Yüz:** çene, ifade, bakış hedefi, dil (`rig.face.get/set`). **İskelet:** görünüm (gri, malzeme, kemik, ağırlık).
- **Alt, Hareket:** `rig.list_motions` düğmeleri, önizle, klip oluştur, hız, kayma ve sınır göstergesi (`rig.preview_motion`).
- Seçili karakter tek yerden okunur; IPC'den değişen değer panelde görünür, tersi de.
**Dosya sınırı:** yeni panel dosyaları + `scene_ui.cpp` sekme bağı + vcxproj. `Hair/*`, `RtApi*Hair*`, `Backend/*`, `BodyCage.*`, `RtApiRigBody.cpp`, `RigMotionSolver.*`, `FaceMotion.*`, `assets/characters/*` başkasında: yalnız çağır. Eksik API görürsen kendin değiştirme, `SORU:` yaz. Eski `CreatureAuthorPanel` böcek, balık, kuş için kalır; dört ayaklı kısmını kaldırma, yalnız yeni panele yönlendir.
**Kabul:** boş sahnede yalnız fareyle kurt üret, kürk ekle, ağzını aç, yürüt, kartı pişir; her adım tek geri almayla döner. 1280 px genişlikte taşma yok. `/Zs` iki hedefte PASS.

### P19 · Böcek modelleri — Codex (P18'den sonra)

`ArthropodFamily.cpp` ve `assets/fauna/insects/*.json`. Karınca, örümcek, yaban arısı, güve ve geyik böceği tariften üretiliyor; önce on iki türün görüntüsünü çıkar, tanınmayanı düzelt. Hedef: baş, göğüs, karın sert ve ayrı parçalar; bacak doğru parçadan çıkar (böcekte göğüs, altı; örümcekte ön gövde, sekiz) ve her eklemde açık halka; anten, çene, kanat damarı; türün rengi ve parlaklığı. Bütçe: 8.500 / 700 / 80 üçgen. **Kabul:** yazısız, siyah siluette tür tanınır; yürüyüşte üçlü adım; kanat kapalıyken gövdeyi delmez.

### Kabul turu 3 (27 Aralık, 17:08 derlemesi)

**Kabul:** kart ve tel renkleri türe uygun (tilki, puma iyi); renk yatarken ve yürürken kalıyor; Player kartlı + gizli telli projeyi açıyor, kartsız teli açık hatayla reddediyor; geyik ve at hareketleri 74/74.
**Ret:** (1) kaydet/aç sonrası kart ve deri rengi yok, Player da beyaz: `C` kayda yazılmıyor. (2) Deride yeşil, pembe, gri yamalar: 13 bitlik renk %25'lik adımlarla atlıyor. (3) RT'de deri beyaz. (4) Yüz kartları yakından hâlâ pul. (5) Teller karttan çok koyu. (6) Geyik ve at okunmuyor: ince boru boyun, uzun boru burun, dar gövde; otlarken burun yere inmiyor.

### P20 · Renk dokudan gelsin — Antigravity (HEMEN; 5. derleme bunu bekliyor)

**Karar (Claude):** renk malzeme sözcüğüne paketlenmez. `C` yolu **sökülür**, renk sıradan albedo dokusudur; kayıt, RT, raster, Player ve GLB böylece kendiliğinden çalışır.
1. **Deri** (`RtApiRigBody.cpp`): `coat_color` değerlerinin iki ana eksenini bul (PCA, tekrar üretilebilir işaret), her köşenin `uv`'si bu düzlemdeki yeri olsun, 64×64 sRGB doku o düzlemin rengini tutsun (kenarda yarım piksel pay). Köşe bölünmez, dikiş olmaz, geçiş yumuşaktır. Renk 0,6 ile çarpılmaz, tam post rengidir. Malzeme taban rengi beyaz. Eksen genişliği sıfırsa düz renk.
2. **Kart** (`HairCards.*`, `RtApiHairCards.cpp`): kart renklerinden en çok 16 renklik palet (tohumlu k-ortalama); atlas aynı desenleri her palet rengi için alt alta tutar (tile yüksekliği 128 yeter, en çok 2048 px). Kart en yakın iki renkten birini uzaklığa göre ağırlıklı seçer. Üç LOD aynı dokuyu kullanır.
3. **Kısa kürkte kart yok:** `fur_length` < 12 mm ise kart üretme, 12–20 mm arasında olasılıkla seyrelt. Yüz, kulak, pati ve bacakta deri dokusu görünür. Boşalan bütçe gövdeye. Sonuç: yüzde pul kalmamalı.
4. **Sök:** `"C"` özniteliği; `VulkanViewportBackend.cpp` üç yerdeki `C` paketlemesi; `VulkanBackend.cpp` `tintedMaterialWords` ve iki kullanımı; `closesthit.rchit` `rtVertexTint`; `shadow_anyhit.rahit` iki maske satırı + include. `Cd` bitki yolu aynen kalır. İki `.spv`: `-O --target-env=vulkan1.3`, iki yere kopyala.
5. **Teller:** Material görünümünde aynı ışıkta telin ortalama rengi `coat_color`'dan çok koyu. Nedenini bul; kart ile tel ortalaması %20 içinde olsun.
6. Test (`rt_rig_body_ipc.py` ya da yeni dosya): kaydet/aç sonrası deri ve kart malzemesinin dokusu var, `uv` aynı.
**Teslim:** `TESLIM: P20 | …`, iki hedefte `/Zs`. Teslimden önce 1–6'nın her birine tek satır "yapıldı / yapılmadı" yaz; atlanan maddeyi gizleme (geçen partide üçgen bütçesi atlanmıştı).

### P21 · Geyik ve at gövdesi — Claude (`rigs+bodies/{red_deer,horse}.json`)


**Durum (17:55):** iskelet ve gövde baştan yazıldı (bilek .30 H, diz .37 H, topuk eklemi `toe`, toynak `tip`; gövde boyu = cidago boyu). Yeni gövde alanları: `legs.*.toes.hoof` [ön z, arka z, yarı genişlik] ve `trunk.nose_pad` (atta `false`). `ungulate.json`: otlama gerçekten yere iniyor; `lie` toynaklıya özel (ön diz üstüne çöker, göğüs üstüne yatar, arkadan kalkar); çifte, sıçrama ve geri çekilme eklem sınırlarını aşmıyor. Python ölçümü geçti, motorda canlı kabul 5. derlemeden sonra.

### P22 · Player açılışı ve testleri — Antigravity (P20 bitti, HEMEN)

1. Kartı olmayan saçlı sahneyi Player reddedince önceki proje açık ve sağlam kalmalı (şu an `project_path` boş kalıyor): denetim, eski sahne boşaltılmadan ÖNCE yapılsın.
2. `scripts/test/rt_player_hair_cards_ipc.py`: 57. satırdaki METHODS sorgusu ve sahne testinin ilk kare beklemesi düzelsin; iki yere kopyala.
3. Sonra **at yelesi, perçemi ve kuyruk tüyü** ile geyik boyun yelesi: ayrı bir saç grubu, tel ve kart birlikte. Kök bölgesi gövde tarifinden gelsin (`bodies/horse.json` içine `mane` alanı: boyun üst hattı noktaları, uzunluk, yatma yönü); gövde kafesine ve iskelete DOKUNMA. Kuyruk kemiklerini izlesin. Kart bütçesi LOD0'da en çok +8 bin üçgen.

### P24 · Oyun kürkü: deriye pişen doku + geniş şeritler — Antigravity (P22b'den sonra)

**Neden:** kullanıcının gösterdiği leopar (kart + deri karışımı) ölçüldü: bütün hayvan 41.640 üçgen, tek 4K doku takımı (renk, normal, opaklık). Küçük kart yok; kürk görüntüsü **derinin dokusunda**. Boyun, göğüs, yanak, bacak arkası, karın ve kuyruk altında üst üste binen **geniş, ucu saçaklı şeritler** var; bıyık ve kaş ayrı ince geometri (toplam yaklaşık 115 parça). Bizim LOD0'da yalnız kartlar yaklaşık 80 bin üçgen ve seyrek kaldığı yerde (özellikle yüz) kopuk pul gibi duruyor. Leopar yalnız ÖLÇÜ kaynağıdır; dokusu ve modeli kopyalanmaz.

1. **UV:** Body için mevcut UV araçları (`UvService`, smart unwrap + pack); yeni açma kodu yazma. P20'nin renk düzlemi UV'si bunun yerini alır. Dikkat: eşzamanlı atlas sınırı 25.000 üçgen, gövde yaklaşık 48.000; uygun yolu seç (async ya da kaba kafeste açıp bölmek). Dikişte köşe bölünmesi iskelet ağırlıklarını, `fur_*` özniteliklerini ve sağ/sol pariteyi bozmamalı.
2. **Deri dokusu** (GPU ya da çok iş parçacıklı CPU; 2K varsayılan, 4K seçenek): her teksel için gövdenin duruş konumu, normal, `fur_dir`, `fur_length`, `coat_color` alınır. Kıl deseni = 3B gürültünün `fur_dir` boyunca ortalanması (LIC); 3B uzayda hesaplandığı için UV dikişinde iz kalmaz. İki ölçek: tek kıl ve tutam. Çıktı: renk, normal, pürüzlülük, örtülme. Kısa kürkte (yüz, bacak, kulak) kıl izi ince ve kısa olur. Başvuru: `scripts/character/fur_texture_reference.py` (`lic`, kıl hücresi 0,7–1,4 mm, tutam 4,5 katı; adım aralığı hücreden büyük olmasın). Kurt yüzünde tek kart olmadan temiz sonuç verdi.
3. **Şeritler** (`light` kalitenin ana parçası): kürk yönüne dik sıralar halinde, kiremit gibi üst üste binen geniş şeritler. Şerit derinin eğrisini izler (genişlikte 6–12 bölüm, boyda 2–3), kökü derinin içine gömülü, ucu `fur_length` kadar kalkık, uç kenarı saçaklı opaklık. Rengi ve deseni kökteki deri dokusundan gelir, böylece şerit ile deri arasında sınır görünmez. Yerler: ense ve boyun yakası, göğüs, yanak ve çene altı, karın çizgisi, bacak arkaları, kuyruk, kulak kenarı. Yer seçimi `fur_length` ve tarifteki bölge listesinden; tür adı koda yazılmaz.
4. **Bıyık ve kaş telleri:** az sayıda (yan başına 8–12 bıyık, 3–5 kaş) ince eğri geometri; kökleri tarifte.
5. **Bütçe:** LOD0'da şerit + bıyık en çok 12 bin, LOD1 4 bin, LOD2 0 (yalnız deri dokusu) üçgen. Sinematik yol (tel saç) değişmez; hepsi aynı `fur_*` alanlarını okur.
   **Kart sistemi KALIR (kullanıcı kararı):** `quality` ayarı: `light` = deri dokusu + şeritler (varsayılan, bütçe yukarıda); `cinematic_light` = bunlara ek olarak küçük kartlar (altta deri dokusu olduğu için seyrek yer kopuk durmaz; LOD0 en çok 80 bin üçgen). Yele, perçem, kuyruk ve uzun tüylü bölgeler **her kalitede kart** kullanır; bölgeyi hayvanın tarifi söyler, kod tür adı bilmez.
6. Dört dokunuş (API, IPC, Python, yetki + overlay), panelde tek "Oyun kürkü pişir" düğmesi, tek geri alma, kaydet/aç, Player.

7. **Kaynak dokular Nano Banana ile üretilir (kullanıcı önerisi; Antigravity'nin aracı).** Dosyalar `RayTrophiStudio/assets/characters/textures/` altında, bütün türlerin paylaştığı kitaplık:
   - saçaklı şerit takımı: kısa, orta, uzun, yele/kuyruk; her birinden 4 çeşit, kök altta, uç üstte, düz siyah zeminde açık gri kıl (opaklık buradan çıkarılır);
   - döşenebilir kürk ayrıntısı (kısa, orta, uzun; kıllar tek yöne, düz ışık);
   - iris (kurt, kedi, geyik/at yatay gözbebekli), burun derisi, pati yastığı, dil, toynak.
   Kurallar: **renk taşımaz** (gri; renk `coat_color`'dan gelir; iris hariç), gölge ve parlama pişmiş olmaz, kenarlar gerçekten döşenir (kaydırarak sına), normal harita gri yükseklikten hesaplanır. Bütün gövdenin haritası üretilen resimden ALINMAZ: tarama yönü ve sağ/sol uyumu bozulur; gövde deseni 2. maddedeki LIC'tir, döşenebilir ayrıntı onun gürültü kaynağının yerine ya da üstüne, `fur_dir` yönünde biner. Her dosyanın istemi ve tarihi aynı klasörde `SOURCES.md`'ye yazılır. Resim yoksa motor hesaplanan desenle çalışmaya devam eder ve uyarı yazar.

**Kabul (Claude):** kurt, puma ve atta yüz yakın planı ve 5 m; pul yok, deri ile şerit arasında sınır yok, dikiş izi yok; şeritler yürüyüş ve yatışta gövdeden kopmuyor; önce/sonra raster GPU süresi.

### P24b · P24 düzeltmeleri (Claude kod incelemesi) — Antigravity

Doğru olanlar: xatlas ile açma + öznitelik taşıma, LIC taşıması, tek geri alma, kalite ayarı, yele kartı. Düzelt:

1. **Normal haritanın ekseni yanlış.** `nTs` (kürk yönü, dik yön) çiftinde yazılıyor; gölgelendirici UV teğetini kullanır, yani ışık her UV adasında başka yöne döner. Dünya (duruş) uzayında `n' = normalize(nn - b*dH_b - d*dH_d)` hesapla, sonra üçgenin **UV'den türeyen** teğet/bi-teğetine izdüşür (işaret ve V yönü `closesthit.rchit` ile raster frag'ın teğet kurulumuyla aynı olmalı; oku ve oraya uy). Test: düz bir levhada UV'yi 90° döndür, aydınlatılmış sonuç değişmemeli.
2. **Şeritler hâlâ küçük kart** (4–11 cm, tek köşeye bağlı, düz parabol). İstenen **deri üstünde yürüyen şerit**:
   - Tohum: `fur_length` ≥ 22 mm·ölçek köşeleri; sıra karıştırılmış (tohumlu) ve sol/sağ eşit. Şu anki sıralı tarama `maxStrips` dolunca durduğu için gövdenin yalnız bir yanını doldurabilir (köşeler yarı yarıya aynalı dizilir).
   - Genişlik: tohumdan `cross(n, fur_dir)` yönünde iki yana 1,5–2,5 cm adımlarla yürü; her adımda yüzeye en yakın noktaya izdüş (uzamsal ızgara; bütün köşeleri tarama), yönü yeniden hesapla. Yan başına en çok 6–8 adım; kürk kısalınca ya da normal 60°'den çok dönünce dur. Şerit genişliği 12–30 cm·ölçek olur.
   - Boy: her sütunda `fur_dir` boyunca 2–3 adım, yine yüzeye izdüşür, uçta `fur_length`·0,3 kalkar, kök 2 mm içeride. Sonraki sıra, öncekinin boyunun %55–65'i kadar geride: kiremit.
   - **Her köşe kendi en yakın deri noktasının ağırlığını alır** (tek ağırlık değil), böylece bükülen boyunda şerit de bükülür.
3. **Renk:** düz palet yerine her şeride atlasta kendi hücresi; hücredeki her teksel, şeridin izdüştüğü deri noktasında **aynı `evalFurHeight` ve `coat_color`** ile hesaplanır. Kökte deriyle birebir aynı renk ve desen çıkar, sınır görünmez. Saçak opaklığı yalnız son %40'ta (Nano Banana şerit takımı gelince oradan). Atlas 2K.
4. **Yeniden pişirme birikmesin:** aynı karakterde ikinci çağrı eski şerit nesnelerini, atlası ve malzemeyi değiştirir (`_LOD0_2` olmasın), tek geri almada eski hali döner.
5. **Doku adı her pişirmede yeni olmalı** (ör. sayaç ya da içerik özeti): `SceneTextureManager` dokuyu adıyla tanır, aynı adla ikinci pişirme ekranda ESKİ dokuyu gösterir.
6. LOD0 ve LOD1 aynı anda görünmemeli: `HairCards` çok LOD'lu yolunun aynısını kullan; değilse nasıl seçildiğini teslimde yaz.
7. `templateHeightOf`/`meshBindHeightOf` artık üç yerde: tek ortak yardımcıya al.

**Teslim:** `TESLIM: P24b | …`, 1–7'nin her birine tek satır.

### P23 · Kalan böcekler — Codex

Ateş böceği ve sivrisinek sürüsü eski çizim yolunda: `ArthropodFamily` tariflerine taşı (sürü için en kaba LOD ≤ 80 üçgen). Ardından kelebek ve çekirge tarifleri. Eski yol başka kullanan kalmadıysa sökülsün. Görsel kabul Claude'da.

### Kabul turu 5 (27 Aralık, 17:53 derlemesi)

**Geçti:** deri ve kart rengi Material, Rendered, kaydet/aç ve Player'da doğru; tilki ve puma yüzünde pul yok; at ve geyik gövdesi ile yürüyüş, dörtnal, otlama, yatış, çifte; `rt_rig_body` 22/22, `rt_rig_motion` 140/140 (kurt, kedi, at, geyik); saç oluştur/güncelle/sil geri alması; böcek modelleri testi. **Kaldı:** aşağıdaki P25; kurt başında az pul (P24b ile gider); kart maliyeti ölçülemedi (oynaklık farktan büyük; yalnız depth_prepass 0,27 → 0,89 ms belli).

### Kabul turu 6 (27 Aralık, 18:21 derlemesi)

Oyun kürkü ilk kez canlı. **İyi:** deriye pişen kıl deseni (kurt, tilki, at yüzü pulsuz ve deliksiz), kurt irisi, geri alma, Player, maliyet (+0,16 ms, 10/10 çift), hareketle bükülme. **RED:** gövde şeritleri. Sert kenarlı, deriden gri kiremitler gibi duruyor; sırtta ve karında dişli siyah parçalar, Rendered'da her kenarda koyu çizgi. Puma pişirmesi Studio'yu çökertiyor. Yele ve kuyruk kirpi gibi dik.

**At gövdesi 2. sürüm (27 Aralık, Claude):** kullanıcı "çizgi film atı gibi" dedi. Beğendiği düşük poligonlu atın yalnız oranları ölçüldü (mesh kopyalanmadı), siluet bindirilerek baş 7,5 cm alçaltıldı, %5 kısaltıldı, 9 derece aşağı çevrildi; gırtlak, çene, ağız ucu, kaslar yeniden verildi. `horse.json` gövde ve iskelet birlikte değişti: biri eski kalırsa göz ve çene kayar. `graze` boyun/baş/gövde açıları at ve geyik için ortak düzeltildi. C++ = Python 9/9.

### P24e · Oyun kürkü tur 6 düzeltmeleri — Antigravity (HEMEN)

**Karar:** böğrü ve sırtı şerit KAPLAMAZ; orada kürk yalnız deri dokusudur. Şerit yalnız siluette tüyün taştığı yerde olur.
1. **Puma çökmesi (0xC0000005):** en olası neden, tohum çıkmayınca `stripTex` boş kalırken bıyıkların 0x0 dokuya bağlanması (`RtApiGameFur.cpp`, `buildGameFurStripsAndWhiskers` erken dönüşleri). Boş atlasta bıyığa ayrı, düz renkli küçük doku ver. Dokuz türün hepsini test betiğine koy.
2. **Bölgeler:** gövde tarifinde `fur_strips` listesi (kemik grubu + yoğunluk): kurt, köpek, çakal, tilki, vaşak için yele halkası/yanak, kuyruk, karın hattı, uyluk arkası; kedi için kuyruk ve yanak; puma, at, geyik için gövde şeridi YOK. Liste yoksa şerit yok.
3. **Kenar:** kök kenarı ve iki yan da saydamlıkla deriye karışsın (kök %15, yan %20, kıl kıl); kök kenarı derinin 1 mm üstünde, tam opak kök çizgisi görünmesin. Uç kalkışı tüy boyunun %30'u yerine en çok %12'si.
4. **Gri renk:** şerit ile deri aynı formülden renk alıyor ama ekranda gri. `translucent = 0.12`, malzemenin öteki alanları ve atlas mip'i arasından nedenini bul; şerit malzemesi deri malzemesinin kopyası olsun, yalnız doku ve kesme farklı. Ölçü: yan yana deri/şerit ortalama farkı %5'ten az.
5. **Siyah arka yüz:** arkadan görülen şeritte normal izleyiciye çevrilsin ya da gövde normali kullanılsın (raster ve RT aynı). RT'deki koyu kenar çizgisi: gölge ışını kendi derisine/şeridine çarpıyor olabilir; kök boşluğu ve kesme eşiğine bak.
6. **Yele ve kuyruk:** `BodyMane.cpp` kılavuzları doğru yöne eğiyor gibi görünüyor ama canlıda teller deriden dik çıkıyor. Yazılan noktalar sonradan eziliyor mu (yeniden üretim, `groomedPositions`, ara teller, stil) önce onu ÖLÇ. Kabul: yele tellerinin ucu kökünden aşağıda ve boynun tek yanında (>%90), perçem alında, kuyruk ucu kökten en az `tail_length`'in %80'i kadar aşağıda. `rt_rig_mane_ipc.py` bunu ölçsün.
7. `rt_rig_mane_ipc.py`: `use_mesh_map` ayarı `settings` içinde okunmuyor, düz ver. `rt_game_fur_ipc.py`: `material.get` için `object_name` + `param`.
8. `cinematic_light` gövde tüyü yokken sessizce `light` ile aynı sonucu veriyor: açık hata döndür ("önce hair.create"). Yelesi olan türde tel yoksa `light` pişirmesi yeleyi kendisi üretsin.
9. Tilkinin sırtındaki ince beyaz çizgi: UV ada sınırı, taşma payı ya da renk örneklemesi. Kaynağını bul.
**Teslim:** `TESLIM: P24e | …`, her maddeye tek satır.

### P26 · Boyanmış ince ayrıntı ve at düzeltmeleri — Antigravity (P24e/P25 bitti, HEMEN)

At başı gerçek fotoğrafa ve ölçülen bir baş heykeline göre yeniden işlendi (Claude; heykelden yalnız oran alındı, ağ kopyalanmadı): alın–burun çizgisi düz, burun önü dik, ağız 12 cm, burun deliği yanda. Kesitler baş koordinatında (`a` yüz boyunca, `d` alından aşağı) yazıldı; geyik ve öteki toynaklılar aynı yolla ölçülür. Sıradaki hareket: şaha kalkma (heykel pozu ölçü). `BodyCage.cpp` ve `body_cage.py` iki yeni isteğe bağlı alan okur, `mouth.seal` ve `nostril.turn`; öteki türler aynı. Büyük biçim ağda, ince ayrıntı (damar, kırışık, koyu ağız ucu, kıl geçişi) boyanmış resimde.
1. **Boyama yolu:** gövde tarifinde isteğe bağlı `paint` listesi: `{"color": "paint_horse_head_color.png", "height": "…", "rect": {"z": [a, b], "y": [c, d]}, "relief_mm": 1.5, "strength": 1}`. `bakeGameFurSkin` texel başına dinlenme konumunu resme yandan (x ekseni boyunca) izdüşürür, sol ve sağ aynı resim. Ağırlık: `smoothstep(0.25, 0.6, |n.x|)` × resmin kenarından 3 cm yumuşama × beyaz zemin maskesi. Ağırlığın kalanı bugünkü renk ve LIC. Kulak içi gibi arkada kalan yüzey: aynı izdüşümde öndeki yüzeyin 2 cm'den gerisindeyse ağırlık 0.
2. Renk: resim deri rengini DEĞİŞTİRİR (LIC onun üstünde kalır). Yükseklik: eğimi metreyle hesaplanıp LIC normaline eklenir. Resim yoksa sessizce atla ama `textures_used`'a yazma.
3. **Kürk rengi:** `coat.muzzle` (renk; göz ile burun ucu arası `snout` 0,55→0,85 arası karışır) ve `coat.leg_top` (metre; bacak rengi bu yüksekliğin altında tam, %25 üstünde sıfır). İkisi de isteğe bağlı, hem `body_cage.py` `fur` hem `BodyCage.cpp`; `check_body_port.py` 9 türde 9/9 kalmalı. At: muzzle [.03,.026,.025], leg_top 0.55 (ön diz ve arka diz hizası).
4. **Yele:** canlıda kısa, küt, dikdörtgen bloklar. Uzunluk kökten uca 25–32 cm, telin en çok %20'si yukarı kalksın, sonra boyna yatsın (deriden 1–2 cm); kart boyu en az 25 cm, uçları incelsin ve boyları %25 farklı olsun; kök kartları tepe çizgisinin iki yanında 1,5 cm içeride başlasın ki üstte küt kenar görünmesin. Perçem iki kulak arasından alına düşsün.
5. **Göz:** `Pupils` hâlâ çiziliyor (gözbebeğinin çevresinde beyaz halka, `c_horse_iris`): `visible=false` sonradan eziliyor olabilir; dokulu iris varsa parçayı hiç üretme, yüz sistemi onsuz çalışsın.
**Teslim:** `TESLIM: P26 | …`, her maddeye tek satır.

### P27 · Canlı tur 7 düzeltmeleri — Antigravity (P26 kodundan sonra, aynı derlemede)

Tur 7 (7. derleme): deriye pişen kürk iyi, dokuz tür çökmeden pişiyor, geri alma, tel rengi kaydı ve Player geçti. Kalanlar:
1. **Şerit yalnız ilk karakterde:** `GameFurBaker.cpp` `vertexRegionDensity` deri ağırlığının kemik numarasını şablonun `boneNames` listesinde arıyor. Sahnede numara bütün karakterler boyunca ortak ilerler, ikinci karakterde liste dışına düşüp 0 döner. Kemik adını sahnedeki kemik tablosundan al, karakter önekini at, sonra kurala bak. Aynı varsayımı `BodyMane`, `HairCards` ve yüz kodunda da ara. Ölçü: aynı sahnede iki kurt, ikisinde de 91 şerit.
2. **Rendered'da şerit kenarında koyu çizgi** (kurt, tilki; boyun, böğür, but, kuyruk): kök kenarı derinin 1 mm altına girsin, kök %20'de alfa 0'dan başlasın, şerit normali derinin normali olsun, şerit kendi derisine gölge düşürmesin (gölge ışınında alfa okunuyor mu bak). Böğür ve but bölgelerini `fur_strips`'ten çıkar; şerit yalnız kürkün taştığı yerde kalır: gerdan altı, karın çizgisi, kuyruk ucu. Çizgi yine görünürse gövde şeridi tamamen kalkar, pişmiş kürk yeter.
3. **Tilkide açık renk uzun düz çubuk** (sol yan, ağızdan sırta) ve çenede düz blok: hangi parça olduğunu `whiskerCount=0` ile ayır, düzelt.
4. **`rig.face.set` kaydedilmiyor:** kaydet/aç sonrası `enabled`, `jaw`, `target` sıfırlanıyor. Projeye yaz ve geri oku; Player da okusun.
5. **Sinematik tel deriden koyu** (oran kurt 0,57, tilki 0,48, puma 0,80): gövde dokusuyla aynı renk uzayı mı, tel gölgesi mi, ayır. Hedef 0,85–1,1.
6. **Testler:** `rt_rig_coat_texture_ipc.py` olmayan metodları çağırıyor (`material.get albedo_texture`, `mesh.get_uvs`, `hair.bake_cards` adsız), `rt_player_hair_cards_ipc.py` `try_call` demetini liste sanıyor. İkisini gerçek API'ye göre yaz, `x64/Release/scripts` kopyasını da güncelle. `rt_rig_mane_ipc.py`: yarım boy atta yele oranı 0,380 (beklenen 0,45–0,55); ölçek iki kez mi uygulanıyor bak, eşiği gevşetme.
**Teslim:** `TESLIM: P27 | …`, her maddeye tek satır.

### P25 · Tur 5 düzeltmeleri — 5 ve 6 Codex; 1–4, 7, 8 Antigravity (P24e'den sonra)

`Hair/GameFurBaker*`, `RtApiGameFur*`, `HairCards*`, `BodyMane*` Antigravity'de; Codex onlara dokunmaz.
1. **Tel rengi kaydet/aç sonrası kayboluyor:** `HairSystem.cpp` kaydı `hasCoatColor`/`coatColor` (kılavuz ve ara teller) yazmıyor; ekle, eski dosya açılmaya devam etsin. Test: `hair.get` ya da yeni bir okuma ile renk kaydet/aç öncesi = sonrası.
2. **RT'de tel rengi** deri ve karttan farklı (kurt koyu, tilki kızıl kahve, puma benekli): `hair_closesthit.rchit` `coat_color`'ı ne diye okuyor? Tel ortalama rengi derininkinin %20'si içinde olsun. `.spv` iki yere.
3. `rt_rig_coat_texture_ipc.py` 22, 34, 45, 46. satır: `material.get` imzası `object_name` + `param`. Düzelt, iki yere kopyala.
4. `rt_player_hair_cards_ipc.py`: iskelet animasyonu oynarken görüntü hiç "durulmuş" olmaz; bekleme ölçütü kare sayısı olsun ya da test animasyonu durdursun.
5. **Güve ve yaban arısı** sahneye konunca (`fauna.author.add_character`) kanatlar açık; önizlemede kapalı. Yerleştirilen karakter dinlenme pozunda (kanat kapalı) başlasın. Tur 6: kelebek, çekirge, ateş böceği ve sivrisinekte de aynı; ateş böceğinin ışığı sahnede hiç görünmüyor.
6. **Geyik böceği** karıncaya benziyor: iri, dallı çene (boyun üçte biri), geniş ön göğüs kalkanı, ortadan çizgili iki sert kanat kını, kalın bacak. Karıncadan uzaktan da ayrılmalı.
7. Karakter hareketi zaman çizgisini gerekirse uzatsın: at yatışı 261 kare, varsayılan çizgi 250'de bitiyor.
8. Character Studio sekmesi dışarıdan açılamıyor: mevcut `rt.editor` panel görünürlüğü yoluna ekle (değer, çizim değil).
**Teslim:** `TESLIM: P25 | …`, 1–8'in her birine tek satır.

### P29 · Kuş uçuş davranışı — Codex (HEMEN; Claude aynı anda gövde ve iskeleti motora taşıyor)

Kullanıcı kuşların davranışını "hiç doğal değil" buldu. Yeni kuş gövdesi (`scripts/character/bird_body.py`, karga ve şahin) onaylandı; bu paket onu kimin, nasıl uçuracağını yazar. Kapsam `Fauna/Birds/**`, `include/Fauna/BirdWorld.h`, `BirdSceneFeed.*`, `assets/fauna/birds/*.json` alanları, kuşların IPC okuması ve testleri. **Dokunma:** `Animation/**`, `Api/RtApiRig*`, `assets/characters/**`, `bird_body.py`, `Fauna/Render/**` (çizimi Claude bağlayacak).

**Gövdeye giden değerler.** `BirdPose` şunları da taşısın (hepsi kare başına sürekli, sıçramasız): `wing_phase` (0 kanat en üstte), `flap_power` 0 süzülme..1 tam çırpış, `wing_fold` 0 açık..1 bedene kapalı, `tail_fan` 0..1, `legs_down` 0..1, `head_yaw/head_pitch` (radyan, gövdeye göre). `wing_spread` kalkar, kullananları güncelle. Anlamlar `bird_body.py` içindeki `fly(phase, power, pitch, bank)` ve `settle(u)` ile aynı. Arayüzü İLK iş yaz ve panoya `TESLIM: P29a` düş; Claude çizimi ona bağlayacak.

1. **Uçuş fiziği:** hız, yükseklik ve dönüş birbirine bağlı olsun. Yatış açısı dönüşten gelir (tan yatış = v²/(r·g)), burun açısı tırmanıştan. Süzülürken irtifa kaybı kuşun süzülme oranıyla (karga ve şahin için kaynaklı değer; kaynak yoksa "tahmin" yaz). Çırpma sıklığı gövde boyundan ve yükten değişsin, tırmanışta ve kalkışta artsın.
2. **Tür karakteri (JSON, koda tür adı yazma):** karga 6–12 çırpış + kısa süzülme, rüzgârda yalpalama, küçük gevşek gruplar. Şahin seyrek ve derin 3–5 çırpış, sonra uzun süzülme; ısınan yamaç ve güneşli açıklık üstünde termikte daire çizerek yükselme (yarıçap ve yükselme hızı alandan), tepeye varınca düz süzülüp yeni termiğe geçme; yamaç rüzgârında asılı kalma.
3. **Kalkış ve konma:** kalkışta çömelme, bacakla itme, ilk 3–5 çırpış büyük ve hızlı, bacaklar sonra toplanır. Konmada alttan yaklaşma, son metrede yukarı kavis, gövde dikleşir, kuyruk açılır, bacaklar uzanır, hız temasta sıfıra yakın, sonra kanat `wing_fold` ile 0,5 sn içinde kapanır. Ayak dala ya da zemine değdiği noktada kalır, içinden geçmez.
4. **Tünek:** ağaç dalı, kaya, çatı ve zemin; dal kalınlığı ve eğimi kuşa uygunsa. İki kuş aynı yere konmaz. Tünekte baş hareketleri kısa ve sıçramalı (dur, bak, dur), arada tüy kabartma, kanat düzeltme için eylem kodu.
5. **Av ve kaçış:** şahin tünekten ya da daireden gözler, uygun küçük avı seçer, kanat yarı kapalı dalar (`wing_fold` 0,5–0,7), son anda açar, bacak öne. Av sistemi ve hasar mevcut `FaunaAlerts` yolundan. Kuş sürüleri şahin yaklaşınca toplu kaçar; kargalar şahini rahatsız eder (sınırlı sayıda, kısa süre).
6. **Zemin ve engel:** ağaç tacı, yamaç ve binaya girmez; `advance` 2000 kuşta bugünkü süresini %20'den fazla aşmasın (önce ölç, iki sayıyı da yaz). Uzak kuşlar ucuz yolda kalsın. Tohum aynıysa sonuç aynı, kaydet/aç korunur.
7. **QA:** ayarlar ve tek kuşun durumu IPC ile okunabilsin (`agent.discover` özeti, Python, yetki satırı). Motor dışı test: irtifa/hız/yatış sürekliliği, süzülme oranı, termikte net yükselme, konma hızı < 1 m/s ve ayak hatası < 2 cm, iki kuş aynı tünekte yok, 10 dk'da engel içi süre 0, aynı tohum = aynı sonuç. Ağaçsız ve rüzgârsız sahnede de çalışsın.

**Kapalı türler kapalı kalır** (`"enabled": false`; Claude yeni gövde bağlanınca açacak). Deneme için testte ya da IPC ile aç, dosyaya yazma. Yalnız Studio ve Player `/Zs`; derlemeyi Claude alır. **Teslim:** `TESLIM: P29a` (arayüz), sonra `TESLIM: P29b | …` 1–7'nin her birine tek satır ve ölçülen sayılar.

### P30 · Kuş gövdesi ve iskeleti motora — Antigravity (HEMEN)

Kullanıcı kargayı ve şahini onayladı. Referans hazır: `scripts/character/bird_rig.py` (tek gövde, 127/135 kemik, köşe başına en çok 4 ağırlık), şekiller ve pozlar `bird_body.py` içinde. İş **birebir çeviri**: ölçüleri, sayıları, sırayı değiştirme; Python dosyalarına dokunma. Yanlış görünen bir şey varsa `SORU:` yaz.

1. **C++:** yeni `Animation/BirdBody.{h,cpp}` (gerekirse `BirdPose.cpp`; dosya 2000 satırı geçmesin). `BirdRig.names/bodyframes/frames/stand/build` ve `bird_body.py` içinden kullanılanlar: `Bird.wing/front/side/lay/blend/chain/skull/unroll/gape`, `spline`, `feather`, `stand`, `fly`, `settle`. `Rand` aynı üretici. double ile hesapla, float'a yalnız çıkışta çevir.
2. **Belgeler:** `assets/characters/{rigs,bodies}/{crow,hawk}.json`, `"plan": "bird"`; `CROW` ve `HAWK` sözlükleri JSON'dan okunur, C++'a tür adı ya da ölçü yazılmaz. `motions/bird.json`: `stand`, `glide`, `flap`, `flap_glide`, `settle` (kapanma), `unfold` (açılma).
3. **İskelet yolu:** `readRig`, `fromDocument`, `bindMotion` dört ayaklı rollerini zorunlu tutuyor. Kuş için ayrı dal aç; dört ayaklı yolun sonucu değişmesin. `Motion::sample` kuşta `frames(q)` karelerini verir. **Dikkat:** kuşta tüy ve örtü kemikleri ebeveynine göre yer de değiştirir. `buildBodyMotionClip` yalnız kökün konumunu yazıyor; kuşta her kemiğin konum anahtarı yazılmalı, yoksa kanat kapanınca tüyler yerinden kopar. Eski `avian()` şablonu yeni kuş çalışınca sökülür.
4. **Malzeme:** `Body` ve `Bill` → `paint_<ad>_head_color/height.png` (UV hazır). `Eyes` → `iris_hawk.png`; kargada şimdilik kurt irisi koyulaştırılmış. `Legs`, `Claws` düz renk (`color.leg`, `color.bill`). `Feathers` → 4×4 atlas `feathers_<ad>.png` 2048², hücre sırası `CELL`, V yukarı doğru kökten uca. Atlası Nano Banana kotası varsa üret, yoksa `scripts/character/paint_bird_feathers.py` ile kodda boya ve `SOURCES.md`'ye **hangisi olduğunu doğru yaz**. Renkler `bird_body.py` renk sözlüğünden; uçuş tüyünde sap çizgisi, koyu uç ve şahinde silik enine bantlar. Tüy iki yüzlü çizilsin.
5. **API:** mevcut `rig.body*` ve hareket listesi kuşları da göstersin (yeni ad uydurma); IPC, Python, yetki, overlay ve üretici, panelde tür listesi.
6. **Birebir denetim:** `scripts/character/check_bird_port.py` ve motorun kaynağını derleyen küçük dış program. Karga ve şahin için: kemik adı/ebeveyn sırası, köşe/üçgen/UV/ağırlık ve `stand`, `fly(0; .35; .7, güç 1)`, `fly(güç 0)`, `settle(0; .25; .5; .75; 1)` kareleri. Ölçüt: üçgen ve kemik indisleri aynı, konum farkı < 1e-5 m, ağırlık ve UV farkı < 1e-5, kare dönüşü farkı < 1e-5. **Klip denetimi ayrı:** `buildBodyMotionClip` çıktısını ileri kinematikle aç, `frames` ile karşılaştır (< 1e-4 m). 3. maddedeki kopma hatasını yalnız bu yakalar. Dört ayaklı `check_body_port.py` ve `check_port.py` hâlâ geçmeli.

Tam derlemeyi Claude alır; sen `/Zs` ve küçük dış program. `Fauna/**` Codex'te (P29). **Teslim:** `TESLIM: P30 | …`, altı maddeye birer satır, denetim çıktısının en büyük farkları.

### P31 · Tilkinin yüz işaretleri — Antigravity (P30'dan sonra)

Kullanıcı sahnedeki tilkide kedi gözü gördü; Claude `iris_fox.png` (kehribar, dik yarık bebek) ile değiştirdi. Referans fotoğrafta (kızıl tilki, üç çeyrek ön) olup bizde olmayanlar:

1. Göz çevresinde siyah sürme, iç köşeden buruna doğru koyu gözyaşı çizgisi (göz boyu kadar, uca doğru incelir).
2. Kulak arkası siyah, kulak içi açık krem.
3. Ağız çevresi, yanak altı, boğaz ve göğüs önü beyaz; burun sırtı kızıl kalır. Sınır yumuşak ama belirgin.
4. Ön bacakta siyah çorap dirseğe doğru söner, arka bacakta yalnız ayak ve topuk önü koyu. Kuyruk ucu beyaz.

Yol: `body_cage.py` ve `BodyCage.cpp` `coat` bölümüne isteğe bağlı alanlar (`eye_line`, `ear_back`, `ear_inside`, `throat`, `sock`, `tail_tip`); alan yoksa sonuç bugünküyle aynı. Çakal, köpek ve kurt da kullanabilsin, koda tür adı yazma. Köşe rengi göz çizgisi için fazla kabaysa at başındaki gibi yüz boyası (`paint_fox_head_color.png`) kullan. Kabul: `check_body_port.py` 9 PASS, sonra yandan ve önden iki görüntü (scratchpad).

### P32 · 9. derleme canlı test bulguları — Antigravity (P30'dan sonra, P31 ile aynı derlemede)

Geçenler: ikinci kurdun şeritleri (4/4), at yelesi ve kuyruğu, boyalı kafa dokusu, kaydet/aç doku ve kart koruması.

1. **Yüz pozu kayıttan açılınca uygulanmıyor.** Değerler geliyor ama kurt ağzı kapalı duruyor; `rig.face.set` bir kez çağrılınca düzeliyor. Olası sebep (kod okumasından): `deserializeFace` `f.bones` eşlemesini doldurmuyor, o yalnız `faceCommand` içinde kuruluyor. Eşlemeyi tek yerde kur, Player yolu da kapansın.
2. **Kart LOD'ları:** `Horse_Body_HairCards_LOD0/1/2` Studio'da aynı anda görünür. Şeritlerdeki gibi yalnız LOD0 görünsün.
3. **Yele:** düz, bloklu kart ve ucu kesik görünüyor; kulağın yanında gri yama var. Uçlar incelmeli, tutam aralığı düzensiz olmalı.
4. **Kurt göğsü:** ön bacak yanında şeritten gelen küçük siyah yarık.
5. **Test betikleri:** `rt_game_fur_ipc.py` (köpek ve kedide 0 gövde şeridi beklenen mi, karar ver ve beklentiyi ona göre yaz; `albedo_texture` parametresi yok; `scene.list_objects` ve `undo` kullanımı yanlış), `rt_rig_coat_texture_ipc.py` (`_LOD0` iki kez ekleniyor), `rt_player_hair_cards_ipc.py` (`render_pending` hiç düşmüyor; hata betikte mi Player'da mı, ayır). İki kopya da güncellensin.

Claude'da: at kafasındaki beyaz kesik çizgi, ön yüz uyumsuzluğu ve gövde rengi (`GameFurBaker.cpp`, `horse.json`) yazıldı, derleme bekliyor. Bu iki dosyanın `paint` ve `coat` kısmını değiştirme. Yeni alan: `paint[].body_fade` (metre, gövdeye geçiş genişliği).

### P33 · Yeni karga ve şahin Yaşayan Dünya'da — Antigravity (HEMEN)

Kuşlar 12. derlemede Studio'da kabul edildi: gövde, çırpma ve kanat kapama çalışıyor. Vadide hâlâ görünmüyorlar.

1. `Fauna/Render/**`: karga ve şahin için eski tarif modeli yerine `Animation/BirdBody` gövdesi ve iskeleti çizilir. Gövde ve iskelet tür başına bir kez üretilir, kuş başına üretilmez.
2. Poz `BirdWorld.h` `BirdPose` alanlarından gelir: `wing_phase` (radyan, `fly` için 2π'ye böl), `flap_power`, `wing_fold`, `tail_fan`, `legs_down`, `head_yaw`, `head_pitch`. Kapama ve açma `settle` klibinin ara değerleridir; alanlar arasında sıçrama olmaz.
3. LOD: yakında tam gövde, ortada tek tüy sırası, uzakta basit siluet. Üçgen sayılarını yaz. Gölge aynı pozu kullanır; RT ve Player da çizer.
4. `crow.json` ve `hawk.json` yalnız bu iş bittiğinde `"enabled": true` olur. Diğer kapalı türler kapalı kalır.
5. Ölçüm: 50 karga + 4 şahin için kare başına CPU ve GPU ms, `fauna.birds.get` ile poz alanlarının karşılığı. Canlı deneme derlemeden sonra Claude'da.

### P34 · Baykuş, martı, ördek — Antigravity (P33'ten sonra)

`scripts/character/bird_rig.py` içindeki `HAWK` ve `CROW` tabloları örnektir; yeni tür yalnız yeni tablo ister, kurucu kod değişirse nedeni yazılır.

1. Her tür için gerçek ölçü kaynağı (boy, kanat açıklığı, kütle, gaga, tarsus) tablo yanında yazılır. Baykuş: öne bakan göz ve yüz diski. Martı: uzun dar kanat, perdeli ayak. Ördek: yassı gaga, kısa bacak, perdeli ayak.
2. Önce yalnız Python referansı: türün duruş, süzülme ve çırpma görüntüsü scratchpad'e, TESLIM satırına yolu. **Claude onaylamadan C++ tarafına geçme.**
3. Onaydan sonra C++ tablosu ve `check_bird_port.py --species` 19/19.

### P35 · Tek stüdyo: eski pencere sökülür, yeni panel tamamlanır — Codex (HEMEN, M1'den önce)

**Sorun (kullanıcı, 27 Aralık):** "Creature Studio yenilenmemiş, eski basit böcek ve hayvanlar duruyor." İki giriş var: yeni "Character Studio" sekmesi ve "Living World" sekmesindeki düğmeden açılan eski "Creature Creator Studio" penceresi (`CreatureAuthorPanel.cpp`, `LivingWorldPanel.inl` 600). Kullanıcı eskisini görüyor. P18'deki "eski panel böcek, balık, kuş için kalır" cümlesi GEÇERSİZ.

1. `UI/CreatureAuthorPanel.{h,cpp}` ve penceresi, küçük önizlemesi, `vcxproj` satırları sökülür. "Living World" sekmesindeki düğme `Character Studio` sekmesini açar; tür satırında yeni gövdesi olan tür seçili gelir.
2. Eski tarif türleri hiçbir panelde üretim için sunulmaz. `Fauna/Authoring/*` ve `fauna.author.*` şimdilik kalır (açık türlerin çizimi kullanıyor olabilir); kimin çağırdığını TESLIM'e liste olarak yaz, sökümü ayrıca kararlaştırılacak.
3. Tür listesi `rig.list_bodies` ile gelir ve gruplanır: köpekgil, kedigil, toynaklı, kuş. Karga ve şahin görünür ve üretilir. Her kartta motorun kendi çizdiği küçük resim, ad ve boy. Listede yalnız gerçekten üretilebilen tür olur.
4. Yerleşim §4'teki gibi: solda tür ve aşama rayı, ortada ana viewport, sağda yalnız seçili aşama, altta hareket. Stüdyo kipi (nötr zemin ve ışık, sahne gizli) çıkışta sahneyi, kamerayı ve seçimi aynen geri verir ve proje kaydına girmez.
5. Kuşta da çalışan aşamalar: hareket düğmeleri (çırp, çırp-süzül, süzül, kapat, aç, dur). Kuşta kürk ve yele aşaması gösterilmez.
6. Oynatma: `anim.play` ile seçilen klip duraklatılmışken `anim.set_time` pozu yenilemiyor (canlı görüldü, 12. derleme, arka plan penceresi). Panelin zaman çizgisi duraklatılmışken de pozu göstermeli; IPC aynı sonucu vermeli.

**Kabul:** boş sahnede yalnız fareyle şahin üret, çırptır, kanadını kapattır; kurt üret, kürk pişir, yürüt. "Creature Creator" metni kaynakta kalmaz. 1280 px genişlikte taşma yok. IPC ile panel aynı değeri gösterir. İki hedefte `/Zs` PASS.

### Gün sonu, 28 Aralık (14. ve 15. derleme)

- **Canlı kabul:** karga ve şahin gövdesi, boyalı tüyler (`tone_bird_feathers.py`), Yaşayan Dünya'da raster ve RT uçuş, Character Studio (P35), kuş hareketleri.
- **Kapanan hata:** `BirdModelBake` "malzeme yok" için `UINT32_MAX` yazıyordu; fauna shader'ında yalnız 0 "yok" demektir. Sonuç rastgele GPU okuması ve device lost idi. `ModelBake::addressError()` artık her tabloyu yüklemeden denetler.
- **P35b (panel cilası):** derlendi, otomatik test geçti, yerleşim görüldü; seçili karakterle panel elle görülmedi.
- **P34 (baykuş, martı, ördek):** Python modelleri onaylı; C++ tablosu yazılmadı.
- **P36:** at yelesi seyrek ve gri tutamlı.

## 6. Kalite kontrol

Teslim eden ajan panoya şunları yazar: değişen dosyalar, oyundaki çağrı yeri, test komutu ve çıktısı, denenmeyen kısım. Claude ayrı olarak çağrı yerini arar, testi kendisi koşar, bilerek bozulmuş bir girdiyle testin hata verebildiğini görür ve görüntüye bakar. Sonuç panoya KABUL ya da DÜZELT olarak yazılır. Görünüşü yalnız kullanıcı onaylar.

## 7. T1 ölçümü (2026-12-27, motor dışı, klip başına 48 kare)

Komut: `python scripts/character/rig_motion.py RayTrophiStudio/assets/characters/rigs/wolf.json --out <klasör>`

| Klip | Hız | Basan ayak kayması | Zemine girme | Uzanma payı (1 = tam açık) | Sınır dışı eklem |
|---|---|---|---|---|---|
| Yürüyüş | 0.87 m/s | 0.0 mm/kare | 0 mm | 0.959 | 0 |
| Tırıs | 2.12 m/s | 0.0 mm/kare | 0 mm | 0.933 | 0 |
| Dörtnal | 4.77 m/s | 0.0 mm/kare | 0 mm | 0.964 | 0 |
| Tam hız | 8.82 m/s | 0.0 mm/kare | 0 mm | 0.948 | 0 |
| Sinsi yürüyüş | 0.33 m/s | 0.0 mm/kare | 0 mm | 0.741 | 0 |

Bilerek bozulmuş ayar (gövde 60 mm yukarı) 5,5 mm/kare kayma ve dört eklemde sınır aşımı verdi; ölçüm hatayı görüyor.

**P6 kaynak sonucu (27 Aralık):**
- Ön tarak III 87,5 mm, arka tarak III 97,1 mm, topuk kemiği 57,2 mm: [Baryshnikov 2015](http://kmkjournals.com/upload/PDF/RJT/14/ther14_1_065_083_Baryshnikov_for_Inet.pdf), kurt, çoğu Geç Pleistosen. Arka tarak + topuk yüksekliği buna göre 162 → 145 mm.
- Tırıs: Labrador 1,05 m / 0,46 s, çoban 1,21 m / 0,52 s ([JEB 250523](https://journals.biologists.com/jeb/article/228/17/jeb250523/369164/The-biomechanics-of-working-dog-locomotion-I)). Bizde 1,10 m / 0,52 s. Basma oranı köpekte ön ≈ 0,50, arka ≈ 0,45 (yalnız özetten); bizde 0,40, ön/arka ayrımı yok.
- Dörtnal ayak sırası (dönel) tazı kaynağıyla uyumlu ([Hudson 2012](https://journals.biologists.com/jeb/article/215/14/2425/10852/High-speed-galloping-in-the-cheetah-Acinonyx)). Bizim hızımız yavaş dörtnal.
- Eklem sınırları: el bileği ve topuk ikincil kaynakla doğrulandı; dirsek, omuz ve diz doğrulanmadı.
- Bulunamadı: kurdun kendi adım ölçümü, kürek ortalaması ve dönme aralığı, ayakta kalça yüksekliği. Bunlar tahmin.

Kaynağı olan diğerleri: üst kol, ön kol, uyluk, baldır ve kafatası boyu. Eğimli zemin, dönüş ve duruş geçişleri henüz yok.
