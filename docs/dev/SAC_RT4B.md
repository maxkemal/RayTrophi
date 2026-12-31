# SAÇ-RT-4B — canlı düzenleme güvenliği / TDR

31 Aralık, kullanıcı obje, groom ve eklem ekle/sil/değiştir stres testi istedi. RT4Final (b8bcd481; main RT3 ayrı) ilk gerçek testinde 17 başarılı render sonrası yeni anatomy coat+long groom ailesi eklenirken GPU device lost/TDR oldu. Kullanıcı da sürücü resetini gözledi. RT4Final ana EXE'ye alınmadı.

## İlk test ve bulgu
docs/dev/.captures/sac_rt4/edit_stress: 00–16 render PASS: ekle, transform, rename, duplicate/delete, undo/redo; generic groom ekle/resize/undo, bağlı obje sil/undo, groom remove/undo/redo. Aynı frame15 dört orijinal guide SHA object işlemlerinde eş. 17'de hair.create ile 5 groom ara durumundan 8 groom'a geçerken device fault read_invalid 0x2003d0000: GPU buffer ledger eski 4×144=576B, 5×144=720B ve yeni 8×144=1152B material SSBO'nun aynı adresi yeniden kullanması. updateHairMaterialBuffer eski tahsisi GPU işini drain etmeden destroy ediyor ve her upload'da descriptor yeniden yazıyordu. Aynı anda hair family history dört ayrı GPU yayını yapıyordu. GPU device lost sonrası recovery CPU fallback ve access violation; app exit1. Fault ve log korunuyor; tek başına başka bir sebep yok iddiası değil, iki somut risk birlikte giderildi.

Silinen generic objenin groom kaydı visible=true (kullanıcı ayarı) kaldı ve RGB görüntüde hayalet kıl görüldü: ROI renk eşiği >14 için başlangıç 5, silme sonrası 2802 piksel. Bu da düzeltildi.

Crash recovery, uygulamanın normal assets/config/autosave.rtp'ye test sahnesinin kopyasını otomatik yazdı; orijinal horse_sac1_c_gallop.rtp kaydedilmedi. Kullanıcıya bildirildi; test kurtarma dosyaları .captures/sac_rt4b/previous_test_recovery/ kopyasında. Önceki autosave üzerine geri yükleme iddiası yok. Sonraki test ayrı runtime, gerçek (junction olmayan) assets/config; kaynak asset alt dizinleri yalnız erişim için junction. Ana çalışma dizini autosave'ine tekrar yazılmadı.

## Kaynak güvenlik düzeni
- HairRtMaterialCache.h / VulkanBackend.cpp: VkDevice/actual buffer handle + byte-exact doğru yayınlanmış materyal satırları. Aynı byte'lar steady playback'te GPU upload/wait/descriptor write yapmaz. Yalnız gerçek değişiklikte önce device idle; büyümede yeni buffer tahsis et, eski buffer geçerli kalır; staging copy + transfer→RT shader-read barrier + başarılı fence; yeni descriptor'ı mutex altında yalnız büyüyünce yayınla, sonra eski buffer yok edilir. Başarısız tahsis/submit cache valid sayılmaz; boş/teardown cache release. Hair material ABI/optik değişmez.
- RtApiHair.cpp: coat + auto mane/forelock/tail tek HairGroomCreateGroupCommand transaction. Tüm groom/lighting snapshot'ları korunarak tek GPU sync, execute/undo/redo tüm aileyi atomik taşır; ara 5/6/7 groom AS/material publish yok.
- HairRenderVisibility.h: kullanıcı groom eye flag'ı değiştirilmeden parent mesh/legacy triangle görünür veya geçerli değilse renderer'dan çık. RT/raster/OptiX producer filtreli names, CPU Embree/curve üretimi aynı predicate. DeleteObjectCommand execute/undo parent visibility değişiminde bağlı groom'u markDirty, hair BVH/publish yenile; eski weak referans undo için tutulur ama hayalet kıl çizilmez. Kullanıcının groom ayarı kaybolmaz. Genel bağımsız visibility/UI yolları bu ayrı testin kapsamı değil.
- Geniş başlık/public IPC/descriptor layout/shader değişikliği yok; cloud/ReSTIR kaynakları dokunulmadı.

## Gerçek RT4BSafe doğrulama
Ayrı x64/Release/RayTrophiStudio_RT4BSafe.exe SHA DC4CC108842C26D1325306C7E18B1728333F7B8B38D3C2A0D7C2D58EB3473C7B; .captures/sac_rt4b/runtime içindeki EXE aynı SHA. 6 Studio TU hedefli compile (VulkanBackend, RtApiHair, Renderer, HairSystem, HairEmbree, SceneCommand) ve link başarılı, ana RT3 EXE SHA D4737133…EE28 aynı. Player ortak 5 TU /Zs5/5 PASS; file_growth ve IPC audit1115/49 PASS. Standart tam Studio/Player derleme iddiası yok.

scripts/test/rt_hair_rt_edit_stress_ipc.py: her checkpoint gerçek 1 spp Vulkan render, poz/guide count, GPU timestamp, pipeline ready, object flag+gerçek render RT instances/mask; silent CPU fallback kabul edilmez. 3 ayrı oturum:

| Koşu | Başarılı render | GPU prepass geçerli | Uygulama çıkışı | Not |
|---|---:|---:|---:|---|
| edit_stress | 30/30 çalıştırılan | 55/55 | 0 | test harness, olmayan rig.delete IPC komutunda durdu |
| edit_stress_retry | 30/30 çalıştırılan | 55/55 | 0 | test harness, pending timing rearm'da durdu |
| edit_tail | 15/15 | 41/41 | 0 | PASS; timing refresh + gerçek rig undo, playback edit, reopen |

75 gerçek başarılı RT render checkpoint, 151/151 GPU timestamp, üç temiz app exit0, hiçbir yeni device loss/TDR/crash kaydı veya zorla kapama yok. İlk hatalı adım 17, düzeltilmiş iki run'da aynı yeni aile yaratma/undo/redo/removal başarılı. Full fixture 6.735.480 AABB iki BLAS; yeni ailede 8 groom, 8.596.344 AABB ve 4 BLAS canlı. Farklı generic saç hedefi eklenince birleşik fallback, remove/parent delete sonrası iki BLAS geri; her testte actual logs/CSV. Tam split AS medyanları ~15.00/15.02/15.47ms BLAS +.041–.045 TLAS, RT4 ~15.22ms kazanımı stres altında korunuyor.

Görsel orphan doğrulaması ROI 62.130 pixel, renk farkı >14: ilk safe run baseline5, groom2598, delete5, undo2604; tekrar baseline2, groom2590, delete4, undo2608. Groom kaydı/eye tutulur ama render dışlanır. Dört orijinal guide hash object stage sonrası iki run'da exact.

Legal eklem/skeleton: ağırlıklı cinematic rig topology edit, mevcut rig_edit_requires_unskinned guard ile temiz reddedildi ve render devam etti; 5° head pose preview/cancel gerçek GPU still PASS. Meshless rig create, joint add, rest change, rename, delete ve her biri undo, rig-create undo ve yeniden render PASS. Live timeline playing=true frame1→8 sırasında obje oluştur/transform, generic groom oluştur/child count değiştirme/sil, bağlı objeyi sil; sonra frame9 gerçek render PASS. Project.new/reopen frame15 coat SHA exact, input asset değişmedi. API public rig.delete mevcut değil; bütün rig oluşturma undo aracılığıyla kaldırıldı.

Tamamlanan ve tekrar kullanılabilir test: normal run tüm 00–36 zinciri, --tail-only eksik kalan rig/playback/reopen alt dizisi. Timestamp pending yalnız explicit refresh/retry (işlemler tekrarlanmaz). Üç oturumun ayrıntıları .captures/sac_rt4b/{edit_stress,edit_stress_retry,edit_tail}, ilk TDR logu .captures/sac_rt4/edit_stress. Bu test paketi gelecekteki RT/CUDA/viewport optimizasyonlarında yeniden çalıştırılmalı; yalnız FPS gate kabul sayılmaz.

## Devir
Güvenlik hedefi mevcut test kapsamı PASS. Ana EXE hâlâ RT3; RT4BSafe yeni aday, önceki RT4Final kullanılmamalı (TDR repro). Kullanıcı kabulüyle safe aday ana EXE olabilir. Sonraki RT-5 aynı güvenlik setini koruyarak uzun kıl trace maliyeti ve dinamik geçmişini inceleyecek. Tüm possible hardware/edit koşullarının garantisi veya tam build PASS değildir.
