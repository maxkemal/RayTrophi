# RayTrophi Studio oyun motoru ürün araştırması

**Tarih:** 3 Aralık 2026  
**Hedef:** Tek geliştiricinin veya küçük ekibin, ağırlıklı olarak Studio arayüzüyle bir 3B oyun hazırlaması, oynatması ve Windows ile Android'e dağıtması.  
**İnceleme:** `f8dfe795` tabanındaki güncel çalışma ağacı, mevcut kabul kayıtları ve Unity, Godot, Unreal ile Android'in resmî belgeleri. Editör, runtime ve dağıtım üç bağımsız ajan tarafından tarandı. Öncelikler ve sonuçlar güncel kaynakla karşılaştırıldı.

## Yönetici özeti

Son planın teslimleri Studio'ya kullanılabilir bir oyun üretim hattı kazandırdı. Windows Build Profile, RTP'de oynanış betiği, Input Map, bağlı prefab override'ları, modül Inspector'ı, menü ve güvenli alan ile Android yayın profili bu hattın parçaları. Son renk kabulü canlı IPC'de geçti. Fast Raster kilidi kaynakta ve kaynak denetiminde hazır. Yeni ikilide açılış ve RT seçimini reddetme kabulü açık.

Asıl ürün açığı, bu parçaları **temiz bir kurulumdan başlayan, bir kullanıcının kendi içeriğiyle tamamlayıp tekrar edebildiği** üretim akışına dönüştürmek. Aynı depodan Windows ZIP veya Android imzalı paket alabilmek başlangıç için yeterli. Ürünün ilk yayın eşiği, depoyu ve derleyici kurulumunu bilmeyen bir kullanıcının oyunu başka bir makinede veya cihazda açtırabilmesi.

RayTrophi'nin öne çıkabileceği alan, simülasyon malzemeleri ve fizik etkileşimini Studio'da görsel olarak düzenleyip aynı davranışı Player'a taşıyabilmek. Flat mesh verisi, yerleşik Jolt ve ortak betik/IPC servisleri bu hattın temeli. İlk referans oyunda bir mekanik bu özgün hattı göstermeli. İkinci oyun, aynı motorun farklı bir oyun döngüsünü de taşıdığını göstermeli.

**Önerilen sonraki faz: Temiz Kurulumdan İlk Oyuna.** Tek referans oyunla Template Hub → sahne ve varlık düzenleme → Playtest → Windows ZIP → Android APK/AAB zincirini kapatın. Aynı oyunu manuel kullanıcı kabulü, IPC regresyonu ve sürüm paketleme kontrolü için kullanın. İçerikte bir başlangıç sahnesi, ikinci seviyeye geçiş, değiştirilmiş bir prefab, bir HUD, üç giriş türü ve bir ilerleme slotu olsun.

## Tamamlandığı bilinenler ve kalan kabul

Burada **canlı kabul** önceki çalıştırmada gözlenen sonucu, **kaynakta** mevcut uygulamayı, **açık** ise tamamlanmış kabul kanıtı bulunmayan ürün işini anlatır. Bu araştırmada uygulama derlenmedi veya ekran otomasyonu çalıştırılmadı.

| Alan | Bugünkü durum | Kalan kabul |
| --- | --- | --- |
| Windows yayın profili | RTP turu, **Test in Player** ve kaynak klasörü erişilemezken ZIP'ten açılan Player'da script çalışması ile ikinci sahneye geçiş canlı IPC'de geçti. | Depo bulunmayan temiz Windows'ta kurulu Studio'dan dışa aktarım ve ikinci temiz makinede ZIP açılışı. |
| Input Map ve bağlı prefab | Space olay izi ve bağlı prefab kabul kaydı var. Materyal override, Apply to Source ve Revert mevcut. | Klavye, gamepad ve gerçek dokunmanın aynı paket üzerinde tekrarı. Prefab kaynağını iki RTP arasında paylaşan iş akışı. |
| HUD ve modül Inspector'ı | Üç ekran oranı, RTP turu, duraklatma/devam ve Living Park için undo/redo IPC kaydında doğrulanmış. | Gerçek cihaz güvenli alanı ve klavye/gamepad menü odağı için manuel matris. |
| Android yayın | Yerel ortamda API 36 ve NDK r28 ile ARM64 APK ve AAB tek Gradle işinde üretildi. Test imzaları ve 16 KiB hizalaması doğrulandı. | Kurulu Studio'da temiz makine yolu, gerçek Android cihaz çalışması ve üretim anahtarıyla Play internal test. |
| Player görüntüleme | EV, doygunluk, gamma, üç pozlama modu ve RTP’ye dönüş canlı IPC'de geçti. | Fast Raster kilidinin yeni Release x64 Player'da açılış, eski tercih göçü ve reddedilen RT istekleriyle kabulü. |

[Çalışma zamanı planı ve kabul kayıtları](GAME_RUNTIME_ROADMAP.md), [paketleme ve Android kabulü](PLAYER_PACKAGING.md), [güncel koordinasyon kaydı](AJAN_KOORDINASYON.md).

### Eski denetimden taşınmaması gereken açıklar

- Studio'da **Add Component** yüzeyi, kayıtlı Input Map ve bağlı prefab materyal override'ları artık var. Eksiği keşfedilebilirlik, kapsam ve çapraz sahne üretiminde aramak gerekir. [EntityInspectorPanel.cpp](../../RayTrophiStudio/source/src/UI/EntityInspectorPanel.cpp#L1445), [InputMapPanel.cpp](../../RayTrophiStudio/source/src/UI/InputMapPanel.cpp#L213), [LinkedPrefab.cpp](../../RayTrophiStudio/source/src/Prefab/LinkedPrefab.cpp#L638).
- Çalışma zamanı sahne geçişi ve oyun ilerleme slotları var. Slotların mevcut sözleşmesi sahne yolu ile persistent Blackboard verisi. Studio sahne geçişini editörde ertelenmiş olarak raporluyor. Kaydet/Devam akışını kullanıcı düzeyinde tamamlamak ve gerçek paketle doğrulamak ayrı iş. [GameFlow.cpp](../../RayTrophiStudio/source/src/Game/GameFlow.cpp#L295), [GameFlow.cpp](../../RayTrophiStudio/source/src/Game/GameFlow.cpp#L381).
- Navigasyon için grid bake ve rota sorgusu var. Daha güçlü NPC üretim yolu, hareketli engel sonrası yeniden rota, merdiven ve katlar gibi kapsamlar için ayrı kabul tanımlanmalı. [GameNavigation.cpp](../../RayTrophiStudio/source/src/Game/GameNavigation.cpp#L92), [GameNavigation.cpp](../../RayTrophiStudio/source/src/Game/GameNavigation.cpp#L401).

## Endüstri karşılaştırması

| Referans | RayTrophi açısından işlevsel ölçüt |
| --- | --- |
| Unity Build Profiles | Platform ve sürüm profili düzenleyiciden yönetilir. RayTrophi'deki iki ayrı profili ortak yayın girişinde görünür kılmak yeterli ilk adım. [Unity belgesi](https://docs.unity.com/en-us/engine/6000.0/manual/building-and-publishing/build-settings/build-profiles) |
| Unity prefab override ve Godot import | Kaynak ile örnek ilişkisini koruyan alan bazlı düzenlemeler ve tekrarlanabilir yeniden içe aktarım. RayTrophi önce varlık kimliği ve sahneler arası bağı çözmeli. [Unity prefab](https://docs.unity.com/en-us/engine/6000.0/manual/working-with-gameobjects/prefabs/override/prefab-instance-overrides), [Godot import](https://docs.godotengine.org/en/stable/tutorials/assets_pipeline/import_process.html) |
| Godot export template | Motorun çalışma zamanı ikilisi sürümlü bir dışa aktarma şablonu olarak kurulabilir. Android SDK kurulumu, motor kaynağı derleme yolundan ayrıdır. [Godot export](https://docs.godotengine.org/en/stable/tutorials/export/exporting_projects.html), [Godot Android](https://docs.godotengine.org/en/stable/tutorials/export/exporting_for_android.html) |
| Unreal paketleme | Build, cook, stage, package, deploy ve run aşamaları tanımlı. Aynı aşamalar arayüzde ve otomasyonda görünür. [Epic paketleme belgesi](https://dev.epicgames.com/documentation/en-us/unreal-engine/packaging-your-project) |
| Godot debugger | Hata, kaynak satırı, stack ve çalıştırma kontrolü aynı yüzeyde. RayTrophi'nin olay ve GPU telemetrisinin üstüne kişiye bir sonraki düzeltme adımını gösteren katman gerekir. [Godot Debugger](https://docs.godotengine.org/en/stable/tutorials/scripting/debug/debugger_panel.html) |
| Android 16 KiB | APK ZIP ve ELF hizalaması ile gerçek 16 KiB ortamında çalıştırma farklı kabul adımları. [Android Developers](https://developer.android.com/guide/practices/page-sizes) |

Karşılaştırma hedefi küçük ekip için güvenilir bir 3B üretim döngüsü. Ağ, konsol, eklenti mağazası, açık dünya akışı ve ayrı bir 2B araç ailesi sonraki ürün kararlarıdır.

## Kaynak denetiminden çıkan işler

### P0. Kurulan Studio'nun oyunu bağımsız yayımlaması

**Bulgu.** İki yayın yolu da Studio'nun çalışma dizininden yukarı doğru depo betiği arıyor. Windows mevcut `x64/Release` çıktısını alıyor. Android yayın yolu Player kaynaklarını, SDL kaynaklarını, Gradle/CMake/NDK'yı ve shader girdilerini yerelde derliyor. Kurulum kılavuzundaki araç listesi eksikliği giderilmiş. İncelenen ağaçta Studio için bu bağımlılık zincirini kuran sürümlü bir dağıtım/kurulum tanımı bulunamadı. Windows paketleyicide DLL tespiti, shader envanteri, sahne ön kontrolü, manifest ve aşamalı yayına alma zaten var. [Ortak betik keşfi](../../RayTrophiStudio/source/src/Api/RtApiGame.cpp#L1536), [Android yayın çağrısı](../../RayTrophiStudio/source/src/Api/RtApiAndroidRelease.cpp#L233), [Windows paketleme](../../scripts/package_player.ps1#L301), [Android derleme girişi](../../scripts/Build-PlayerApk.ps1#L201).

**Karar.** Sürümü Studio sürümüyle eşleşen bir Windows Player şablonu ve isteğe bağlı Android dışa aktarma bileşeni çıkarın. Hazır Player ikilisi ve shader seti standart Windows dışa aktarımının girdileri olsun. Android'in ilk sürümünde paketlemeyi desteklenen SDK'lar ve önceden hazırlanan Player şablonuyla sınırlandırın. Motoru veya özel native modülü yeniden derleme, geliştirici akışı olarak kalsın. Studio'da ortak **Yayınla** girişi mevcut profillere bağlansın. Hazır, eksik, sürüm uyuşmazlığı ve imza durumunu ayrı gösterip eksik aracı tanımladığı yerde çözüm sunsun. SDK kurulumuna başlamadan önce gerekli sürümler ve gereken disk alanı gösterilsin.

**Kabul.** Depo, Visual Studio ve kişisel `E:/` yolları bulunmayan temiz Windows'ta Studio ile örnek oyun açılır, Windows ZIP oluşturulur ve başka bir makinede açılır. Android bileşeni seçilince desteklenen SDK paketi tanınır. Standart içerik değişikliğinde Player native kodu yeniden derlenmeden APK/AAB çıkar. İmzalı APK gerçek ARM64 cihazda açılır. AAB bir test kanalından kurulur. Paket kimliği, sürüm, ikon, ABI, lisans dosyaları ve üretim imzası kaydedilir. [Android Gradle profili](../../android/app/build.gradle#L15), [platform 16 KiB kabulü](https://developer.android.com/guide/practices/page-sizes).

### P0. Oyun kimliği, ilerleme ve güncelleme

**Bulgu.** `gameIdentity()` aktif RTP'nin dosya adından türetiliyor. Slot klasörü buna bağlı. Kaydedilen belge de aktif sahnenin tam yolunu alıyor. Kaynak düzeyinde iki risk var. Farklı adlı sahneler aynı oyunda farklı slot dizinlerine düşebilir. Aynı dosya adını kullanan ayrı oyunlar aynı kullanıcı dizininde çakışabilir. Başka bir kurulum konumuna geçildiğinde eski mutlak sahne yolu da geçersiz kalabilir. Ayrıca mevcut kaydın üstüne yazılamadığında eski dosyayı silip yeniden adlandırmayı deneyen fallback var. İkinci adım başarısız olursa eski kayıt kaybedilebilir. Bu sonuçlar kaynak incelemesinden geliyor. Bu araştırmada cihaz üzerinde yeniden üretilmedi. [Kimlik ve slot dizini](../../RayTrophiStudio/source/src/Game/GameFlow.cpp#L64), [kayıt ve yayınlama](../../RayTrophiStudio/source/src/Game/GameFlow.cpp#L381), [yükleme ve sahne seçimi](../../RayTrophiStudio/source/src/Game/GameFlow.cpp#L485).

**Karar.** RTP başına mevcut sahne verisini koruyup proje düzeyinde sabit bir oyun kimliği ve sahne ID listesi ekleyin. Profil, açılış sahnesi, giriş varsayılanları, ortak varlık kökü ve paket manifesti bu kimliği paylaşsın. İlerleme slotu portable sahne ID'si ve şema sürümü kullansın. Önceki sürümden aktarımı ve hatalı yeni kayıtta önceki sağlam kaydı korumayı tek servis üstlensin.

**Kabul.** İkinci seviyede kaydet, uygulamayı ilk sahneyle yeniden aç, **Devam Et** ile ikinci seviyeye dön. Oyunu başka klasöre taşı veya aynı paket kimliğiyle yeni sürüm kur, slot açılabilsin. Aynı adlı RTP kullanan iki oyun birbirinin slotunu görmesin. Yarım yazma ve bozuk slot testleri önceki sağlam kaydı korusun. Studio test slotları yayınlanan oyunun kullanıcı kayıtlarından ayrılmış olsun.

### P0. Aynı içeriğin Studio, Windows ve Android'de güvenilir kabulü

**Bulgu.** Studio Playtest ve Player ortak oyun servislerini kullanıyor. Kareye girişleri ayrı ve Studio sahne geçişini gerçek yüklemeye çevirmiyor. Playtest snapshot/restore var, geniş durum kümesini kapsıyor. Platformlar arası tutarlılık için gerçek geçişi Windows ve Android paketiyle ayrıca ölçmek gerekiyor. Mevcut geniş IPC test araçları iyi başlangıç. Bazı kabul sahneleri yerel ve git tarafından dışlanmış. İncelenen depoda uçtan uca yayın kabulünü çalıştıran sürüm iş akışı bulunamadı. [Studio kare girişi](../../RayTrophiStudio/source/src/Core/Main.cpp#L4138), [Player kare girişi](../../RayTrophiStudio/source/src/Core/RuntimeSceneViewer.cpp#L558), [Playtest snapshot](../../RayTrophiStudio/source/src/Game/PlaytestSnapshot.cpp#L93), [paket denetleyicisi](../../scripts/test/check_player_package.py), [yerel kabul sahneleri](GAME_RUNTIME_ROADMAP.md#canlı-kabul-ve-devir-kaydı).

**Karar.** Küçük, lisansı net referans oyunu sürümlü bir test girdisi olarak ekleyin. Önce davranış sözleşmesini dondurun. Giriş→olay→kural sırası, adı konmuş RNG tohumları, Playtest Stop geri yükleme kapsamı, sahne yükleme sonucu ve paket içerik listesi gözlemlensin. Fark görülen yerde ortak servisleri birleştirin. Mevcut render ve UI ana döngülerini büyük bir bütün olarak taşımak ilk iş olmasın.

**Kabul.** Aynı fixture'ın deterministik bölümünde aynı eylem dizisi Studio ve Player'da beklenen oyun sonuçlarını verir. Windows/Android paketi kaynak proje kapalı ve kaynak varlık klasörüne erişim olmadan iki sahneyi açar. Bir script hatası ve bir eksik varlık kontrollü olarak sınanır. Sürüm kaydı kaynak revizyonu, paket hash'i, Playtest/IPC sonucu ve cihaz matrisini taşır. Fizik karşılaştırması için gerektiğinde tolerans tanımlanır.

**Test ve teslim profili.** Player bugün başlangıçta IPC hizmetini açıyor. IPC ve teşhis yetenekleri test profilinde açık ve keşfedilebilir kalsın. Standart dağıtım profili, yerel geliştirici hizmetini varsayılan olarak kapalı başlatsın. Kabulde iki profilin aynı oyunu açtığı, IPC'nin yalnızca test profiliyle devreye girdiği ve paket dosyalarının yerel test ayarlarını taşımadığı doğrulansın. [IPC başlangıcı](../../RayTrophiStudio/source/src/Core/PlayerMain.cpp#L1046), [Player IPC politikası](../../RayTrophiStudio/source/src/Api/RtPlayerIpcPolicy.h), [ZIP yayınlama](../../scripts/package_player.ps1#L585).

### P1. İlk on dakika, Inspector ve içerik yönetimi

**Bulgu.** Template Hub; yeni proje, açma, son kullanılanlar ve kurtarma yüzeylerine sahip. Mevcut dört paket Empty, General Scene, Gas Smoke ve Fluid Studio. Registry, `guidance.path` ve ilk açılış alanını okuyor. İncelenen kaynakta bu alanları kullanıp editörde kılavuzu gösteren tüketici bulunamadı. Outliner, World/GameMode düğümleri ve bileşen ekleme Inspector'ı mevcut. Asset Browser önizleme, filtre ve sürükle/bırak yapıyor. Linked Prefabs paneli örnek üyelerini, materyal ve transform override kapsamını, Apply/Revert/Unlink işlemlerini zaten gösteriyor. [Template Hub](../../RayTrophiStudio/source/src/UI/TemplateHubUI.cpp#L193), [şablon paketleri](../../RayTrophiStudio/assets/templates), [guidance okuma](../../RayTrophiStudio/source/src/Template/TemplateRegistry.cpp#L424), [Outliner](../../RayTrophiStudio/source/src/UI/OutlinerPanel.cpp#L849), [bağlı prefab paneli](../../RayTrophiStudio/source/src/UI/LinkedPrefabPanel.cpp#L236), [varlık kayıt sistemi](../../RayTrophiStudio/source/src/Scene/AssetRegistry.cpp#L258).

**Karar.** İlk fazdaki referans oyunu Hub'da bir **Başlangıç** şablonu ve aynı mekanikler için kısa bir **Öğren** akışı olarak sunun. İkinci şablon, farklı mekanikle motorun tek demoya bağlı olmadığını test etsin. Mevcut bağlamsal dock'ları koruyun. Inspector'da bileşen eklemeyi, ilgili varlığa gitmeyi, eksik referansı çözmeyi ve oyun ayarları ile yayın akışını birbirine bağlayın. Asset Browser'a proje kapsamı, sabit varlık kimliği, import ayarları, yeniden içe aktarma ve bağımlılık görünümü ekleyin. Bağlı prefab için mevcut override'ları koruyup sahneler arası kaynak varlığı, kaynak düzenleme ve gerektiğinde component/child override ekleyin. İç içe prefab ve varyantlar bunların ardından gelir.

**Kabul.** Yeni kullanıcı haricî editör veya betik açmadan şablon oluşturur. Bir modeli içe aktarır, onu iki sahnede prefab olarak kullanır ve bir örneğe materyal override yazar. Kaynak yeniden içe aktarıldığında linkler ve override korunur. Varlık taşınınca başvurular çözülür, eksilince editör sorunu işaretler. Tüm değişiklikler kaydet–aç ve uygun undo/redo sınırından geçer. Dar/geniş düzen, ölçek ve klavye/pointer ayrı sınanır. [Template Hub ürün yönü](TEMPLATE_HUB_UX_ROADMAP.md).

### P1. Oyun arayüzü, giriş ve hata ayıklama

**Bulgu.** HUDCanvas, oyuncu menüsü, güvenli alan ve olay izleme mevcut. Oynanış betiğinde iş ve çağrı sınırları, `on_tick`/`on_event` ve temel değer tipleri var. Gömülü Studio Python'u ile paketlenen oynanış dili farklı ömürlere sahip. Live Sim Debugger olayları, Blackboard'u ve render bütçelerini sunuyor. İncelenen oynanış betiği yolunda kaynak satırına gitme, breakpoint, adımlama ve güvenli hot reload iş akışı bulunamadı. [Oynanış betiği](../../RayTrophiStudio/source/src/Game/GameScript.cpp#L17), [RTP betiği](../../RayTrophiStudio/source/src/Game/GameDesign.cpp#L537), [Canlı Debugger](../../RayTrophiStudio/source/src/UI/LiveSimDebuggerUI.cpp#L169).

**Karar.** Oyun şablonuna ana menü, duraklat, ayar ve Devam Et akışını tamamlayan hazır UI koyun. Giriş yakalama, çakışma, varsayılana dönme, cihaz değişimi ve kullanıcıya özel yeniden atamayı projedeki aksiyon tanımından ayırın. Oynanış betiğinde önce hatadan ilgili kaynak satırına geçişi ve son çalışan sürümü koruyan yeniden yüklemeyi ekleyin. Sonra olay→kural→bileşen izini frame zaman çizelgesine bağlayın. Uzaktan ürün telemetrisi öncesi kullanıcı kontrollü, sürüm ve cihaz bilgili yerel destek paketi yeterli ilk adım.

**Kabul.** Gamepad ile menü odağı kaybolmadan gezinilir, telefon ekran kenarı düğmeleri örtmez, çevrimdışı kontrol ayarı yeniden açıldığında korunur. Bilerek eklenen script hatası kaynak satırında görüntülenir. Geçersiz düzenleme sırasında çalışan oturum korunur. Destek paketi kaynak proje veya imza bilgisi istemeden build kimliğini, logu ve uygun crash dosyalarını taşır. [Windows yerel crash yakalama](../../RayTrophiStudio/source/src/Core/FatalSignalTrace.cpp#L20).

### P2. Üretim ölçeği, NPC ve genişleme

- **İçerik hazırlama ve bütçe.** Android'de platforma özel shader/asset staging ve doku küçültme var. Genel bağımlılık grafiği ve hedef bazlı artımlı cook ölçülmeli. Varlık türüne göre sıkıştırma, sahne yükleme belleği, paket boyutu ve mobil kare zamanı için ürün bütçesi belirleyin. Aynı girdide üretilen içerik manifesti tutarlı olmalı. Büyük bir harita açılışı sırasında p95 süre ve RAM/VRAM ölçülmeden sayı hedefi verilmemeli. [Android içerik aşaması](../../scripts/Build-PlayerApk.ps1#L205), [Android varlık staging](../../scripts/stage_player_android_assets.py).
- **Fizik, NPC ve animasyon.** Jolt CharacterVirtual, overlap, eklemler, fizik olayı ve animasyon parametresi/tetikleyici servisleri mevcut. Önce referans oyunla bunları editör–Player hattında kullanın. Basamak ve eğim, hareketli engel, hiyerarşik rota, animasyon olayı ve oyun durumu geçişi için ölçülebilir fixture ekleyin. Daha genel navmesh ve çok ajanlı kaçınma ihtiyacını ikinci oyunun gereksinimiyle sıralayın. [Jolt CharacterVirtual](../../RayTrophiStudio/source/src/Physics/Jolt/JoltWorld.cpp#L1529), [fizik API'si](../../RayTrophiStudio/source/src/Api/RtApiPhysicsRuntime.cpp#L400), [fizik olay köprüsü](../../RayTrophiStudio/source/src/Game/GameRuntime.cpp#L118), [animasyon kural eylemleri](../../RayTrophiStudio/source/src/Game/GameCoreActionsWorld.cpp#L224).
- **Modül sözleşmesi ve uyumluluk.** Registry omurgası mevcut. Genel Player operatöründe kalan Paint dalları, dağıtımda oyun modülünün kendi katkı noktalarına taşınmalı. İkinci oyun, motor çekirdeğine yeni bir oyun adı veya davranış sabiti eklemeden yapılabilmeli. Üçüncü taraf native eklenti ABI'si ve ağ/çok oyunculu ancak desteklenen ürün kapsamı kararlaştırıldığında ele alınmalı. [Modül bileşimi](../../RayTrophiStudio/source/src/Core/AppGameModules.cpp), [operatörde kalan oyun dalı](../../RayTrophiStudio/source/src/Core/PlayerOperator.cpp#L1343), [modül sınırı](GAME_MODULE_BOUNDARY.md).

## Uygulama sırası ve çıkış kapıları

| Sıra | Birlikte teslim edilecekler | Fazı kapatan sonuç |
| --- | --- | --- |
| 0 | Son P0/P1 kabul kaydını dondur, Fast Raster IPC'yi yeni ikilide çalıştır, referans fixture kaynağını belirle. | Her satır kaynakta var, statik denetlendi, canlı geçti veya açık durumlarından biriyle izlenir. |
| 1 | Mini oyun şablonu, proje kimliği, sahne listesi, Devam Et, mevcut Windows profilini kurulumdan çalıştıran Player şablonu. | Kullanıcı iki sahne ve slot içeren bir Windows ZIP'i temiz makinede üretip başkasına oynatır. |
| 2 | Android export bileşeni, aynı fixture ile imza ve API/ABI kabulü, cihaz matrisi, yayın logu ve destek paketi. | Aynı oyunun APK'sı gerçek ARM64 cihazda oynanır. AAB yetkili internal test kanalına kabul edilir. |
| 3 | Proje kapsamlı varlık bağı, reimport, prefab kaynak düzenleme, onboarding, script ve giriş hata ayıklama. | İkinci oyun aynı Studio sürümünde çekirdeğe oyun özelinde değişiklik yapmadan hazırlanır. Eski proje ve slot yeni sürümde açılır. |

Faz 1'in şablon ve dağıtım kolları paralel ilerleyebilir. Oyun kimliği, sahne ID'si ve yayımlanan manifest bu iki kolun ortak sözleşmesi. UI, betik ve IPC mevcut kurala göre aynı servisleri çağırmalı. Derleme partileri bu sözleşmeye göre gruplanmalı. İçerik-only değişiklikler için tekrar paketleme süresi ile ilk temiz kurulum süresi ayrı ölçülmeli.

## Son inceleme

Üç ajan notundaki iddialar birleştirilmeden önce kontrol edildi. Eski denetimden taşınan “fizik köprüsü, CharacterVirtual ve ilerleme yok” iddiaları ile yalnızca Blueprint paneline bakarak çıkarılan “prefab override UI yok” iddiası güncel kaynağa göre elendi. Bir özelliğin API'sinin bulunması, cihaz veya manuel UX kabulü olarak işaretlenmedi.

Bu incelemede IPC descriptor güncellik denetimi 843 metotla ve Template Hub proje açma sözleşmesi statik testi geçti. Bunlar dağıtım veya canlı çalışma kanıtı olarak kullanılmadı. Önceki canlı kabul kayıtları tabloda ayrı tutuldu. Depo dışında işletiliyor olabilecek CI, installer veya yayın sistemleri bu denetime dahil değil.
