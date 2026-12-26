# Player paketleme — tek ortak çıktı

## Oyun dil dosyaları

Studio, oyun tasarımı içeren bir RTP kaydı başarıyla tamamlandığında RTP'nin
yanındaki `assets/i18n` klasörüne eksik katalogları ekler. Farklı Kaydet
önce kaynak projenin çevirilerini kullanır. Var olan dosyalar korunur.
Otomatik kurtarma kopyaları bu klasörü oluşturmaz.

Profil kökündeki dil klasörü önceliklidir. Yoksa ilk sahnenin klasörüne,
o da yoksa Studio kataloglarına başvurulur. Her paket tek bir dil kümesi
kullanır. Genel örnek dağıtımı Studio kataloglarını kullanır. Android
aynı paketin `assets/i18n` içeriğini alır. Yeni dil eklerken `locales.json`
kaydını ve ilgili JSON dosyasını birlikte güncelleyin. Paketleme eksik
katalogları bildirir. İngilizce yedek dil olarak gereklidir.

## Studio'dan Android yayın profili

**Game Editors → Map & NPC AI → Android Release** sekmesinden oyun adını,
paket kimliğini, sürüm kodunu ve görünen sürümü girin. APK, AAB ya da ikisini
ve hedef mimariyi seçin. İki mimari seçildiğinde APK iki ABI'yi içerir ve AAB
tek paket olarak üretilir. Sahne yolları kayıtlı projenin dizinine göre
görelidir. İlk sıra açılış sahnesidir. **Apply Profile** tek undo adımıdır.
**Save Project** profili `game_design.android_release_profile` alanına
kaydeder.

Keystore yolunu ve anahtar takma adını profilde belirtin. Studio'yu
`RT_ANDROID_STORE_PASSWORD` ortam değişkeni tanımlanmış bir süreçten açın.
Anahtarın ayrı parolası varsa `RT_ANDROID_KEY_PASSWORD` kullanın.
Parolalar RTP'ye, IPC isteğine veya Gradle komut satırına yazılmaz.
Android'e hazırlanan RTP kopyasından yayın profili çıkarılır.

**Preflight** araçları, anahtara erişimi, sahne parçalarını ve profil içindeki
sahne geçişlerini kontrol eder. **Build Signed Release** arka planda aynı
kontrolleri çalıştırır, profildeki içerikleri hazırlar, Gradle ile imzalar ve
çıktıları imza doğrulamasından sonra `dist/android/` altına koyar. Uygulama
kimliği ve sürüm, başlatıcı uygulama etiketiyle birlikte Gradle'a aktarılır.
Android'e ait geçici içerik ayrı dizinde hazırlanır. İşin durumu, çıktı
yolları ve log'u aynı kartta görünür.

Yayın yolu için JDK 17, Android SDK API 36, NDK `28.2.13676358`,
CMake `3.22.1` ve Android SDK Build Tools gerekir. Makineye özgü SDK
ve SDL yollarını Studio'nun başlangıç ortamında `JAVA_HOME`,
`ANDROID_SDK_ROOT`, `RT_ANDROID_SDL2_DIR` ve
`RT_ANDROID_SDL2_IMAGE_DIR` ile ayarlayabilirsiniz. Android içerik aşaması
Release shader setini kullanır. Google Play'in API 36 hedefi yapılandırıldı.
Fiziksel cihaz, 16 KiB ELF uyumu ve Play Console kabulü ilk gerçek çıktıyla
doğrulanır. [Google Play hedef API gereksinimi](https://support.google.com/googleplay/android-developer/answer/11926878)
[Android 16 KiB uyumluluğu](https://developer.android.com/guide/practices/page-sizes)

### Yeni Studio kurulumu için desteklenen yol

Windows Studio kurulumuna Android araç zinciri ayrı eklenir. APK/AAB üretmek için
JDK 17, Android SDK Platform 36, Build Tools `35.0.0` (`apksigner` dahil),
NDK `28.2.13676358`, CMake `3.22.1` ve SDL2 2.30.x ile SDL2_image kaynak
ağaçları gerekir. Android SDK Platform-Tools, fiziksel cihaz veya emülatör
üzerinde `adb` ile kurulum ve test için kullanılır.

Android Studio'nun SDK Manager'ında **Show Package Details** ile sabit NDK ve
CMake sürümlerini seçin. Android SDK Command-Line Tools kullanıyorsanız aynı
kurulum şu komutla yapılabilir.

```powershell
sdkmanager --install "platforms;android-36" "build-tools;35.0.0" "ndk;28.2.13676358" "cmake;3.22.1"
sdkmanager --licenses
```

JDK 17 yolunu seçin. Ardından Studio
başlatılmadan önce `JAVA_HOME`, `ANDROID_SDK_ROOT`, `RT_ANDROID_SDL2_DIR` ve
`RT_ANDROID_SDL2_IMAGE_DIR` değişkenlerini aynı Windows sürecinde tanımlayın.
`Build Signed Release` başlamadan önce bu yolları, API 36'yı, NDK sürümünü ve
CMake'i doğrular. [Android Studio kurulumu](https://developer.android.com/studio/install)
ve [SDK Manager / sdkmanager](https://developer.android.com/tools/sdkmanager)
resmi kurulum başvurularıdır.

Bu kurulumun desteklenen ilk turu: geçerli bir release keystore ve süreç ortamında
`RT_ANDROID_STORE_PASSWORD` (gerekirse `RT_ANDROID_KEY_PASSWORD`) ayarlayın;
Studio'da Android Release profilini doldurun; önce **Preflight**, sonra **Build
Signed Release** çalıştırın. Ortamı olmayan yeni kullanıcı, Studio'yu açmadan önce
aynı değişkenleri ayarlayan bir PowerShell kısayolu/terminal kullanmalıdır.

### Standalone sınırları

Bugünkü yayın yolu yazılabilir bir kaynak çalışma alanından çalışır. Studio'yu çalışma alanı
kökünü çalışma dizini olarak kullanarak başlatın. Yayın işlemi çalışma dizininden
yukarı doğru `scripts/Build-PlayerApk.ps1` dosyasını arar. Aynı çalışma alanı
Gradle wrapper'ı, Android Player C++ kaynaklarını ve derlenmiş Release shader
girdilerini içermelidir. Derleme ayrıca `PATH` üzerindeki Python'u, sahne
assetlerine göre Pillow ve OpenCV'yi, shader üretimi için
`VULKAN_SDK/Bin/glslc.exe` aracını kullanır. İlk Gradle çalıştırması dağıtımı
ve bağımlılıkları indirebilir.

Başka bir makinede üretilmiş imzalı APK cihazın üzerinden de kurulabilir.
`adb install` üzerinden test için yalnızca Platform-Tools gerekir.

Yerel test lane'i yayın lane'inden ayrıdır: `android/README.md` içindeki debug/test
akışı API 34 ve NDK `27.3.13750724` kullanır; Studio Android Release profili için
API 36 ve NDK `28.2.13676358` zorunludur. Bu iki SDK kurulumunu birbirinin yerine
koymayın.

Python `rt.game.android_release(operation, config)` ve IPC
`game.android_release` aynı işlemleri kullanır. `configure` ve `validate`,
`config.profile` içinde `title`, `application_id`, `version_code`,
`version_name`, `format`, `abi`, `keystore`, `alias`, `scenes` ve
`max_texture` alır. `status` iş ve imzalama ortamı durumunu okur.
`preflight` ve `build` için önce RTP'yi kaydedin.

Windows Studio artımlı derlemesinden sonra açık bir yalıtılmış Studio'da
`python -B scripts/test/rt_android_release_profile_ipc.py --exercise-disposable`
profil doğrulamasını, undo/redo'yu ve RTP kalıcılığını sınar. Ardından geçerli
yayın anahtarıyla önce Preflight, sonra Build Signed Release çalıştırılır.
APK fiziksel ARM64 cihazda kurulur, ilk sahne ve en az bir sahne geçişi
doğrulanır. AAB imzası ve içindeki ABI'ler denetlenir.

**2026-12-03 kabulü.** Release x64 Studio'da profil doğrulama, undo/redo
ve RTP kaydet–aç IPC'den geçti. Yerel SDK'ya API 36 ve NDK
`28.2.13676358` kuruldu. İki kaydedilmiş RTP, göreli sahne geçişi ve
geçici PKCS#12 imza anahtarıyla `format=both` ön kontrolü geçti.
Üretim anahtarıyla imzalı çıktı ve fiziksel cihaz kabulü açık.

Aynı gün ARM64 APK ve AAB, geçici test anahtarı ve Gizli Renkler sahnesiyle
tek Gradle yayın işinde üretildi. APK'nın hedefi API 36. İki imza, APK ZIP
hizalaması ve iki paketteki ortak ARM64 ELF dosyalarının 16 KiB hizalaması
doğrulandı.

## Studio'dan iki sahneli Windows oyunu

Game Editors → Map & NPC AI → Build Game içindeki Windows Build Profile kartında
başlığı, sürümü ve sahneleri ayarlayın. İlk listedeki sahne Player'da doğrudan
açılır. Diğer sahneler F6 kütüphanesinden de açılabilir. Profilin sahibi olan
RTP'yi proje klasörüne, diğer RTP'leri aynı klasöre veya alt klasörlere kaydedin.
Örneğin `start.rtp` ile `levels/second.rtp` listelendiğinde, ilk sahnedeki
`scene.load` aksiyonunda `levels/second.rtp` kullanın. Paket bu düzeni korur.
Ön kontrol, mutlak yolu ve profilde bulunmayan Rules v2 geçiş hedefini reddeder.

Apply Profile ile düzenlemeyi uygulayın ve Save Project ile RTP'ye yazın.
Profil düzenlemesi Studio undo/redo geçmişine girer. Test in Player, Windows
Release Player'ı ayrı bir süreçte kaydedilmiş açılış sahnesiyle çalıştırır.
Bu testte kaynak RTP'ler kullanılır. Build ZIP mevcut Release Player'ı ve
profil sahnelerini `dist/RayTrophiPlayer` ve `dist/RayTrophiPlayer.zip` olarak
paketler. İş arka planda çalışır. Durum ve hata ayrıntısı aynı kartta görünür.
Eski profili olmayan paketler kütüphane ekranıyla açılmaya devam eder.

Gameplay Script sekmesinde Apply Script ve proje kaydı, Lua-tarzı kaynak ve
etkinlik durumunu ilgili sahnenin RTP dosyasına yazar. Player her sahne açılışında
o sahnenin script'ini yükler. Düzenleme Studio'da undo/redo geçmişindedir.
Script kaynak sınırı 64 KiB. Dünyayı değiştiren çağrıları `on_tick` veya
`on_event` içinde yapın. Kaydedilmiş bir script'i denemek için Test in Player
kullanın. Geçici `game.script run` girdileri RTP'ye yazılmaz.

Python `rt.game.build_package(config)` ve IPC `game.build_package` aynı
işlemleri destekler. `configure` için
`config = {"operation":"configure","profile":{"title":"My Game","version":"1.0.0","scenes":["start.rtp","levels/second.rtp"]}}`
gönderin. Ardından projeyi kaydedin. `preflight` ve `build` işleri için
`status` ile `succeeded` veya `failed` durumunu bekleyin.
`{"operation":"build","zip":true}` ZIP üretir. `test` başlatılan Player'ın
süreç kimliğini döndürür.

Windows kabul testi, ayrı bir Studio test oturumu açıkken terminalden çalışır.

```powershell
python -B scripts/test/rt_windows_build_profile_ipc.py --zip
```

Test geçici RTP'ler üretir. ZIP doğrulaması, kaynak klasör kapalıyken arşivden
açılan Player'ın açılış script'ini çalıştırmasını ve ikinci RTP'ye geçmesini
kontrol eder.

Tek paketleme betiği açık motor ile yerel oyun dağıtımını ayrı hedeflere
yazar. Ajanlar paketleme öncesinde `AJAN_KOORDINASYON.md` §1'e çalışma
satırı ekler.

```powershell
./scripts/package_player.ps1 -Zip
./scripts/package_player.ps1 -Local -Zip
```

Açık paket `dist/RayTrophiPlayerPublic/` ve
`dist/RayTrophiPlayerPublic.zip` yollarına yazılır. Nötr örnek sahne bir
küp, zemin, kamera ve ışıktan oluşur. Betik özel oyun modülü kaynakları
olmayan ağaçta üretilen x64 Release ikilisini PE export üzerinden kontrol eder.
Açık ikili başka bir çalışma ağacında derlendiyse `-ReleaseDir` ile o ağacın
`x64/Release` klasörünü gösterin. Kamera arayüzü motorun parçasıdır.
Kamera düğümü, Python köprüsü ve modeller ayrı yerel dağıtımlarda kalır.

Yerel paket `dist/RayTrophiPlayer/` ve `dist/RayTrophiPlayer.zip` yollarını
kullanır. `-Local` tek başına Gizli Resimler ve Balon Bahçesi sahnelerini,
sahne seslerini ve taşınabilir kamera köprüsünü paketler. Başka bir oyun için `-Local -Scenes`
kullanın. Studio'nun oyun paketleme profilleri de yerel yolu kullanır.
`-NoSceneAudio` ve `-NoPerception` yerel paket için eksiltilmiş çıktılar sağlar.

Betik C++ build çalıştırmaz. Kullanıcının derlediği `x64/Release` çıktısını alır.
Yük önce ayrı geçici klasörde hazırlanır; model/native import kontrolü ve
sahne JSON'undaki tüm ses başvurularının varlık/SHA-256 kontrolleri geçmeden
aktif pakete kopyalanmaz. `package_manifest.json` içerik seçeneklerini ve ses
dosyalarının hash listesini taşır. Eksik ya da sahne dışına çıkan ses yolu hata
verir; sessizce eksik sesli paket başarılı sayılmaz.

Aktif klasördeki `ipc_tokens.json`, `imgui.ini` ve loglar korunur. Zip yalnız
hazırlanan dağıtım yükünden üretilir; bu yerel çalışma dosyaları zip'e girmez.
Varsayılan yenileme aynı klasöre yayın yapar; elle dosya/DLL/model toplamayın.
Paketleme başarısız olursa kalan `.staging-*` klasörü aktif dağıtım değildir.

2026-11-18 birleştirmesi: iki sahnede toplam **10 ses başvurusu** kaynakla hash
eşitliğiyle doğrulandı; algı runtime'ı da ana pakete dahil edildi. Ses çalma için
bu tur Player başlatılmadı; dosya/bütünlük kabulü yapıldı. Önceki MP4/depth canlı
kabulü `PLAYER_DEPTH_PACKAGE_ACCEPTANCE_2026_11_18.md` içindedir.


## Gizli Renkler tek sahne dağıtımı — 2026-11-20

Varsayılan `-Scenes` yalnız pastel-paint-workshop/workshop.rtp; başlık Gizli
Renkler. Başka sahneler kaynak depoda kalır. Yayında doğrulanmış üretilmiş
`dist/RayTrophiPlayer/scenes` ağacı staging sahne ağacıyla değiştirilir; listeden
kalkan sahneler recursive kütüphane taramasında geri görünmez. Mevcut yerel
ipc_tokens.json, imgui.ini, player_operator.json ve loglar korunur. ZIP yalnız
temiz staging yüküdür: taşınabilir roots=[scenes], locale=tr, appearance=camera
başlangıç tercihleri vardır; cihaz kimliği/kalibrasyon/video/profil/token yoktur.

`<stem>.distribution.json`, paket kopyasının game_design/name/description
alanlarına uygulanır; kaynak .rtp'ye yazılmaz. Bu snapshot açık Player'dan
salt okunur `paint.wet_design` ile alındı: 11 balon, 3 gizli obje, walls_floor
ve 3m kamera boşluğu. Varsayılan body_controls=false; yeni lokalize etiket
Kamera / iskelet kontrolü açılınca body girişi de çalışır, fare yedek kalır.
Eski .balloons.json paket kopyası aynı güncel demo config'iyle eşitlenir.

`<stem>.preview.png` kütüphane kartı ve `<stem>.TEST.md` test notu sahneyle
kopyalanır. İlk sahnenin notu ayrıca kökte KAMERA_TESTI.md olur. Yeni kart
imagegen ile üretildi; kasıtlı ürün artwork'üdür, geçici doğrulama görüntüsü değildir.

Çalıştırılan `./scripts/package_player.ps1 -Zip` sonucu: tek sahne, 11 DLL,
396.8 MiB aktif klasör; 191557490 byte ZIP (182.7 MiB). ZIP SHA-256:
`256a4b08ad40ecc91ef01f5c7f76d9d9106d533f8b8ae4eaa9556b028abb3fba`.
4915 yük dosyasında ZIP/aktif klasör hash eşitliği PASS; exe kaynak Release
ile, .bin/.shared ve kart kaynakla eşit; 7 ses başvurusu mevcut ve hash PASS.
EN/TR kataloglar, model/runtime, tek .rtp ve eski sahnelerin yokluğu PASS.
Yerel token/imgui/operator tercih dosyalarının korunumu hash PASS.

Taşınabilir Python native import PASS: Python3.10.6, MediaPipe0.10.35,
OpenCV4.14.0.94, numpy2.2.6. Paket kopyasındaki gerçek pose modeli CPU'da
oluşturulup kapatıldı, PASS; kamera açılmadı. Model SHA-256:
`59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a`.
Fare/gizli obje/F9 kullanıcı tarafından çoklu testte sorunsuz bulundu;
ikili iskelet çekirdeğinin sentetik kabulü de önceki turda PASS. Fiziksel
kamerayla uçtan uca oyun kabulü yapılmadı; bu paket kamera saha testi içindir.
Panelin pozitif köşe koordinatları ile salonun negatif koordinatlarının
hizalanması gerektiği test notunda açıkça belirtilir; gerçek RGB-D sensör
entegresi doğrulanmış diye sunulmaz. C++ build/app launch yapılmadı.
## RTP bağımlılık ön kontrolü

Paket yayınlamadan RTP ve varlıklarını denetlemek için repo kökünden çalıştırın.

```powershell
.\scripts\package_player.ps1 -Local -ScenePreflightOnly -Scenes 'local_assets/minik_dunya/adventure/input_acceptance/Minik_Dunya.rtp'
```

Bu yol Release ikilisini veya shader'ları kullanmaz. Sahne başına paket hedefini,
göreli dosya listesini ve korunacak oyun tasarımı alanlarını gösterir. RTP 3.0+
için `.rtp.bin` ve `.rtp.shared` gerekir. Harici doku, HDRI, gökyüzü kaplaması,
gizli resim ve ses yolları sahne klasörü içindeki mevcut dosyalara işaret etmeli.
Farklı kaynak klasörleri aynı paket klasörüne yazamaz.

Normal paketleme aynı listeyi kullanarak göreli varlıkları kopyalar.
Eski `.distribution.json` dosyası balon, boya ve gizli nesne ayarlarını uygular.
RTP'deki karakter profili, girdi bağları, etkileşim hedefleri ve oturum kuralları
paket kopyasında korunur. Son taşınabilirlik kabulü için paket ayrı bir klasöre
veya makineye alınarak Player'da açılmalı.

## Shader envanteri

`scripts/player_shader_manifest.json` RayFusion, balon boyası, derinlik kartı
ve sahne efektlerinin doğrulanmış dosyalarını listeler. Paket, zorunlu bir
shader Release dizininde eksikse hazırlığa başlamadan hata verir. Yalnızca
Studio mesh düzenleme, seçili obje konturu ve hair viewport shader'ları
paketten çıkarılır. Henüz sınıflandırılmamış shader'lar ve diğer Release
shader dosyaları taşınmaya devam eder.

Salt okunur envanteri görmek için `./scripts/package_player.ps1 -ShaderInventoryOnly`
çalıştır. Çıktı her SPIR-V dosyasının grubunu ve binary başlığındaki sürümü verir.
Bu komut paket oluşturmaz. SPIR-V sürümü cihazın Vulkan feature ve limit
uyumluluğunu tek başına göstermez.

Manifestte sınıflandırılan 12 zorunlu ve 28 koşullu shader Vulkan 1.2 hedefinde
SPIR-V 1.5 olarak doğrulandı. Yeni Player kaynağı loader'a göre 1.2 veya 1.3
instance ister ve RayFusion özelliklerine sahip adaptörleri seçer. Canlı 1.2
kabulü beklenirken paket dokümanındaki Vulkan 1.3 gereksinimi geçerlidir.
Manifest dışında korunan shader'lar da bulunur.

Paketleyici, RT grubu dışındaki manifest shader'larında SPIR-V 1.5 üstünü reddeder
(2026-12-25: `particle_viewport`, `transient_vfx_*`, `material_preview_shadow_opaque`
1.3 hedefiyle derlenmişti, 1.2'ye alındı).

## Son Sinyal - RoadValley paketi

`./scripts/package_player.ps1 -RoadValley -Zip` → `dist/SonSinyal_RoadValley(.zip)`.
Metin ve yardımcı komutlar `scripts/player_package/` içinde. AMD A10/R5'te
`LowPowerGpuPolicy` bulut, froxel ve ışık hacmini kapatır; `SonSinyal_Huzmeler.cmd`
oturumluk açar. RTX 3060'ta `RAYTROPHI_DISABLE_HARDWARE_RT=1` ve
`RAYTROPHI_LOW_POWER_COMPAT=1` ile denendi: ~4,2 GB RAM, ~1,8 GB ekran belleği.

## Vulkan 1.2 saha kabulü

Testi alıcı kendi makinesinde yapar. Paketi yazılabilir bir klasöre çıkarır,
Player'ı çalıştırır, workshop görüntüsünü, balon patlamasını ve yüzeydeki boyayı
kontrol eder. Kurulu kamera varsa derinlik kartını da dener. Sonucu ve
`SceneLog.txt` dosyasını yeniden başlatmadan önce gönderir. O koşuda
`StartupCrashStack.txt` oluştuysa onu da ekler. Paket README'sindeki EXE
SHA-256 değeri gönderilen sürümü tanımlar.

Tanıda instance API sürümü ile fiziksel cihaz API sürümüne ayrı bakılır.
`[Player GPU]` satırları 15 binding'lik çarpışma ve 17 binding'lik boya
gereksiniminin storage descriptor limitlerine sığıp sığmadığını gösterir.
Ayrıca HDR/LDR, derinlik ve Transmission görüntülerinin kullanım sorgularını,
HDR blending ve Transmission atomik desteğini kaydeder. Sorgu başarısı,
çalışma anındaki bellek tahsisi için ayrı bir kontroldür.
`[Player compute]` satırları spawn, ballistic, collide ve wet paint
shader'larının kurulum aşamasını, SPIR-V sürümünü ve Vulkan sonuç kodunu verir.
`First scene frame uploaded` kaydı GPU kare sayaçlarını, draw sayısını ve
sıfır dışı örnek sayısını verir. Görsel kabulü alıcının sahne gözlemi tamamlar.
