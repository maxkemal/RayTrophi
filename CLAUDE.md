# RayTrophi Studio — ajanlar için çalışma kuralları

Bu dosya bu depoda çalışan her ajan tarafından otomatik okunur. Kurallar
tercih değil; her biri bir kez pahalıya öğrenildi.

---

## ★★★ 1. Her yeni yetenek script/IPC tarafına da açılır

**Bu projenin en önemli kuralı budur.** Bir özellik yalnızca panelden
erişilebiliyorsa, o özellik **test edilemez** sayılır.

Gerekçesi ölçekte: ~1 milyon satır kod, binlerce parametre, ve projeyi
sürdüren **tek bir kişi**. Manuel test ancak çok uzun aralıklarla yapılabilir.
IPC/script katmanı bir kolaylık değil, bu projenin **QA altyapısıdır** —
ajanların uygulamayı dışarıdan sürebilmesi için kuruldu.

Her yeni yetenek için gereken **dört** dokunuş:

| Katman | Dosya |
|---|---|
| Çekirdek API | alanın dilimi `source/include/Api/RtApi<Alan>.h` (Scene, Render, Fluid…) + `source/src/Api/RtApi*.cpp` |
| IPC dispatch | `source/src/Api/RtIpc*.cpp` |
| Python binding | `source/src/Api/RtPython*.cpp` |
| Yetki (capability) | `source/src/Api/RtIpcSecurity.cpp` |
| Ajan tarifi | `python scripts/gen_ipc_descriptors.py` + `scripts/ipc_descriptor_overlay.json` |

★ Beşinci satır 2026-08-19'da eklendi. `RtIpcMethodDescriptors.cpp` **üretilmiş
bir dosyadır, elle düzenleme**: parametreler dispatch kodundan okunur, özet ve
notlar overlay JSON'undan gelir. Dispatch'i değiştirdiysen üreticiyi çalıştır
(audit script'i bayat tabloyu FAIL eder); yeni metoda overlay'de tek satır özet
yaz, yoksa `agent.discover` onu `documented_coverage`'da eksik gösterir.
Gerekçe: elle tutulan 300 satırlık katalog denendi ve 299'u boş çıktı —
**ölçü aleti doluluk raporluyordu.**

Üçü yapılıp biri unutulursa hata almazsın: `authorize()` **fail-closed**
çalışır, yani metot sessizce reddedilir. `scripts/audit_ipc_capabilities.py`
bu ikisini karşılaştırır; yeni bir namespace eklediysen çalıştır.

★ **`RtApi.h` YOK (2026-12-14).** Cephe 19 alan dilimine bölündü (`RtApiCore/Scene/Camera/Material/World/Render/Viewport/SimGraph/Editor/Perf/Project/Animation/Nodes/Scatter/Physics/Particle/Fluid/Terrain/MeshTools.h`) + `Api/RtApiResult.h`. Yeni yetenek kendi alanının dilimine, yeni bir alansa kendi `RtApi<Alan>.h`'sine yazılır; yalnız `Result` gereken başlık `RtApiResult.h`'yi içerir. Şemsiye başlığı geri getirmek, PCH'ye (`RtPch.h`) proje başlığı koymak YASAK. Gerekçe: tek `RtApi.h` her özellik eklemesinde 331 .cpp'yi yeniden derletiyordu. Bekçi: `python scripts/rtapi_include_map.py RayTrophiStudio/source --check`. Ayrıntı: `docs/dev/RTAPI_HEADER_SPLIT.md`.

**Tek istisna `rt.ui`, ve istisna bir DELİK DEĞİL — bir sınırdır.** Ayrım
"UI mi değil mi" değil, **çizim çağrısı mı değer mi**:

- **Çizim çağrısı** (`rt.ui`: `register_panel`, `button`, `slider_float`) frame'in
  draw context'i dışında anlamsızdır, o yüzden süreç içinde kalır. Bu bir
  *eklenti* API'si.
- **Değer** (`rt.editor`: hangi editör açık, node editörünün hangi alan graph'ını
  gösterdiği) IPC'den geçer ve **geçmelidir.**

★★★ Gerekçe: bu deponun en pahalı hata sınıfı **panelin yalan söylemesi**
(`Volume` varsayılanı, `fire_enabled`'dan raporlayan gaz shader okuyucusu).
Yalnızca çekirdeği okuyabilen bir ajan, çekirdek ile panelin ayrıştığı duruma
**yapısal olarak kördür**. Kuralın doğru okunuşu şudur:

> **UI kendine ait durum TUTMAZ — bu yüzden içinde scriptlenecek bir şey yoktur.**
> Bir paneli scriptleme isteği duyduğun an, o panel çekirdeğe ait bir durumu
> tutuyordur.

★★ Widget seviyesinde sürüş (**"X yazan düğmeye bas"**) yasaktır: etiketleri
yük taşıyan hale getirir ve UI'yi tekrar otorite yapar. Bir düğme bir iş
yapıyorsa o işin kendi API'si olmalı — bu kuralın *kendisi*, istisnası değil.

★ Tersi de geçerli: **script'ten yazılabilen her alan panelden de düzenlenebilir
olmalı.** Simülasyon node paneli ilk halinde inspector'sız çıktı; `sim.domain_ref`
yalnızca script'ten bir domain'e bağlanabiliyordu, yani panelden eklenen node
sonsuza kadar boşa işaret ediyordu — hatasız, ipucusuz.

★ Bir yeteneği yalnızca UI'da bırakmak, zincirin ortasına **manuel bir adım**
koymaktır. Fracture üretimi tam olarak böyleydi: script bir objeyi yakabiliyor
ve shard'ları kırılabilir yapabiliyordu, ama kesme işlemi yalnızca bir düğmeydi
— yani her otomatik test yarıda kesilip insana devrediliyordu.

---

## 2. C++ build'i KULLANICI alır — shader'ları AJAN derler

`msbuild`, `cmake`, `dotnet build` **çalıştırma**. Derleme kullanıcının
makinesinde ve onun kontrolünde. Kodu yaz, ne test edileceğini söyle, bırak.

★ **Shader'lar 2026-11-09'dan beri ajanın işi:** yalnız **senin yazdığın/değiştirdiğin**
shader'ları derle ve `.spv`'yi **iki yere** koy:
1. `RayTrophiStudio/source/shaders/<ad>.spv` — komut, o shader'ın ilgili `compile_*.bat`
   satırındakiyle aynı (ör. `glslc <ad>.comp -o <ad>.spv --target-env=vulkan1.2`;
   glslc: `E:/RayTrophi_projesi/external_dependencies/1.3.275.0/Bin/glslc`);
2. `x64/Release/shaders/<ad>.spv` — uygulamanın okuduğu yer.

Gerekçe: kullanıcı toplu derliyor; `compile_*.bat`'i çalıştırmak her seferinde **bütün**
shader'ları derliyordu. Ayrıca derleme hatası (ör. GLSL'de ayrılmış kelime `active`)
kullanıcıya gitmeden yakalanır. Yeni shader'ı yine `.bat` listesine ekle (tam derleme
onu da kapsasın). Kullanıcı "şu an derliyorum" diyorsa bekle.

Yeni bir `.cpp` eklediysen `.vcxproj`'a da eklemeyi unutma.

## 2b. 2000 satırı geçen dosya BÜYÜMEZ (denetimli)

Yeni iş yeni ve dar bir modüle yazılır; dev dosyaya yalnız include, çağrı, kayıt satırı girer.
Modülü açarken aynı sorumluluktaki kolay kopan komşu bloğu da yanına al.
`python scripts/check_file_growth.py` her dev dosyayı kayıtlı boyutuna kilitler (+30 satır / +3000
karakter bağlantı payı, yenilenmez) ve yeni devi reddeder; `audit_ipc_capabilities.py` onu da koşar.
FAIL veren iş TESLİM EDİLEMEZ. Dosya küçüldüyse `--lower` ile kaydet; `file_growth_baseline.json`
elle yükseltilmez. Gerekçe: kural yazılıyken `RtIpc.cpp` üç ayda 6.241'den 9.555 satıra çıktı.

## 3. Her iş partisini SIRALI kontrol listesiyle bitir

`docs/dev/NEXT_BUILD_CHECKS.md`'ye yaz (her partide üzerine yazılır). Sıralama
ölçütü: **bağımsız ve hızlı görülen önce**, diğerlerinin sonucunu maskeleyen
sonra. Her madde için hem "ne görmen gerek" hem "bozuksa ne demek" yaz.

★ En sinsi başarısızlığı ayrıca işaretle: sessizce makul görünen sonuç. Onu
kimse bug diye raporlamaz.

## 3b. Mühendislik notları `docs/dev/` altında ve DURUM ETİKETLİdir

`docs/` kullanıcıya bakan HTML kılavuz; yol haritası, mimari kararı, kabul testi
ve postmortem `docs/dev/` altında yaşar. Yeni bir not açtıysan:

1. İlk başlığın hemen altına tek satır durum koy —
   `> **Durum:** AKTİF | REFERANS | ARŞİV | TASLAK | CANLI — kısa açıklama`
2. `docs/dev/README.md` indeksine bir satır ekle (doğru durum tablosuna).

Biten bir notu **silme**, `ARŞİV`e çevir; postmortem'ler bu deponun en pahalı
öğrenilmiş bilgisidir. Dil serbest — çoğu Türkçe, indeks bunu söylüyor.

## 4. Test scriptleri İKİ yere kopyalanır

`scripts/...` **ve** `x64/Release/scripts/...`. Uygulama ikincisinden okur;
yalnızca ilkini güncellemek eski scripti koşturur.

## 4b. Ekran görüntüleri repoya GİRMEZ, iş bitince silinir

Doğrulama için aldığın görüntüler (`viewport.get_screenshot`, `render.start`
çıktısı, karşılaştırma kareleri) **ajanın scratchpad'ine** yazılır; repoya,
`docs/dev/`'e ya da kök dizine değil. İş bitince silinir. Bulguyu notta
**sözle ve sayıyla** yaz, görüntüye bağlantı verme. 2026-10-14'te `docs/dev`
ve kökte 22 ajan görüntüsü birikmişti; `.gitignore` sonradan eklendiği için
takip edilmeye devam etmişlerdi ve elle temizlendi.

## 4c. Geçici kopyalar iş bitince SİLİNİR (bütün ajanlar)

Kaynak kopyası, sahne kopyası (`.rtp` + `.bin`), derleme denemesi, indirilen SDK ve arşiv,
önizleme klasörü: işi bitiren ajan, işi bitti demeden önce kendi açtıklarını siler.

- Klasör adı ajanı ve işi söylesin: `%TEMP%\rt_<ajan>_<iş>` (ör. `rt_codex_c18`).
- Teslim edilen yama ya da varlık önce `docs/dev/` ya da asıl yerine konur, sonra kopya silinir.
- Bir sonraki adım için gerekiyorsa panodaki §1 satırına yolunu ve ne zaman silineceğini yaz.
- Yalnız kendi açtığını sil. Başkasının klasöründe önce içeriğe bak; tek kopya olabilecek
  `.blend`, `.rtp`, `.patch` varsa arşivdekiyle karşılaştır, emin değilsen kullanıcıya sor.
- `%LOCALAPPDATA%\RayTrophi` (doku önbelleği, SDK) ve `RayTrophiStudio` geçici DEĞİLDİR.

Gerekçe: 2026-12-24'te kullanıcının `%LOCALAPPDATA%` klasörü 86 GB idi; geçici klasörde
biten işlerden kalma 67 ajan klasörü ve altı eski ada sahnesi kopyası bulundu.

## 5. Geriye uyum yükü yok

Bir yol doğrulanıp ölü olduğu anlaşıldıysa **sök**. İki kod yolunu "her ihtimale
karşı" yaşatmak bu kod tabanında tekrar tekrar sessiz arızaya dönüştü. Ama
sessizce **anlam** değiştirme: alanın adı da değişmeli ki eski veri yanlış
okunmasın.

## 6. Vulkan birincil GPU yolu — ve OptiX DONDURULDU

CUDA/OptiX hızlı ama ikincil. Bir şey yalnızca birinde çalışıyorsa Vulkan'da
çalışmalı.

★ 2026-09-16'dan beri OptiX **bakım modunda**: yeni özellik almaz. Ama
**silinemez, devre dışı bırakılamaz** — ve gerekçesi sezgiye aykırı olduğu için
burada yazıyor: **TDR OptiX'i öldürmez.** TDR yalnızca Vulkan sürücüsünü
sıfırlar; raster ve Vulkan RT çöker, CUDA/OptiX bağlamı ayakta kalır. Yani
OptiX gerçek cankurtaran. "Aynı GPU, o da ölür" varsayımı yanlıştır ve bu
dosyayı okumadan yapılacak ilk tahmin tam olarak odur.
Ayrıntı: `docs/dev/OPTIX_DONDURULDU.md`.

## 7. Tek branch: `main`

## 8. Paralel ajanlar (Claude + Codex) aynı ağaçta — ortak pano

Birbirine mesaj atamayan ajanlar (Claude Code, Codex) aynı çalışma ağacında çalışıyor.
Kanal `docs/dev/AJAN_KOORDINASYON.md`: ortak bir dosyaya dokunmadan ÖNCE oku; işe başlarken
dosyalarını §1'e yaz, bitirince sil; diğerinin derlemesini bozabilecek arayüz değişikliğini
(shader bağlama sayısı/push boyutu, kayıt satırı, yaygın struct düzeni, IPC alan anlamı) §2'ye,
derleme bekleyen partiyi §3'e, fikir/soru/iş bölümünü §4'e yaz. Gerekçe: 2026-11-10'da DEM
kırılması (Codex) ile sıvı–MPM bağı (Claude) aynı gözenekli diverjans çekirdeğine ve kayıt
tablosuna dokunuyordu; biri diğerinin bağlama sayısını ezseydi DEM sahneleri sessizce kırılırdı.

★ Pano 40 KB'yi geçmez (2026-12-29; 728 KB'ye çıkmıştı). İş başında bir kez oku, sonra yalnız sonuna bak;
arşivi açma, `python scripts/pano.py ara <paket>` ile ara. `TESLIM:` en çok 600 karakter, kabul edileni `pano.py kapat <paket>` taşır.

---

## 9. Motor çekirdeği tek bir oyunu TANIMAZ — oyunlar modüldür

Asıl hedef **genel bir oyun motoru**; Boyama Odası (balon + ıslak boya) ve Minik Dünya
**demo**dur. 2026-11-29'dan beri çekirdek (`src/Game/`, `include/Game/`,
`RuntimeSimulationClock`, `RuntimeSceneViewer`, `RtApiGame.cpp`, `PlayerMain.cpp`,
`PlayerGameSettings.cpp`) **hiçbir `Paint/` header'ı include etmez** ve hiçbir oyunun olay,
aksiyon, nesne, ayar ya da durum adını bilmez.

- Oyuna özgü her şey bir **modül**dür ve `Game::registry()`'ye kendini kaydeder
  (`include/Game/GameModule.h`): kural aksiyonları + olay türleri, `ModuleHooks` (proje
  yaşam döngüsü, sim saati fazları, sunum, metrikler, olay tepkisi, playtest, Player girdisi,
  operatör ayarları, `game_design` bölümleri), etkileşim sağlayıcıları (`kind` string).
- Somut modülleri adıyla bilen TEK dosya bağlama kökü `src/Core/AppGameModules.cpp`.
  Örnek modül: `src/Paint/PaintGameModule.cpp` (+ `PaintDesign`, `PaintPlayerInput`,
  `PaintPlayerSettings`).
- RTP `game_design` belgesi `Game/GameDesign.{h,cpp}`'de; genel bölümler (kontrolcü,
  etkileşim hedefleri, ses ipuçları, oturum) orada, modül bölümleri `design_*` kancalarıyla.
- Kayıtlı olanı gör: IPC `game.modules`. Yeni bir oyun motoru değiştirmeden eklenebilmeli —
  çekirdeğe `if (type == "balloon…")` yazmak istediğin an, o şey bir modül kancasıdır.

Ayrıntı, envanter ve kalan iş: `docs/dev/GAME_MODULE_BOUNDARY.md`.

---

## Uygulamayı sürmek

```powershell
.\scripts\ipc\Start-RayTrophi.ps1        # başlatır, IPC hazır olunca "HAZIR" der
Import-Module .\scripts\ipc\RtIpc.psm1 -Force
Invoke-RtIpc physics.fracture_object @{ object = 'Beam'; site_count = 40; pattern = 2 }
```

Yerel pipe (`\\.\pipe\RayTrophiStudio`) **token istemez** — kimlik doğrulaması
yalnızca uzak (TLS) istekler için yapılır, yerelde güvenlik sınırı pipe ACL'i.
Uygulama açılışında pipe kendiliğinden kalkar.

`render.start` bir görüntü dosyası üretir, ve görüntüler okunabilir — yani
**görsel doğrulama da otomatikleştirilebilir.**

---

## Teşhiste tekrar eden dersler

Bu kod tabanında aynı hata sınıfları dönüp duruyor. Yeni bir arıza ararken
önce bunlara bak:

- **Üretici ≠ tüketici.** Bir olayı kuyruğa koyan yer ile tüketen yer ayrı
  döngülerde olabilir. "Uygulamada çalışıyor ama testte çalışmıyor" (veya
  tersi) neredeyse her zaman budur.
- **Tüketicinin BİRİMİNİ oku.** Bir sayıyı başka bir alana verirken. Impulse'ı
  hız alanına yazmak çökmez, "çok güçlü" gibi görünür ve kalibrasyon turuna
  gömülür.
- **★ Bir çözücüde "daha çok yakınsa, daha sert" bir belirti FİZİK DEĞİLDİR.**
  Gerçek bir kuvvet yakınsadıkça küçülür. İterasyon sayısıyla *büyüyen* şey
  neredeyse her zaman **tekil bir sistemin boş uzay bileşenidir** (referanssız
  bir bölge). Bu tek özellik, makul görünen bütün fiziksel adayları eler.
- **Varsayılan bir ölçüm değildir.** `false` dönen bir okuma çağıran tarafta
  yutulursa, bilgi eksikliği sessizce "sıfır ölçtüm"e dönüşür.
- **"Yok" ≠ "silinmiş".** Kaydediciler bulamadıklarını silinmiş sanabilir.
- **Tripwire'ın susması yokluğu kanıtlamaz.** Enstrümanın anahtarı, ölçtüğü
  şeyle çakışmamalı.
- **★ Üçgenleri HER ZAMAN `indices` üzerinden oku — ama indekse bağlantı
  gözüyle bakma.** `DNA::GeometryDetail` bir **attribute sistemi** ve düz bir
  indeks tamponu taşır: `geometry->indices` (public alan; `get_indices()`
  getter'ı yok). Üçgen `f` = `indices[3f..3f+2]`. İki tür mesh bir arada yaşar:
  - **Gerçek indeksli** — glTF/Assimp import, yol şeridi, profil mesh'leri
    köşeleri paylaşır.
  - **Ardışık üçlü** (`indices[i] == i`) — modifier çıktısı ve bazı üreticiler.

  O yüzden iki varsayım da yanlıştır: `P[3f]` diye köşeye doğrudan gitmek
  (indeksli mesh'te **hatasız yanlış üçgen** okur) ve paylaşılan indeksi
  **weld edilmiş bağlantı** sanmak (ardışık mesh'te hiç paylaşım yok, indeksli
  mesh'te UV/normal dikişleri köşeyi zaten böler). Konum bazlı weld/unique
  eşlemesi gerekiyorsa ayrı bir önbellek olarak kurulur (bkz. erime yolundaki
  `flat_soa_to_unique`), geometriye gömülmez.
  ★ Bu madde 2026-09-24'e kadar "İNDEKS TAMPONU YOK" diyordu; kod hiçbir zaman
  öyle olmadı (glTF okuyucusu indeksi doğrudan yazıyor). Eski metni alıntılayan
  notlara güvenme.
- **★ Geometri her zaman FLAT SoA'dır** (`TriangleMesh` + `DNA::GeometryDetail`).
  `Triangle` facade eski yol; hâlâ karşına çıkar ama **yeni kod flat SoA'yı esas
  almalı**. Sahnede nesne sayan/arayan kod yalnızca facade tararsa flat mesh'leri
  "yok" sayar ve bunun hiçbir belirtisi olmaz — proje sidecar'ından
  (`.rtp.bin`) gelen her şey flat'tir. `rtapi::listObjects()` ikisini de ele
  alıyor, örnek al. Yeni geometri ÜRETİRKEN de facade yığmak yerine flat SoA
  hedefle. **Temizlik fırsatçıdır:** ayrı bir göç projesi açma, dokunduğun
  dosyadaki facade referanslarını temizle ve öteye gitme.
- **Eski binary.** Beklenen bir UI öğesi ekranda yoksa, geometriyi ayıklamadan
  önce exe'nin zaman damgasına bak.
