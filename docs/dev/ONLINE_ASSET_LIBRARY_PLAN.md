# Çevrimiçi ve yerel varlık kütüphanesi (SimReady, Megascans)

> **Durum:** TASLAK — 2026-12-26, plan Claude'da yazıldı, uygulama Antigravity'de. Kod yazılmadı, hiçbir SimReady modeli Studio'da açılmadı.

## 1. Amaç

Model Library'nin yanında, ön izlemeli kartlarla gezilen ikinci bir kütüphane: kullanıcı arar, karta çift
tıklar ya da sahneye sürükler, model gerekiyorsa arka planda iner ve **normal, taşınabilir bir nesne** olarak
sahneye gelir. Aynı işlerin tamamı IPC ve Python'dan da yapılır.

Kapsam: yerel Megascans klasörü ve NVIDIA SimReady. Fab'a program içinden bağlanma **kapsam dışı** (§2.2).
Poly Haven sonraki iş (§7).

## 2. Doğrulanmış bilgiler (2026-12-26)

### 2.1 SimReady

Depo: `https://huggingface.co/datasets/nvidia/simready-assets`, giriş istemez, lisans CC-BY 4.0.
Ölçülen sürüm: `c87614185fef57102b9c9dc1d44b5fa7a2a5d844`.

| Ölçü | Değer |
|---|---|
| Paket (kök klasör) | 3.285 |
| Dosya | 201.631 |
| Hazır küçük resmi olan paket | 2.361 (`simready_usd/.thumbs/<ad>_thumbnail.png`; örnek 800×600, ~0,5 MB) |
| Küçük resmi olmayan | 924 |
| Kök USD | her pakette tam 1 (`simready_usd/*.usd` ya da `.usda`) |
| İndirilecek boyut, paket başına | medyan 34 MB, %90'ı 210 MB altında, en büyük 1.770 MB |
| İndirilecek toplam | 264 GB (`.thumbs` ve `source_assets` hariç) |

- Depo listesi: `GET https://huggingface.co/api/datasets/nvidia/simready-assets/tree/main?recursive=true&limit=1000`,
  sonraki sayfa `Link: <…>; rel="next"` başlığında. Tamamı 256 istek, 121 saniye.
- Tek paket: `…/tree/<sürüm>/<paket>?recursive=true&limit=1000`. Dosya: `…/datasets/nvidia/simready-assets/resolve/<sürüm>/<yol>`
  (302 ile CDN'e gider).
- Sınır (yanıt başlığından): liste API'si 5 dakikada 500, dosya 5 dakikada 3.000 istek. 3.285 paketi tek tek
  listelemek bu sınırı aşar; katalog bu yüzden önceden üretilir (P1).
- Listede LFS dosyalarının `lfs.oid` alanı SHA-256'dır. LFS olmayanlarda yalnız boyut denetlenir.
- Kök USD yolunu `.metadata/com.nvidia.simready.root_usds.json` → `entries[0]` verir.
- Kök dosya `payloads/` altındaki dosyaları çağırır; **bütün `.usd*` dosyaları inmeli.** `.thumbs` ve
  `source_assets` indirilmez: ikincisi dokuların kopyası ve MDL dosyalarıdır, biz MDL okumuyoruz.
- Sahne birimi metre, yukarı ekseni Z (bakılan iki paketten çatalda doğrulandı).
- Malzeme: `UsdPreviewSurface`; tek ORM dokusunun `g` kanalı pürüzlülük, `b` kanalı metallik.
  Okuyucumuz kanal seçimini destekliyor (`OpenUsdTextures.inl`, `slot.channel`).

### 2.2 Fab / Megascans

- Herkese açık bir API bulunamadı. Hesapla giriş Epic Launcher'da. Fab kullanım şartlarının tam metni okunmadı.
  **Giriş taklit eden, sayfa kazıyan ya da Launcher oturumunu kullanan kod yazılmaz.**
- Yerel klasör `E:\bridgeKlasoru\Downloaded` (25 GB, yalnız bu makinede, yol koda yazılmaz, ayar olur):

| Klasör | Paket | json | Ön izleme | FBX |
|---|---|---|---|---|
| `3d` | 56 | 56 | 56 | 56 |
| `3dplant` | 40 | 40 | 39 | 39 (`Var1…VarN/`) |
| `surface` | 148 | 148 | 147 | yok (yalnız doku) |
| `atlas` | 1 | 1 | 1 | yok |

- Paket içi: `<id>.json` (`name`, `tags`, `categories`, `semanticTags`, `physicalSize`, `meta`), `<id>_Preview.png`,
  `<id>_4K_{Albedo,Normal,Roughness,AO,Displacement}.jpg`, `<id>_LOD0.fbx`, `<id>_4K_Normal_LOD0.jpg`.
- Lisans: ham dosya dağıtılamaz. **Bu klasörden hiçbir dosya git'e, `assets/`'e ya da dağıtım paketine girmez;**
  katalogları da yalnız yerelde tutulur.

### 2.3 Bizim kod

| Parça | Bugünkü durum |
|---|---|
| `UI/ModelLibraryUI.cpp`, `Api/RtApiModelLibrary.*` | Kart, arama, sürükleme var; yalnız `.model` metni okur. `Pictures` resimleri **çizerek** üretir, dosyadan okumaz |
| `AssetRegistry` | Ön izleme, etiket, lisans, yazar alanları var. `isSupportedModelExtension`: glb, gltf, fbx, obj; **USD yok** |
| `StudioUsd` | `begin` arka planda okur, `poll` ana döngüde ekler, durum `scene.usd_status`. Aynı anda tek içe aktarma |
| HTTP istemcisi | Yok. `RtIpcTransportTls.cpp` sunucu tarafıdır, buna uygun değil |

## 3. Bilinen üç engel

**E1. Durağan USD nesne olarak gelmiyor.** `StudioUsd::append` her durağan mesh'i gizli prototip
(`visible = false`) + scatter grubu yapıyor. Kaşık için bu yanlış: seçilip taşınamaz, fizik gövdesi olamaz.
Kütüphane için ikinci bir ekleme biçimi gerekir (P3).

**E2. `UsdTransform2d` okunmuyor.** `src/Import` içinde adı hiç geçmiyor. Bakılan iki paketten birinde
(`Xray_machine_HVgenerator_a01`, dosya adları `…_tile_…`) doku bu düğümden geçiyor. Döşeme ölçeği 1 değilse doku
**hatasız ve uyarısız yanlış ölçekte** görünür; `texture_warnings` bunu saymaz. En sinsi hata budur.

**E3. İçe aktarma sahneyi durduruyor.** `begin` ışın izlemeyi keser ve yükleme ekranını açar. İndirme bunun dışında,
ayrı işçide bitmeli; `begin` yalnız dosyalar diskte tamken çağrılır.

## 4. Mimari

```
AssetSource (listele, ayrıntı, dosya listesi)
  ├─ MegascansFolder   yerel klasör, ağ yok
  └─ SimReady          önceden üretilmiş katalog + isteğe bağlı indirme
        │
   AssetDownloads      tek işçi, WinHTTP, geçici klasör → doğrula → yeniden adlandır
        │
   AssetPlacement      USD: StudioUsd nesne biçimi · FBX: mevcut içe aktarma + malzeme
        │
   rtapi::asset* ──── IPC `asset.*` ──── Python `rt.asset` ──── panel
```

- Yeni dosyalar: `include/Api/RtApiAssetLibrary.h`, `src/Api/RtApiAssetLibrary.cpp`, `src/Api/RtIpcAssetLibrary.cpp`,
  `src/Api/RtPythonAssetLibrary.cpp`, `src/AssetLibrary/{MegascansFolder,SimReadyCatalog,AssetDownloads}.cpp`,
  `src/UI/AssetLibraryUI.cpp`. **Yalnız Studio;** Player bu kodu ve WinHTTP'yi bağlamaz. `.vcxproj` + `.filters` kaydı gerekir.
- Panel durum tutmaz: arama sonucu, indirme durumu ve kök klasör `rtapi` tarafındadır.
- Önbellek: `%LOCALAPPDATA%\RayTrophi\asset_library\{thumbs,packages\simready\<sürüm>\<paket>}`. Klasörü **uygulama** açar.
- Ayarlar (Megascans kökü, önbellek üst sınırı) kullanıcı ayarında durur, projede değil.

### 4.1 IPC yüzeyi

| Metot | Girdi | Yetki |
|---|---|---|
| `asset.sources` | — | Read |
| `asset.search` | `source`, `text`, `category`, `offset`, `limit` (en çok 200) | Read |
| `asset.info` | `source`, `id` → boyut, lisans, atıf, yerel mi | Read |
| `asset.fetch` | `source`, `id` → hemen `job` döner | Read + FilesWrite |
| `asset.jobs` | — → durum, bayt, hata | Read |
| `asset.cancel` | `job` | Read + FilesWrite |
| `asset.add` | `source`, `id`, `position`, `name` → `job`; yerelde yoksa önce indirir | SceneWrite + FilesRead + FilesWrite |
| `asset.settings` | `megascans_root`, `cache_limit_gb` (verilmezse okur) | Read + FilesWrite |
| `asset.credits` | — → sahnede kullanılanların atıf listesi | Read |

`asset.add` bitince `asset.jobs` **eklenen nesnelerin adını** verir. Yerel yolları ham olarak döndürme.
Uzak oturumda USD zaten reddediliyor (`RtIpcSecurity.cpp`, `scene.import_model`); `asset.add` ve `asset.settings` de reddedilsin.

## 5. İş paketleri

Sıra bağlayıcı. P0 geçmeden P3'e başlanmaz; P1 ve P2 P0'ı beklemez.

### P0 — Okuyucu denemesi (kod yok)
Üç paketi scratchpad'e indir, **boş sahnede** `scene.import_model` ile aç: `kitchenware_fork_k01` (küçük),
`Xray_machine_HVgenerator_a01` (`UsdTransform2d`), `modular_warehouse_h450cm_straight_a01` (298 MB, küçük resmi yok).
Raporla: üçgen, `texture_warnings`, gerçek ölçü (çatal yaklaşık 20 cm olmalı), yön, aynı parçanın iki kez gelip gelmediği,
UV ölçeği. 298 MB'lık paket okuyucunun doku sınırına (tek resim 128 MB, toplam 512 MB) takılırsa hata okunur olmalı.

### P1 — Katalog üretici
`scripts/assets/build_simready_catalog.py`: 256 sayfayı okur, `RayTrophiStudio/assets/asset_library/simready.json` yazar.
Üst bilgi: depo, sürüm, tarih, lisans. Paket başına: `id`, `title`, `category` (ilk `_` öncesi), `root`, `thumb` (yoksa null), `bytes`.
- Listeyi `tree/main` yerine sabit **sürüm** ile oku; tarama sırasında depo değişirse katalog bozulmasın.
- 429 yanıtında `RateLimit` başlığındaki `t` kadar bekle. Kategori birleştirme (`tool`/`tools`, `utensil`/`utensils`) betikteki tek tabloda.
- Çıktı deterministik sıralı. Studio çalışırken depoyu taramaz.
- Kabul: 3.285 paket, `root` hepsinde dolu, 2.361 `thumb`. Sürüm farklıysa sayılar değişebilir, yeni sayıyı yaz.

### P2 — Yerel Megascans
Klasör taraması işçide; bozuk json paketi atlanır ve adı `rejected` listesinde görünür. `surface` ve `atlas` listelenir ama
"modele malzeme ata" işi bu pakette yok, kartta "yalnız malzeme" yazar. `3d` ekleme: LOD0 FBX + yanındaki dokulardan malzeme.
`3dplant` için her `VarN` ayrı seçenek; varyantları üst üste ekleme.
- Kabul: 245 kayıt, `door` araması `wcusci3dw`'yi bulur. Ölçü json'daki `length`/`height` ile ±%5 (FBX santimetre tuzağı).

### P3 — USD'yi nesne olarak ekleme
`StudioUsd::begin`'e ekleme biçimi ver: `scatter` (bugünkü, varsayılan) ve `object`. `object` biçiminde:
- Bütün parçalar yerleşimleriyle **tek flat SoA `TriangleMesh`**'te birleşir, malzeme indeksleri korunur, nesne görünürdür.
  Köken taban merkezine alınır. Aynalı yerleşimde (negatif determinant) üçgen yönü çevrilir, normal ters-transpoze ile döner.
- İskelet, animasyon, saç ya da bulut varsa `scatter` yoluna düşülür ve durum bunu açıkça söyler.
- Üçgen üst sınırı ayar olur, aşılırsa hata verilir; sessizce kırpma yok.
- E2 burada kapanır: `UsdTransform2d` (`scale`, `rotation`, `translation`) okunur. Dokuların hepsi aynı dönüşümü
  kullanıyorsa malzemenin UV dönüşümüne yazılır; farklıysa `texture_warnings` artar. UV ayrıca köşeye gömülmez.

### P4 — İndirme
- WinHTTP, sistem proxy'si, yalnız HTTPS. Tek işçi, aynı anda en çok 4 dosya. İptal edilebilir.
- Geçici klasöre indir, boyut ve LFS SHA-256 denetle, **bütün dosyalar tamamsa** klasörü yeniden adlandır.
  Yarım paket hiçbir zaman "yerel" görünmez. Uygulama açılışında eski geçici klasörler silinir.
- Sunucudan gelen her yol güvenilmezdir: `..`, sürücü harfi, mutlak yol ve paket klasörü dışına çıkan yol reddedilir.
  Yönlendirme yalnız `huggingface.co` ve `*.hf.co` adreslerine izlenir.
- Boş disk yeri paket boyutunun iki katından azsa başlamadan hata ver. 500 MB üstü pakette panel boyutu gösterip onay ister.
- Önbellek sınırı aşılınca en eski kullanılan paket silinir; **açık projenin kullandığı paket silinmez.**
- 429 ve ağ hatasında artan beklemeyle en çok 3 deneme. Ağ yokken yerel kayıtlar çalışmaya devam eder.
- Proje kaydı önbelleğe bağımlı kalmamalı: başka klasördeki önbellek silinince kayıtlı sahne aynı açılmalı. Bunu test et.

### P5 — Panel
Modeling sekmesinde, Model Library'nin altında "Asset Library" bölümü. Genel tema, renkli düğme yok.
- Üstte kaynak seçimi, arama, kategori. Kartlar `ModelLibraryUI` düzeninde; ortak kart çizimi kopyalanmaz, paylaşılır.
- 3.285 kart için `ImGuiListClipper` şart. Yalnız **görünen** kartın resmi istenir, 160 piksele küçültülüp diske yazılır;
  0,5 MB'lık özgün resimler saklanmaz. Hızlı kaydırmada görünmeyen istekler kuyruktan düşer.
- Küçük resmi olmayan 924 pakette ad ve boyut yazılı sade kart. Model indikten sonra resmi yerelde çizilebilir (isteğe bağlı).
- Sürükleme: yerel model hemen bırakılır; yerel değilse bırakılan nokta saklanır, inince oraya konur. İlerleme kartta görünür.

### P6 — Atıf ve paketleme
CC-BY atıf ister. Her eklenen nesne kaynak, paket, sürüm ve lisansını taşır; RTP kaydı ve kopyalama bunu korur.
`asset.credits` listeyi verir, `scripts/package_player.ps1` çıktısına `ASSET_CREDITS.txt` yazar.
Megascans içeren proje paketlenirken ham FBX ve doku klasörü pakete girmez.

## 6. Kurallar ve test

- Önce `CLAUDE.md` ve `AJAN_KOORDINASYON.md` §1. Ortak dosyalar: `RtIpc.cpp`, `RtPython.cpp`, `RtIpcSecurity.cpp`, `.vcxproj`;
  değiştirmeden hemen önce taze oku. Ağaçta commit edilmemiş büyük işler var: `git checkout`, `restore`, `add -A` yok.
- Yeni yetenek dört katmana birden: çekirdek, IPC, Python, yetki. Ardından `ipc_descriptor_overlay.json` özeti,
  `gen_ipc_descriptors.py`, `audit_ipc_capabilities.py`, `rtapi_include_map.py … --check`.
- `RtIpcMethodDescriptors.cpp` elle düzenlenmez. JSON'da türü denetlenmemiş `get<T>()` uygulamayı kapatır; her alanı denetle.
- C++ derlemesini **kullanıcı** alır. Kod yorumu ve log İngilizce, kullanıcıya yazı Türkçe.
- Vulkan kuyruğu işçiden kullanılmaz; sahneye ekleme ana döngüde.
- Test: `scripts/test/rt_asset_library_ipc.py` (kopyası `x64/Release/scripts/test/`). Ağsız bölüm küçük sahte klasörle çalışır;
  ağ bölümü `--online` ister ve yalnız `kitchenware_fork_k01`'i indirir. Kullanıcının sahnesi açıkken çalıştırma.

Kabul sırası: (1) `asset.sources` iki kaynağı verir. (2) `door` araması Megascans kapısını bulur. (3) Megascans kapısı doğru ölçüde gelir.
(4) `fork` araması ağsız sonuç verir. (5) Çatal iner, taşınır, kaydet-aç sonrası durur. (6) Röntgen cihazında doku ölçeği doğru.
(7) İndirme yarıda iptal edilince paket yerel görünmez. (8) `asset.credits` CC-BY satırını verir.
**Sessizce makul görünen hata:** 6. maddede dokunun yanlış ölçekte olması ve 3. maddede ölçünün 100 kat değil, az farkla kayması.

## 7. Sonraya

- **Poly Haven:** aynı `AssetSource` arayüzüne eklenir. API, uygulama adını taşıyan bir `User-Agent` ve görünür "Poly Haven" ibaresi ister;
  adın gönderilmesine **kullanıcı karar verir.** Başlamadan `Poly-Haven/Public-API` deposundaki `ToS.md` okunur.
- SimReady fizik verisi (yoğunluk, çarpışma) → rigid body. Megascans `surface` → seçili nesneye malzeme.
- `nvidia/PhysicalAI-SimReady-Warehouse-01`, `nvidia/simready-dsx`: lisans ve düzen ayrı doğrulanmalı.
