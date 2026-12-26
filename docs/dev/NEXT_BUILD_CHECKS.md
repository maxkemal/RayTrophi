# Next Build Checks — Online Asset Library (P0–P6)

> **Durum:** CANLI — 2026-12-26 (yalnız `RayTrophiStudio.exe` x64 Release artımlı derlemesi gerekir; Player etkilenmez).

## Derleme öncesi tamamlanan statik / çevrimdışı kontroller
- Studio `/Zs` **10/10 PASS**: `MegascansFolder.cpp`, `SimReadyCatalog.cpp`, `AssetDownloads.cpp`, `RtApiAssetLibrary.cpp`, `RtIpcAssetLibrary.cpp`, `RtPythonAssetLibrary.cpp`, `AssetLibraryUI.cpp`, `RtIpcSecurity.cpp` (Studio+Player), `scene_ui_modifiers.cpp`, `scene_ui.cpp` + `OpenUsdReader.cpp`, `StudioUsd.cpp`.
- Bağımsız `/W4 /WX` testleri **PASS**: `megascans_folder_test.cpp` (`244` geçerli + `1` reddedilen), `simready_catalog_test.cpp` (`3.285` paket, `0` reddedilen), `asset_downloads_test.cpp` (yol güvenliği, yönlendirme beyaz listesi, CNG SHA-256, LRU tahliye).
- `gen_ipc_descriptors.py`, `audit_ipc_capabilities.py`, `rtapi_include_map.py --check` (`1.056` metot).
- `scripts/package_player.ps1` PowerShell 5.1 AST + `-ScenePreflightOnly` **PASS**.
- `scripts/test/rt_asset_library_ipc.py` (ve `x64/Release/scripts/test/` kopyası) `py_compile` **PASS**.

## Derleme sonrası sıralı canlı kabul listesi (boş sahnede çalıştır)

1. **`asset.sources` iki kaynağı verir:** `python -B scripts/test/rt_asset_library_ipc.py` çalıştır.
   - Görmen gereken: `simready` (`3.285`, `ready: true`) ve `megascans`.
   - Bozuksa: `simready.json` yolu veya `settings.json` erişimi.
2. **`door` araması Megascans kapısını bulur:** gerçek `E:\bridgeKlasoru\Downloaded` klasörünü `asset.settings` (veya panel Ayarlar) ile ver, `door` ara.
   - Görmen gereken: `wcusci3dw` (`Modular Wooden Door`, `2,72 × 0,28 × 3,58 m`), ham yerel yol IPC çıktısında YOK.
3. **Megascans kapısı doğru ölçüde gelir:** `asset.add(source="megascans", id="wcusci3dw")`.
   - Görmen gereken: ~`3,58 m` yükseklik (**sessiz tuzak:** cm/m 100× değil, `meta` yerine `"1x1"` okunmuşsa küçük/yanlış oran).
4. **`fork` araması ağsız sonuç verir:** `asset.search(source="simready", text="fork")`.
   - Görmen gereken: `kitchenware_fork_k01` (`local: false`, `600.788 B`).
5. **Çatal iner, taşınır, kaydet-aç sonrası durur:** `python -B scripts/test/rt_asset_library_ipc.py --online`.
   - Görmen gereken: `kitchenware_fork_k01` `ImportMode::Object` olarak **tek görünür mesh** (`visible: true`, `~20,9 cm`) gelir; scatter grubu oluşmaz; taşıyıp `.rtp` kaydedip açınca yerinde durur.
6. **Röntgen cihazında doku ölçeği doğru (E2):** `asset.add(source="simready", id="Xray_machine_HVgenerator_a01")`.
   - Görmen gereken: panel/gövde dokuları `2×2 / 3×3 / 4×4` döşemeli (**en sinsi hata:** hatasız düz/dev ölçekli görünmesi).
7. **İndirme yarıda iptal edilince paket yerel görünmez:** büyük pakette `asset.fetch` + hemen `asset.cancel`.
   - Görmen gereken: `asset.info` hâlâ `local: false`, `%LOCALAPPDATA%\RayTrophi\asset_library\packages` altında `.tmp_*` kalmamış.
8. **`asset.credits` CC-BY satırını verir:** çatal/röntgen sahnedeyken `asset.credits` çağır.
   - Görmen gereken: `CC-BY-4.0` ve `revision` (`c8761418...`) satırları listelenir; `package_player.ps1` paket çıktısında `ASSET_CREDITS.txt` oluşur ve ham Megascans klasörü dışlanır.
