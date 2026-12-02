# RayTrophi Studio UI Tasarım Sistemi Standardı

> **Durum:** AKTİF — 2026-11-30: Tüm yeni ve yenilenen Studio panelleri için bağlayıcı arayüz, tema, dock yerleşimi ve etkileşim standardı.

Bu belge, Studio içindeki yazarlık (authoring) panellerinin tek bir görsel dil, ölçekleme kuralı ve girdi sözleşmesi altında birleşmesini sağlar. İlk pilot **Oyun Motoru v2** panellerinde uygulanır; ardından Render, Physics/Sim, Terrain, Materials ve Audio panellerine yayılır.

**Temel hedef:** Ajanların `rtapi`/IPC/JSON ile kurduğu sahne, bileşen, HUD ve kural yapılarını manuel kullanıcıların görsel dili yüksek, öngörülebilir panellerle aynı hızda üretip düzenleyebilmesi. UI, Python ve IPC aynı çekirdek servisi ve `SceneHistory` undo/redo yığınını çağırır; UI'a özel iş mantığı yazılmaz.

> **İlgili belgeler:** [Oyun Modülü Sınırı](GAME_MODULE_BOUNDARY.md) · [Oyun Çalışma Zamanı Yol Haritası](GAME_RUNTIME_ROADMAP.md) · [Oyun Motoru v2 Teknik Planı](GAME_ENGINE_V2_TECH_PLAN.md) · [UI Yerleşim Kuralları](UI_LAYOUT_GUARDRAILS.md) · [Template Hub UX Yol Haritası](TEMPLATE_HUB_UX_ROADMAP.md)

---

## 1. Amaç, Kapsam ve Mimari İlke

- **Tek görsel ve etkileşim dili:** Farklı dönemlerde yazılmış panellerdeki dağınık sütun oranları, sabit koyu renkler ve çakışan kısayollar kaldırılır.
- **Pilot → Tüm Studio:** Önce Oyun Motoru panelleri (`EntityInspector`, `GameDesign` modül ayrımı, `HUDCanvas`, `Rules v2 & Blackboard`) bu standarda geçirilir; kanıtlanan bileşenler Render, Physics/Sim, Terrain, Materials ve Audio panellerine taşınır.
- **Tek kaynaklı mutasyon:** Bir paneldeki her parametre değişimi `rtapi` / çekirdek servis katmanı üzerinden yürür ve `SceneHistory` (`RayTrophiStudio/source/include/SceneHistory.h`) ile geri alınabilir.
- **Modüler dosya sınırı:** `2000` satırı aşan dosyalara yeni panel gövdesi yazılmaz (`scene_ui.cpp` yalnızca bağlama/dock çağrısı içerir); yeni paneller `RayTrophiStudio/source/include/UI/` ve `src/UI/` altında odaklanmış modüller olarak yaşar.

---

## 2. Merkezi Tema ve Ölçek Sözleşmesi (`ThemeManager`)

Tüm paneller renk, köşe yuvarlatma ve boşluk değerlerini merkezi yöneticiden okur:

- **Tek stil kaynağı:** `ThemeManager::instance().current()` (`RayTrophiStudio/source/include/ui_modern.h` içindeki `ThemeColors` ve `ThemeStyle`) ile `SectionStyleManager::instance()` (`RayTrophiStudio/source/include/ui_section_style.h`).
- **Sabit renk yasağı:** Koyu veya açık temaya kilitli ham `IM_COL32(...)` / sabit `ImVec4` renkleri yasaktır. Tüm boyamalar semantic `ThemeColors` token'larından gelir:
  - Yüzey ve hiyerarşi: `background`, `surface`, `border`, `text`, `textMuted`.
  - Vurgu ve durum: `primary`, `secondary`, `accent`, `success`, `warning`, `error`.
  - Hover/active ve şeffaflık türetmeleri yalnız `UIWidgets::ScaleColor` veya tema alpha çarpanıyla yapılır.
- **Bölüm başlıkları:** `SectionHeaderStyle::FlatMonochrome` ve `overrideSectionAccentsWithTheme = true` varsayılanı korunur; panel bazlı çok renkli başlıklar eklenmez.
- **Font ve DPI ölçekleme:** Sabit piksel ölçüleri yasaktır. Tüm genişlik, yükseklik, dolgu ve eşikler `ImGui::GetFontSize()` (`em` birimi) ve `ImGui::GetFrameHeight()` üzerinden ölçeklenir:
  - Örnek: kart iç boşluğu `ThemeStyle::windowPadding`, ikon düğme karesi `ImGui::GetFrameHeight()`, dar sütun kırılım eşiği `22.0f * ImGui::GetFontSize()`.
  - Her panel Windows **`%100` ve `%150` DPI** ölçeklerinde metin kırpılması, taşma veya sıfır-alan child olmadan çalışmalıdır.
- **Splitter ve child kuralı:** Tam yükseklikli splitter kullanan tüm paneller `UI_LAYOUT_GUARDRAILS.md` kuralına uyar (`SetCursorPos()` ile açık konumlandırma, `SameLine()` zincirine güvenmeme).

---

## 3. Standart Dock İskeleti (`RayTrophiDockSpace_v4`)

Studio yerleşimi `RayTrophiStudio/source/src/UI/scene_ui.cpp` içindeki `RayTrophiDockSpace_v4` düğüm ağacını esas alır; viewport-first ilkesi gereği kalıcı dev raflar eklenmez:

| Bölge / Düğüm | Standart İçerik | Yerleşim ve Kırpma Kuralı |
|---|---|---|
| **Üst Taşıyıcı** | `PlayTransportBar` (`RayTrophiStudio/source/include/UI/PlayTransportBar.h`) | `Play / Pause / Step / Eject`, `RenderPresentationTier` ve debug katman anahtarları. |
| **Sol (`dock_left`)** | Outliner + `World / GameMode` kök düğümü, `Properties`, `Agent Chat` | Seçim ve hiyerarşi bağlamı buradan sürülür; uzun bileşen formları sağ dock'a ayrılır. |
| **Orta (`central`)** | 3D Viewport, Gizmo'lar ve canlı Playtest HUD | İstatistikler ve HUD önizlemesi yalnızca `central` dikdörtgenine kırpılır; dock panellerinin üstüne/arkasına taşmaz. |
| **Sağ (`dock_right`)** | Gerçek dock düğümü: `Game Inspector`, `Audio Inspector`, Unified Component Inspector / Project Game Settings | Koordinatla viewport üstüne yüzen (`SetNextWindowPos`) sabit sağ pencere **yasaktır**. Dar pencerede tek görünüm/sekme olarak daralır. |
| **Alt (`dock_bottom`)** | `StatusBar` entegreli sekmeli editörler (`Timeline`, `Console`, `Terrain Graph`, `Geometry Graph`, `AnimGraph`, `Asset Browser`, `Game Editors`) | Alt editör alanı `StatusBar` ile çakışmaz; kullanıcının seçtiği son sekme ve panel boyutları korunur. |

---

## 4. Panel İçi Standart Bileşenler (`UI::AuthoringKit`)

Yeni ve yenilenen paneller ham `ImGui::DragFloat` / `Columns` yığınları yerine paylaşılan `UI::AuthoringKit` (`RayTrophiStudio/source/include/UI/AuthoringKit.h`) bileşenlerini kullanır:

| Bileşen | Sözleşme ve Davranış |
|---|---|
| **`PropertyRow`** | 2 sütunlu standart satır: **sol `%38`** etiket + hover tooltip + varsayılandan farklıysa turuncu/vurgu sıfırlama noktası (tıkla varsayılana dön); **sağ `%62`** değer kontrolü + içine gömülü birim (`m`, `°`, `s`, `m/s`, `px`, `K`). Genişlik `< 22 * ImGui::GetFontSize()` olduğunda otomatik olarak **etiket üstte / kontrol altta** düzenine kırılır. |
| **`Card` (`beginCard` / `endCard`)** | İlişkili bileşen ve ayar gruplarını `ThemeColors::surface`, `border` ve `ThemeStyle::frameRounding` ile sınırlar; başlıkta opsiyonel etkin/kaldır aksiyonu taşır. |
| **`SegmentedRow`** | 2–5 seçenekli mod/tür seçimleri için tek satır bitişik düğme grubu (`primary`/`accent` aktif vurgulu). |
| **`Vec3Row`** | X/Y/Z eksen renk kodlu (`RGB` yön rozeti) üçlü sayısal alan + opsiyonel **Sahneden Al** (viewport/seçim konumu örnekleme) düğmesi. |
| **`ReferencePickerRow`** | Sahne nesnesi, varlık, ses ipucu veya `GameBlackboard` anahtarı seçici (aramalı açılır liste + temizle + kırık referans için `warning`/`error` vurgusu). |
| **`BeginAdvanced` / `EndAdvanced`** | Kademeli açılım (progressive disclosure); günlük temel parametreler görünür, uzman ayarlar varsayılan kapalı tutulur. |
| **`ValidationBanner`** | Kural/bileşen/sahne doğrulama uyarısını `ThemeColors::warning` / `error` ile gösterir ve mümkün olduğunda tek-tık **çözülebilir hızlı aksiyon** düğmesi sunar. |
| **`EmptyStateRecipes`** | Boş bileşen listesi, kural grafiği veya HUD tuvali için kısa yönlendirme + tek-tık rehberli başlangıç reçeteleri sunar. |

---

## 5. Ortak 2B Tuval, Node ve Resim Kontrolü (`UI::Canvas2D` & `UI::ImagePreview`)

Tüm 2B editörler (HUD Canvas, UV/Texture önizleme, node grafikleri) aynı fare/klavye sözleşmesini uygular:

| Girdi / Eylem | Standart Davranış (`UI::Canvas2D`) |
|---|---|
| **Tekerlek (Wheel)** | İmleç konumunu dünya/tuval koordinatında sabit tutan imleç merkezli zoom. |
| **Orta tuş veya `Space + Sol tık`** | Tuval kaydırma (pan). |
| **`F` tuşu** | Fit — tüm içeriği (veya aktif seçimi) görünür tuvale sığdırır. |
| **`1` tuşu** | 1:1 — gerçek piksel / `%100` yakınlaştırmaya sıfırlar. |

- **Node grafikleri:** `NodeEditorUIV2` (`RayTrophiStudio/source/include/NodeSystem/NodeEditorUIV2.h`) ve `NodeEditorChrome` (`NodeEditorChrome.h`) aynı `Canvas2D` kamera ve girdi durumunu kullanır. `Terrain`, `Geometry`, `AnimGraph`, `Simulation`, `Material` ve `Gameplay Rules` (Logic Node Graph) arasında ayrı pan/zoom kısayolları üretilmez; tüm node editörleri tek tip etkileşim standardında (fareyle taşıma, pin'den pin'e kablolama, ileride serbest düğüm boyutlandırma) birleşir.
- **Resim önizlemeleri (`UI::ImagePreview`):** Kutuyu doldururken görüntünün en-boy oranını (aspect ratio) korur; şeffaf kanallar için tema uyumlu checkerboard arka plan çizer; köşede çözünürlük/format rozeti (`1024×1024 RGBA`) ve altta standart **Değiştir / Temizle** düğmeleri sunar.

---

## 6. Yayılım Fazları (Faz 1 → Faz 4) ve Kabul Kontrol Listesi

### Yayılım Fazları ve Canlı Durum (2026-11-30)

| Faz | Durum | Somut Çıktılar |
|---|---|---|
| **Faz 1 — Çekirdek Kit** | **Tamamlandı (Studio canlı doğrulandı)** | `UI::AuthoringKit`, `UI::Canvas2D`, `UI::ImagePreview`, `RayTrophiDockSpace_v4` (`dock_right` + `getEffectiveRightInset()` ile ViewCube/overlay sola öteleme), `hover_anim[17]` OOB düzeltmesi, 1-tık `PlayTransportBar` + canlı `Tier:` rozeti + `Gizmos`. |
| **Faz 2 — Oyun Panelleri Pilotu** | **Tamamlandı (son paket derleme bekliyor)** | `EntityInspectorPanel` (tipli bileşen kartları + `[+ Add Component]`), `GameDesignUI` (modüler `Paint` kartı), `HudCanvasEditorUI` (`Canvas2D` zoom/pan + renk seçici + tek satır üst çubuk + splitter/daraltma), `LogicNodeGraphUI` (`Canvas2D` node taşıma + pin'den pin'e kablolama + Blackboard + splitter/daraltma), `LiveSimDebuggerUI` (4 sekmeli canlı debugger), `OutlinerPanel` v2, `PrefabBlueprintPanel` (`Game Editors` 4. sekme), `IntentPaletteUI` v2 (`Ctrl+K`). |
| **Faz 3 — Node Birleştirme & Fizik/Sim/Render** | **Sırada** | `Terrain`, `Material`, `AnimGraph`, `Simulation` ve `Gameplay Rules` node editörlerini tek tip `Canvas2D` + `NodeEditorChrome` + **serbest düğüm boyutlandırma (resize)** standardında birleştirme; `Physics/Sim` ve `Render` panellerini `AuthoringKit`'e geçirme. |
| **Faz 4 — Terrain / Materials / Audio** | **Planlandı** | Terrain araç panelleri, Materyal/Shader özellikleri, `AudioAuthoring` ve `Audio Inspector` panellerinin `AuthoringKit` + `ImagePreview` standardına taşınması. |

### Panel Kabul Kontrol Listesi

Yeni yazılan veya yenilenen her panel tamamlandı sayılmadan önce şu 6 madde doğrulanır:

1. **DPI ve ölçek:** Windows **`%100` ve `%150` DPI** ölçeklerinde kırpılma, taşma veya sıfır-alan child hatası yok.
2. **Dar ve geniş düzen:** Dar kenar sütununda `PropertyRow` dikey kırılımı çalışıyor; geniş düzende `%38 / %62` sütun hizası ve `dock_right` / `dock_bottom` yerleşimi korunuyor.
3. **Canlı tema değişimi:** Koyu, açık ve özel `ThemeManager` temaları arasında geçişte sabit renk veya okunaksız kontrast kalmıyor.
4. **Girdi ve odak:** `ImGui::GetIO().WantTextInput` aktifken global sahne kısayolları (`Delete`, `H`, `F`, `1`) engelleniyor; `Canvas2D` kısayolları yalnız tuval odaklıyken çalışıyor.
5. **Servis, `rtapi`/IPC ve Undo paritesi:** UI düzenlemeleri `rtapi`/IPC ile aynı çekirdek servisi çağırıyor ve anlamlı adımlar `SceneHistory` üzerinden tek adımda geri alınabiliyor.
6. **Modül boyutu sınırı:** `> 2000` satırlık dosyalara özellik gömülmüyor; yeni panel uygulaması odaklı `.h/.cpp` dosyalarında yaşıyor.

---

## 6. Oyun Motoru v2 — Sonraki Mimari Yol Haritası (2026-12-01)

Katman 1 (`GameNavigation` 2.5D NavGrid/A\*), Katman 2 (`NpcAgent` + `MapGenerator` 24-köşe flat normals) ve Katman 3 (`GameRl` deterministik RL + canlı C++ `PolicyBrain` + Python Gym) tamamlandıktan sonra öncelikli sıradaki mimari başlıklar:

1. **Runtime Oyun Scripting Dili (Lua / Luau):** Studio Playtest, Windows Player ve Android Player üzerinde birebir aynı çalışan, kum havuzlu (sandboxed), çok hafif ve hot-reload destekli runtime oyun davranış script dili. Studio otomasyonu ve AI ajanları için gömülü Python (`rt.*`) korunur; oyun içi özel davranışlar **Lua + Rules v2 + PolicyBrain** üçlüsüyle yazılır.
2. **Arazi-Farkındalıklı `MapGenerator`:** Prosedürel harita/köy/arena/zindan üretiminin mevcut `TerrainNodesV2` ve `SurfaceQuery` yükseklik/biyom verilerine oturması.
3. **Çok Katlı Navigasyon (`NavMesh`):** Köprüler ve çok katlı bina içleri için 2.5D `NavGrid` üstüne isteğe bağlı çok-katmanlı `NavMesh` (Recast) yükseltmesi.
4. **Studio UI Faz 3 & Faz 4:** Tüm node editörlerinin (`Terrain`, `Material`, `AnimGraph`, `Simulation`, `Gameplay Rules`) tek standartta (`Canvas2D` + `NodeEditorChrome` + serbest node boyutlandırma) birleştirilmesi ve Fizik/Sim/Render/Terrain/Material/Audio panellerinin `UI::Authoring`'e geçirilmesi *(kullanıcı yönlendirmesi: tüm oyun motoru planları bittikten sonra en sona bırakıldı)*.

---

## 7. Oturum Devir Notu (2026-12-01 — Tamamlananlar & Sıradaki Oturum)

### Tamamlanan ve Canlı Doğrulananlar (Studio + Windows Player + Android uyumlu, `848/848` IPC, `735/735` Player TU temiz)
* **Studio UI Tasarım Sistemi Faz 1 + Faz 2:** `AuthoringKit`, `Canvas2D`, `ImagePreview`, `RayTrophiDockSpace_v4` (`right_dock_inset` ViewCube düzeltmesi), `EntityInspectorPanel`, `GameDesignUI`, `HudCanvasEditorUI`, `LogicNodeGraphUI`, `LiveSimDebuggerUI`, `OutlinerPanel` v2, `PrefabBlueprintPanel`, `IntentPaletteUI` v2.
* **Katman 1 — 2.5D Navigasyon (`GameNavigation`):** Terrain/Splat/Erozyon/Su farkındalıklı (`SurfaceQuery`), 1-hücre engel tamponlu, 8-yönlü A\* + string-pulling smoother + Player'da ilk tick otomatik bake (`game.navigation` / `rt.game.navigation`).
* **Katman 2 — Otonom NPC & Prosedürel Harita (`GameNpc` + `MapGenerator`):** Yerel ayak pivotlu, görüş konili, Jolt LOS raycast'li, engelli hücreden kaçış destekli `NpcAgent` (`game.npc`) + 24-köşeli keskin normalli, Terrain-uyumlu `arena|dungeon|village|obstacle_course` üreticisi (`blueprint.generate_map`).
* **Katman 3 — NPC Eğitimi & Canlı Sinir Ağı (`GameRl`):** Sıfır dış bağımlılıklı C++ `PolicyNetwork` MLP, 12-float gözlem (5 ışınlı engel tarayıcı), deterministik `game.rl` + `scripts/ai/raytrophi_gym_env.py` + `scripts/ai/train_npc_policy.py` + Studio içi tek tık `Quick Train (In-Studio)`.
* **Paket A & B:** 3D Viewport NavGrid (`+`/`x`) + NPC görüş konisi + A\* rota çizimi (`PlaytestDebugOverlay`), 1-tık `Create Playable Demo Scene`, sıfır bağımlılıklı Lua-tarzı runtime `GameScript` (`game.script`, locale-bağımsız `.` ondalık), 1-tık kanonik `Build Game` (`game.build_package` → `dist/RayTrophiPlayer`), ve ayrı `Game Editors → Map & NPC AI` paneli.

### Sıradaki Oturum İçin Öncelikler
1. **Birleşik Script Editörü (`Python (Studio)` | `Lua (Runtime)`):** Mevcut Python script editörünü dil seçici + hedef rozetiyle birleştirmek.
2. **Animasyonlu Demo `.rtp` Sahnesi Cilası:** `E:\3d model_arsiv\demo_oyun` karakterleriyle `6_characterMedium`'u dik kaydedip `controller.configure` ile oynanabilir yapmak, hayvan devriye noktalarını engel dışına yerleştirmek ve `Build Game` ile tam `dist/RayTrophiPlayer` paketi almak.
3. **Oyun Motoru Planları Bitince:** Studio UI Faz 3 (Tek Tip Node Editörü + serbest node boyutlandırma) & Faz 4.
