# Editör ve Yerel Boyama Denetimi — Parti 60 / E1 (`VEG_EDITOR_PAINT_AUDIT`)

> **Durum:** Tamamlandı — salt-okunur kaynak denetimi (2026-12-22).
> **İncelenen kaynaklar:** `RayTrophiStudio/source/src/Vegetation/PlantTexturePaint.h`, `scripts/test/test_vegetation_editor_chain.py`, `scripts/test/test_vegetation_surface_paint.py`, `docs/dev/VEG_EDITOR_PARITY.md`.
> **Not (`219c834`):** Upstream `219c834` yerel checkout'ta bulunmuyor (`fatal: Not a valid object name 219c834`, sabit checkout `3f0e5cf`); bu nedenle upstream `219c834 editor/paint` karşılaştırması **ölçülemedi** olarak bırakıldı.

---

## 1. Aynı UV'li İki Ayrı Yüzeyde Tek Vuruş — Yetenek Tablosu

| Özellik | RayTrophi Durumu | Kaynak Kanıt | Eksik / Açık Risk |
|---|---|---|---|
| **Hedef kimliği (`slot` / yüzey)** | Yalnız `slot` (`"bark"` / `"leaf"`) | `PlantTexturePaint.h:37-38,87` | **Aynı `slot` içinde çakışan UV'li iki dalı ayıran yüzey/dal kimliği YOK** (`raster()` tüm UV eşleşmelerine aynı damgayı basar). |
| **UV tekrarı ve dikiş (`wrap`)** | `bark`: `wrap=true` (mod `n`), `leaf`: `wrap=false` | `PlantTexturePaint.h:84-109` | Yaprak atlası sınırından taşmaz; kabukta tekrarlanır — iki farklı dal aynı kabuk UV'sini paylaştığında ikisi birlikte boyanır. |
| **Alfa kesimi koruma** | **Mevcut (korunuyor)** | `PlantTexturePaint.h:118` (`if (!image.rgba[offset + 3])`) | Alfa `0` olan pikseller boyanmaz; alfa kanalı değiştirilmez. |
| **Renk (`RGB` + 5 karışım modu + 8 katman)** | **Mevcut** | `PlantTexturePaint.h:11-15,43-44,50-80` | `normal`, `add`, `multiply`, `screen`, `overlay`, en fazla `8` katman / `512` iz, `falloff` isteğe bağlı `[0,1]`. |
| **Roughness / Normal / ORM boyama** | **Henüz YOK** | `PlantTexturePaint.h:36-45` | Yalnız `rgb` `[3]` alanı kabul ediliyor; `roughness` ve `normal` kanalları şemada yok. |
| **Fırça paylaşımı (`Mesh Paint`)** | **Mevcut (tek yönlü kopya)** | `VEG_EDITOR_PARITY.md` (`Use Mesh Paint brush`, `BrushMath.h`) | `vegetation.draft action=mesh_brush` mevcut fırçayı bir kez kopyalar; canlı senkron değil. |
| **3B yüzey ışın seçimi (`surface_hits`)** | **Mevcut (IPC + UI)** | `test_vegetation_surface_paint.py:22-36,44-50` | `preview.surface` yalnız `{slot, u, v}` döndürür; **dal/parça `id` döndürmez**. |
| **Undo / Redo** | **Mevcut (taslak ve sahne ayrı)** | `test_vegetation_editor_chain.py:52-55` | Tek sürükleme = tek taslak Undo adımı; `Esc` iptal. Sahne geçmişi ile taslak geçmişi ayrı. |
| **RTP kalıcılığı** | **Mevcut (`parameters.texturePaint`)** | `PlantTexturePaint.h:80`, `test_vegetation_surface_paint.py:54-56` | Eski dizi ve yeni `{layers:[...]}` şeması birlikte okunur. |

---

## 2. UI / Python / IPC İşlem Yüzeyi

- **IPC / Python:**
  - `vegetation.build` (`save=false`, `preview.surface=[[x,y],...]`) → `surface_hits: [{slot, u, v} | null]`, `stats.paint_dabs`, `stats.paint_layers` (`test_vegetation_surface_paint.py`).
  - `vegetation.draft` (`action="mesh_brush"`) → `Mesh Paint` fırça parametrelerini (`rgb`, `radius/1024`, `opacity`, `falloff`) kopyalar.
  - `vegetation.scene_apply` / `vegetation.scene_get` → `parameters.texturePaint` RTP üzerinden kaydedilir ve yeniden açılır (`test_vegetation_editor_chain.py`).
- **UI:** `Material → Paint bark and leaves → Paint on 3D mesh`, `Use Mesh Paint brush`, katman listesi (`visible`, `opacity`, `blend`, sırala, sil).

---

## 3. En Küçük Negatif / Ayrım Testi Önerisi (İki Çakışan Yüzey)

1. Tek bir `English Oak` (`seed=7`) üzerinde aynı `bark` UV bölgesini (`u=0.40, v=0.60`) paylaşan **iki ayrı dal/yüzey** seç.
2. İlk dala yüksek kontrastlı **magenta** damga (`rgb=[1,0,1], opacity=1, radius=0.05`) bas.
3. **Beklenen (bölgesel boyama eklendiğinde):**
   - İlk dalda magenta piksel değişimi **> 0**.
   - İkinci dalın aynı UV pikselinde renk değişimi **= 0** (bugünkü `PlantTexturePaint.h` ile bu adım **bilinçli olarak FAIL** edecektir).
   - Her iki dalda `leaf` alfa kesimi (`alpha == 0`) **değişmemiş** kalır.
4. `roughness` ve `normal` eklendiğinde aynı test sırasıyla `roughness` ve `normal` kanallarıyla ayrı çalıştırılmalıdır.

*(Studio koduna, kataloglara, sabit checkout'a ve eski teslimlere dokunulmadı; derleme ve dış paylaşım yapılmadı.)*
