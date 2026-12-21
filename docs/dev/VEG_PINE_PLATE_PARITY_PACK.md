# `pine/plate` Profil Tamamlama ve Parite Paketi (Parti 11)

> **Durum:** Bağımsız veri paketi hazır (2026-12-21). Mevcut fixture'lar **yeniden üretilmedi**.
> **Veri paketi:** [pine_plate_parity_pack.json](../../tests/vegetation_fixtures/pine_plate_parity_pack.json)
> **Kapsam:** `Aleppo Pine` + 6 `pine/plate` adayı (`Chinese Pine`, `Slash Pine`, `Japanese Red Pine`, `Japanese White Pine`, `Limber Pine`, `Virginia Pine`). Katalog, üretilen `.inl`, çekirdek C++, shader ve UI dosyalarına dokunulmadı.

---

## 1. Mevcut C++ Kodunda Yakalanan 4 Ortak Eksik / Risk

| # | Konum | Bulgu | Etkilenen Türler |
|---|---|---|---|
| **1** | `TreeProfiles.h:39-43` | `pineShoot()` yardımcısı **`pairs = 8` ve `tuft = 2`** değerlerini sabitliyor | **5 / 6 aday** (`Slash`, `Japanese Red`, `Japanese White`, `Limber`, `Virginia`) |
| **2** | `PttGrow.cpp:279` | `crown ? crown->forkStart : ...` doğrudan `crown->forkStart` kullanıyor; upstream'de `forkStart = null` olan türler çam yedeği **`0.17`** almalı (`0.0` değil!) | **6 / 6 aday** (`Aleppo` hariç hepsi) |
| **3** | `tests/vegetation_fixtures/` | `aleppo_pine_seed1.{recipe,summary}.json` var, ancak **`seed 7` ve `seed 42`** fixture'ları repoda yok | `Aleppo Pine` |
| **4** | `PttGrow.cpp:237-239` | `crown->tiers > 0` kodu mevcut, ama henüz hiçbir aktif / aday türde `tiers = 5..6` paritesi sınanmadı | `Japanese Red/White`, `Limber`, `Virginia` |

## 2. Seed `1 / 7 / 42` Durum ve Engel Tablosu

| Sıra | Tür | `tiers` | `pairs` / `tuft` | `forkStart` | `aleppoPlates` | Seed Durumu | Neden Bekliyor? |
|---:|---|---:|---|---|---|---:|---|
| 0 | **Aleppo Pine** | 0 | `8` / `2` | `0.74` | `true` | `1` var (`7, 42` yok) | `#ifdef RT_VEG_CANDIDATES` arkasında; seed 7/42 fixture eksik |
| 1 | **Chinese Pine** | 0 | `8` / `2` | `null → 0.17` | `false` | `1, 7, 42` hazır | `TreeProfiles.h`/preset kaydı + `forkStart=null` yedeği |
| 2 | **Slash Pine** | 0 | **`7`** / `2` | `null → 0.17` | `false` | `1, 7, 42` hazır | `pairs=7` parametresi + `forkStart=null` yedeği + `1.13` tavan doğrulaması |
| 3 | **Japanese Red Pine** | 6 | **`9`** / `2` | `null → 0.17` | `false` | `1, 7, 42` hazır | `pairs=9` + `forkStart=null` + `tiers=6` paritesi |
| 4 | **Japanese White Pine** | 6 | **`10`** / **`5`** | `null → 0.17` | `false` | `1, 7, 42` hazır | `pairs=10, tuft=5` + `forkStart=null` + `tiers=6` paritesi |
| 5 | **Limber Pine** | 5 | **`7`** / **`5`** | `null → 0.17` | `false` | `1, 7, 42` hazır | `pairs=7, tuft=5` + `forkStart=null` + `tiers=5` paritesi |
| 6 | **Virginia Pine** | 5 | **`9`** / `2` | `null → 0.17` | `false` | `1, 7, 42` hazır | `pairs=9` + `forkStart=null` + `tiers=5` paritesi |

## 3. Codex İçin En Küçük Açılım Yolu (3 → 10 Ağaç)

1. `TreeProfiles.h`: `pineShoot()` imzasına `int pairs = 8, int tuft = 2` ekle.
2. `PttGrow.cpp:279`: `crown->forkStart` yalnızca pozitif/tanımlıysa kullanılsın (`null` → çam için `0.17`).
3. `pine_plate_parity_pack.json` içindeki `crown`, `pineShoot`, `bark` değerleriyle sırayla **Aleppo Pine** → **Chinese Pine** → **Slash Pine** → 4 katmanlı çamı aç (`3 → 10` aktif ağaç; mevcut `English Oak`, `Scots Pine`, `Weeping Willow` parite kapısı bozulmadan korunur).
