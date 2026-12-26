# Fauna model kaynak listesi (A1 → A2)

> **Durum:** **TASLAK 2026-12-23** — Yaşayan Dünya §4.0.8 **A1** ve §4.0.9 **A2** çıktısı. Hiçbir dosya indirilmedi; seçim kullanıcıya aittir. Yalnız CC0 ve CC-BY adaylar listelenir; NC (satışı yasak) lisanslı aday alınmaz. Görmediğimiz üçgen/klip/lisans bilgisi uydurulmaz.

## Özet ve kullanım kuralları

- **Ticari kullanım:** CC0 (kamu malı) atıfsız ticari kullanıma uygundur; CC-BY 4.0 atıf gerektirir.
- **Format hedefi:** glTF/GLB (rig'li + animasyonlu), V1 şeması (`model.path`, `model.scale`, `model.forward`, `model.clips`, `model.lod_distances_m`).
- **Sabit klip adları (G1):** `idle`, `walk`, `run`, `graze`, `rest`, `alert`, `fly`, `glide`, `swim`.
- **İndirme kuralı:** **Hiçbir model indirilmedi.**
- **Taranan ek kaynaklar (A2):** Quaternius (`quaternius.com/packs/`), KhronosGroup (`glTF-Sample-Assets`), Sketchfab (model sayfaları & üretici koleksiyonları: `almighty3d`, `Nestaeric`), itch.io (`Vuena`, `Gobkit`, `Zenthrall Games`), OpenGameArt, BlendSwap.

## 1. Memeliler (`assets/fauna/animals/`)

| Tür dosyası | Tür | Aday / Üretici | Bağlantı (model / paket sayfası) | Üslup | Lisans (sayfadan) | Üçgen | Klipler | Ticari / Not |
|---|---|---|---|---|---|---|---|---|
| `red_deer.json` | Kızıl geyik | *Ultimate Animated Animal Pack* (`Deer`/`Stag`) — Quaternius | https://quaternius.com/packs/ultimateanimatedanimals.html | düşük poligon | **CC0 1.0** | Sayfada tek tek belirtilmiyor | `Walk`, `Run`, `Gallop`, `Jump`, `Attack`, `Idle`, `Death` (12+ klip) | Ticari serbest, atıf gerekmez. glTF/GLB dahil |
| `roe_deer.json` | Karaca | *Ultimate Animated Animal Pack* (`Deer`, ölçekle) — Quaternius | https://quaternius.com/packs/ultimateanimatedanimals.html | düşük poligon | **CC0 1.0** | Sayfada tek tek belirtilmiyor | `Walk`, `Run`, `Gallop`, `Jump`, `Attack`, `Idle`, `Death` | Ayrı karaca modeli **yok**; geyik ölçeğiyle geçici aday |
| `wolf.json` | Kurt | *Ultimate Animated Animal Pack* (`Wolf`) — Quaternius | https://quaternius.com/packs/ultimateanimatedanimals.html | düşük poligon | **CC0 1.0** | Sayfada tek tek belirtilmiyor | `Walk`, `Run`, `Gallop`, `Jump`, `Attack`, `Idle`, `Death` (12+ klip) | Ticari serbest, atıf gerekmez. glTF/GLB dahil |
| `fox.json` | Tilki | *Fox* — PixelMannen / tomkranis / @AsoboStudio / @scurest (Khronos `glTF-Sample-Assets`) | https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Fox | düşük poligon | **Model: CC0** · **Rig/Anim: CC-BY 4.0** | Sayfada tek sayı yok (`.gltf` buffer'dan sayılmalı) | `Survey`, `Walk`, `Run` | Ticari serbest, **atıf gerekli**. Alternatif: Quaternius *Ultimate Animated Animal Pack* (`Fox`, CC0 1.0) |
| `boar.json` | Yaban domuzu | *War Boar, rigged four-legged walk cycle* — Almighty (`@almighty3d`) | Sketchfab model sayfası (arama sonucu: `War Boar, rigged four-legged walk cycle` — `@almighty3d`; doğrudan slug araç çıktısında yönlendirmeli geldiği için kullanıcı seçerken sayfadan kopyalamalı) | gerçekçi / oyun-hazır PBR | **CC-BY** (Sketchfab; üretici notunda CC0 sürüm bağlantısı) | **7.316** üçgen | Yerinde `Walk` döngüsü (37 kemikli rig) | **Atıf gerekli**. Yalnız yürüme klibi doğrulandı; `run`/`idle` için ek klip gerekir |
| `hare.json` | Yaban tavşanı | *PSX Woodland Wildlife – Free Sample* — Zenthrall Games (itch.io) | https://itch.io/games/free/tag-cc0 (üretici: `Zenthrall Games` — *PSX Woodland Wildlife*) | düşük poligon (PSX/retro) | **Doğrulanmalı** (itch.io paket sayfasındaki lisans) | Sayfada belirtilmiyor | Çoklu döngüsel animasyon (tavşan + sincap dahil) | Taranan kaynaklar: Quaternius (yok), itch.io (Zenthrall Games), OpenGameArt (yok), BlendSwap (bireysel teyit gerekli) |
| `squirrel.json` | Sincap | *PSX Woodland Wildlife – Free Sample* — Zenthrall Games (itch.io) | https://itch.io/games/free/tag-cc0 (üretici: `Zenthrall Games` — *PSX Woodland Wildlife*) | düşük poligon (PSX/retro) | **Doğrulanmalı** (itch.io paket sayfasındaki lisans) | Sayfada belirtilmiyor | Çoklu döngüsel animasyon (tavşan + sincap dahil) | Taranan kaynaklar: Quaternius (yok), itch.io (Zenthrall Games), Sketchfab (yalnız stilize maskotlar) |
| `bear.json` | Boz ayı | **yok** | — | — | — | — | — | Taranan ek kaynaklar: Quaternius (12'li pakette yok), itch.io (animasyonlu CC0/CC-BY doğrulanamadı), OpenGameArt (yok), BlendSwap (doğrulanamadı) |
| `mountain_goat.json` | Dağ keçisi | **yok** | — | — | — | — | — | Taranan ek kaynaklar: Quaternius (yok), itch.io (yok), Sketchfab (CC0/CC-BY rig'li+animasyonlu doğrulanamadı), OpenGameArt (yok) |

## 2. Kuşlar (`assets/fauna/birds/`)

| Tür dosyası | Tür | Aday / Üretici | Bağlantı (model / paket sayfası) | Üslup | Lisans (sayfadan) | Üçgen | Klipler | Ticari / Not |
|---|---|---|---|---|---|---|---|---|
| `owl.json` | Baykuş | *Free Rigged Low Poly Pets - 3 Animated Animals* — Vuena (itch.io) | https://itch.io/games/free/tag-cc0 (üretici: `Vuena`, baykuş + kedi + tilki) | düşük poligon | **CC0** (itch.io arama sonucu özeti; model sayfasında tekrar doğrulanmalı) | Sayfada belirtilmiyor | Çoklu animasyon (GLB/FBX uyumlu) | Ticari serbest (CC0 teyit sonrası). Ek kaynak: `Nestaeric` (*Snowy Owl* — ücretli/CC teyit gerekli) |
| `sparrow.json` | Serçe | **yok** (türe özel ücretsiz CC0/CC-BY doğrulanamadı) | https://sketchfab.com/Nestaeric/collections/birds (referans koleksiyon; her model ayrı lisanslı) | — | — | — | — | Taranan ek kaynaklar: Quaternius (yok), itch.io (yok), Sketchfab (`Nestaeric` *Eurasian Robin* ücretsiz indirilebilir örnek var, lisans sayfadan doğrulanmalı) |
| `crow.json` | Karga | **yok** | — | — | — | — | — | Taranan ek kaynaklar: Quaternius (yok), itch.io (yok), OpenGameArt (yok) |
| `hawk.json` | Şahin | **yok** | — | — | — | — | — | Taranan ek kaynaklar: Quaternius (yok), itch.io (yok), Sketchfab (`Nestaeric` *Harpy Eagle* referans; CC0/CC-BY doğrulanamadı) |
| `duck.json` | Ördek | **yok** | — | — | — | — | — | Taranan ek kaynaklar: Quaternius (*Farm Animal Pack* ve *Ultimate Animated Animal Pack* içinde ördek yok), itch.io (yok), OpenGameArt (yok) |

## 3. Balıklar (`assets/fauna/fish/`)

| Tür dosyası | Tür | Aday / Üretici | Bağlantı (model / paket sayfası) | Üslup | Lisans (sayfadan) | Üçgen | Klipler | Ticari / Not |
|---|---|---|---|---|---|---|---|---|
| `trout.json` | Alabalık | **yok** (türe özel CC0/CC-BY doğrulanamadı) | https://quaternius.com/packs/animatedfish.html (genel deniz türleri) · https://sketchfab.com/Nestaeric/collections/freshwater-fish | düşük poligon / gerçekçi | Quaternius **CC0 1.0**; Nestaeric model bazında doğrulanmalı | Sayfada belirtilmiyor | Quaternius: yüzme klipleri; Nestaeric: tür bazında | Quaternius *Animated Fish Pack* yalnız deniz türleri içeriyor (köpekbalığı, palyaço balığı vb.) |
| `carp.json` | Sazan | **yok** (türe özel CC0/CC-BY doğrulanamadı) | https://sketchfab.com/Nestaeric/collections/freshwater-fish | — | — | — | — | Taranan ek kaynaklar: Quaternius (yok), itch.io (yok), Sketchfab (`Nestaeric` koleksiyonunda tatlı su balıkları var, lisans/indirme tek tek kontrol edilmeli) |
| `minnow.json` | Küçük tatlı su balığı | **yok** (türe özel CC0/CC-BY doğrulanamadı) | https://quaternius.com/packs/animatedfish.html | düşük poligon | Quaternius **CC0 1.0** (genel balık paketi) | — | — | Şimdiki 6 parçalı prosedürel balık (`R7`) küçük boyutta yeterli |

## 4. Böcekler (`assets/fauna/insects/`)

Mevcut böcek türleri prosedürel/damga katmanını kullanmaya devam eder; V1 model şeması kapsamı dışındadır.
