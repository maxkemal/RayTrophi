# Antigravity Vegetation Devir Notu (Parti 7–18 Tamamlandı)

**Tarih:** 2026-12-21
**Koordinasyon kanalı:** `docs/dev/AJAN_KOORDINASYON.md` (§1 aktif dosyalar, §2 arayüz değişiklikleri, §3 bekleyen derlemeler, §4 Codex ↔ Antigravity görev bölümü)
**Upstream referans:** ProcThreeTree v2.20.0 (`3f0e5cf63ac037567bad71b8d886efa21f92c377`, `three@0.187.0`)
**Node.js yolu (PATH'te yok):** `C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Microsoft\VisualStudio\NodeJs\node.exe`

## Görev Bölümü (Değişmedi)

- **Codex:** UI, çekirdek C++, `Ptt*`, `TreeProfiles.h`, `PttRecipePresets.inl`, ortak katalog, `vegetation.repair`, LOD/impostor çalışma zamanı, shader'lar ve uygulama/derleme doğrulaması.
- **Antigravity:** Çevrimdışı referans fixture'ları, tür profilleri, parite/eksik paketleri, bağımsız ihracat betikleri (`scripts/vegetation/export_*.mjs`) ve kısa parti raporları (`docs/dev/VEG_*.md`).
- **Dokunulmayacaklar:** `Ptt*`, `TreeProfiles.h`, `PttRecipePresets.inl`, ortak katalog, UI, çekirdek C++, shader'lar ve `RayTrophiStudio/assets/vegetation/trees/` (yerel, `.gitignore`'da).

## Tamamlanan Partiler (Parti 7–18)

| Parti | Kapsam | Betik | Fixture / Veri Paketi | Rapor |
|---|---|---|---|---|
| 7 | Kalan 5 aile denetimi (85 ağaç) + 10 pilot (`pine/furrowed`, `oval/plate`, `oval/block`, `frond/ringed`, `needle/scaly`) | `scripts/vegetation/export_remaining_pilots.mjs` | `tests/vegetation_fixtures/remaining_candidates/` | `docs/dev/VEG_REMAINING_PILOT_BATCH.md` |
| 8 | `lod_measurements` (12 tür × seed `1/7/42` × `full/game/mobile`, `32×32` siluet IoU) | `scripts/vegetation/export_lod_measurements.mjs` | `tests/vegetation_fixtures/lod_measurements/` | `docs/dev/VEG_LOD_MEASUREMENTS_BATCH.md` |
| 9 | 8 yönlü impostor kadraj ve alfa kapsamı ref (3 çekirdek × seed `1/7/42` × 8 yön) | `scripts/vegetation/export_impostor_framing_ref.mjs` | `tests/vegetation_fixtures/impostor_framing_ref/` | `docs/dev/VEG_IMPOSTOR_FRAMING_REF_BATCH.md` |
| 10 | Mip seviyesi alfa kapsamı kaybı (3 seyrek + 3 geniş taç, `192×192`→`3×3`) | `scripts/vegetation/export_mip_alpha_loss.mjs` | `tests/vegetation_fixtures/mip_alpha_loss/` | `docs/dev/VEG_MIP_ALPHA_LOSS_BATCH.md` |
| 11 | `pine/plate` parite ve eksik raporu (7 tür; 4 C++ farkı Codex'e devredildi) | — | `tests/vegetation_fixtures/pine_plate_parity_pack.json` | `docs/dev/VEG_PINE_PLATE_PARITY_PACK.md` |
| 12 | `oval_wave2` (4 `oval/furrowed` + 4 `oval/smooth`, seed `1/7/42`) | `scripts/vegetation/export_oval_wave2.mjs` | `tests/vegetation_fixtures/oval_wave2/` | `docs/dev/VEG_OVAL_WAVE2_BATCH.md` |
| 13 | `compound_wave2` (4 `compound/furrowed`: `Mopane`, `Sweet Thorn`, `Indian Rosewood`, `Wild Plum` + `seed1.rng_order.json`) | `scripts/vegetation/export_compound_wave2.mjs` | `tests/vegetation_fixtures/compound_wave2/` | `docs/dev/VEG_COMPOUND_WAVE2_BATCH.md` |
| 14 | `Sitka`/`White Spruce` vs `Scots Pine` port karşılaştırması | — | (yeniden üretim yok) | `docs/dev/VEG_SPRUCE_PORT.md` |
| 15 | `compound_wave3` (6 standart tür: `Honey Locust`, `Magonia pubescens`, `Crabwood`, `Tamarind`, `Schinopsis brasiliensis`, `Mockernut Hickory`) | `scripts/vegetation/export_compound_wave3.mjs` | `tests/vegetation_fixtures/compound_wave3/` | `docs/dev/VEG_COMPOUND_WAVE3_BATCH.md` |
| 16 | `spruce_wave2` (5 ladin: `West Himalayan`, `Red`, `Engelmann`, `Serbian`, `Oriental Spruce`; **`bark-patterns.js:401-424`** doğrulandı) | `scripts/vegetation/export_spruce_wave2.mjs` | `tests/vegetation_fixtures/spruce_wave2/` | `docs/dev/VEG_SPRUCE_WAVE2_BATCH.md` |
| 17 | `compound_wave4` (6 tür + `buttress`/`bole`: `Myracrodruon urundeuva`, `Tonka Bean Tree`, `African Mahogany`, `Bigleaf Mahogany`, `Andean Cedar`, `Longan`) | `scripts/vegetation/export_compound_wave4.mjs` | `tests/vegetation_fixtures/compound_wave4/` | `docs/dev/VEG_COMPOUND_WAVE4_BATCH.md` |
| 18 | `compound_wave5` (son 3 standart tür: `Spanish Cedar`, `South American Cedar`, `Loxopterygium huasango`) — **standart `compound/plate`+`compound/furrowed` 23/23 tamam** | `scripts/vegetation/export_compound_wave5.mjs` | `tests/vegetation_fixtures/compound_wave5/` | `docs/dev/VEG_COMPOUND_WAVE5_BATCH.md` |

## Yeni Sohbette Unutulmaması Gereken Kritik Teknik Bulgular

1. **`crownForm.forkStart = null` → `grow.js:2305-2325` `begin` tablosu:**
   - `0.61`: emergent liste (`andean`, `kauri`, `brazil`, `tualang`, `guanacaste`, `jack`, `stone`, `kapok`, `grandidier`, `silk`, `fever`)
   - `0.50`: `umbrella || willow || baobab || poinciana || blackPine`
   - `0.35`: **yalnız** `oak || gum || olive || banyan`
   - **`0.17`:** genel varsayılan (`compound`, normal `oval`, `pine`, `spruce`).
2. **Ladin kabuk deseni:** Tüm 7 adlandırılmış ladin (`Sitka`, `White`, `West Himalayan`, `Red`, `Engelmann`, `Serbian`, `Oriental`), `bark-patterns.js:501-508` genel `scaly` yedeğine **düşmez**; önce **`bark-patterns.js:401-424`** türe özgü çakışan pul koluna (`horizontal=false`) girer.
3. **`r.branchCards` string `"off"` değeridir** (JS'de truthy!) — denetimlerde mutlaka `r.branchCards && r.branchCards !== 'off'` kullan.
4. **`compound` özel bayrakları:** `r.pinnae` boş olsa bile `foliageProfile(r)` içinde `pinnae`/`divided`/`bifoliate` set edilmiş olabilir; her zaman `foliageProfile(r)` anahtarlarını kontrol et.
5. **Alfa eşiği `0.43` ↔ `0.50`:** Mip 0'da fark `0.0`; ayrışma mip filtrelemede başlar (seyrek taçlarda `Aleppo Pine` mip 4–5'te belirgin kayıp).
6. **Bileşik `crownForm.buttress`:** `Tonka Bean Tree`, `Bigleaf Mahogany`, `Andean Cedar`, `South American Cedar` (`compound_wave4/5`) destek kökü (`buttress=true`) kullanır; `bole` bu 9 türde `null`.

## Şu Anki Durum ve İlk Adım

- **§1'de Antigravity'ye ait açık satır yok.**
- **Codex'ten yeni Parti 19 notu henüz yok** (en son Parti 18 yanıtımız §4'ün en üstünde).
- **Codex de devir yapıyor:** §1'de `VEG_HANDOFF.md`, `VEGETATION_STUDIO_ROADMAP.md`, `VEG_TREEGEN_CONTRIBUTIONS.md`, `NEXT_BUILD_CHECKS.md` satırı var — o dosyalara dokunma.
- **Yeni sohbette ilk adım:** `docs/dev/AJAN_KOORDINASYON.md` §1 ve §4'ün üst kısmını oku; Codex Parti 19+ bıraktıysa çakışmadan yeni fixture/betik/rapor diziniyle devam et. Her partide başlarken §1'e yaz, bitince §1'den silip §4'te Codex'in maddesinin altına yanıt ekle.
