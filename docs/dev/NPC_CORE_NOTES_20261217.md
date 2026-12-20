# NPC Çekirdeği — Tespit Notları (17 Aralık 2026)

> Amaç: `NPC_CORE_AND_TRAINING_ARCHITECTURE.md` geliştirmesinde atlanmaması gereken sorunlar.
> Etiketler: **[Canlı]** açık Player'da ölçüldü · **[Kod]** kod okunarak çıkarıldı, canlı doğrulanmadı.
> Ortam: Player, RoadValley.rtp, 13 NPC, oyuncu NPC'lerden ~67 m uzakta (11 `reduced`, 2 `full`).

## A. Faz 1'in (NpcBelief) kendi eksikleri — önce bunlar

| # | Sorun | Etiket | Öneri |
|---|---|---|---|
| A1 | Tahmini noktaya varınca `Scan`/`nearby_check` yine eski `d.evidence` (son görülen nokta) çevresinde dönüyor; NPC geriye, hedefin geldiği yöne bakabilir. `last_position` korunsun diye `evidence` değiştirilmedi. | [Kod] `GameNpcDecision.cpp` Scan bloğu | Karar kaydına ayrı `search_center` ekle; Scan/probe onu kullansın, `last_position` raporu aynı kalsın. |
| A2 | Bakış (glance) durumu status'ta görünmüyor; doğrulama yalnız konum farkından yapıldı. | [Canlı] | `belief.glancing` ve `glance_until_s` ekle. |
| A3 | Bakış, grup ihalesi penceresindeki (0,2 s) NPC'yi de durdurabilir; ihaleyi kazanıp yürüyecek üye kısa süre dönüp bekler. | [Kod] | Glance'ı `d.bid_at < 0` iken ver. |
| A4 | Şüphe FSM'yi ve `combat_or_alert` (GameNpc.cpp ~1597) hesabını sürmüyor; alert seviyesinde bile devriye dwell/tarama sürer. | [Kod] | Şüphe eşiklerini karar katmanına bağla (Faz 1b). |
| A5 | İpucu duvar/görüş hattına bakmıyor, yalnız yarıçap. Ses ise duvardan 0,55 çarpanı alıyor. | [Kod] | `emit_clue` için opsiyonel LOS veya duvar çarpanı. |
| A6 | `Sleep` kademesindeki NPC güncellenmiyor; 10 s'lik ipucu ömrü içinde yakınlaşırsa kaçırıyor. | [Kod] | Uyanışta bekleyen ipuçlarını bir kez uygula. |
| A7 | `beliefs` haritası yalnız `resetNpcBelief` ile temizleniyor; silinen/ölen varlık kayıtları kalıyor. | [Kod] | Ölü/olmayan varlığı `tick` sonunda buda (`decisions` haritasında da aynı). |
| A8 | `max_team` yalnız büyüyor; sahnede sonradan eklenen üye moral hesabını bozar. | [Kod] | Grup başına başlangıç boyutu, grup değişince sıfırla. |
| A9 | Duyma kaynaklı şüphe `kHearingEventCooldownS` ve "en yüksek tek ses" yüzünden seyrek güncelleniyor; art arda adımlar tek olay sayılıyor. | [Kod] `GameNpcPerception.cpp` ~456-520 | Ayrı bir ses-yoğunluğu biriktirici düşün. |
| A10 | `GameNpc.cpp` 2019 satır (kural: 2000 üstüne özellik eklenmez). Faz 1 bağlantısı +15 satır. | [Kod] | Sonraki fazlarda yalnız çağrı eklensin; belief çağrısını küçük bir yardımcıya taşı. |

## B. Hiyerarşi ve görev dağılımı (RoadValley'de fiilen etkisiz)

| # | Sorun | Etiket |
|---|---|---|
| B1 | 10 SWAT'ın tamamı `npc_duty:patrol` → grup `perimeter`. `routeOnly()` üyeler ihaleyi bırakıyor (`release`) ve boşalan postu devralamıyor (`NpcDutyTeam.h` ~178). Sonuç: lider/vekil seçilse de **davranışa neredeyse hiç yansımıyor**; yalnız `defend_sector` çalışıyor. | [Kod] + [Canlı] (10 üye `maintain_sector`, `duty=patrol`) |
| B2 | Lider/üye ölümü anında bilinir (`rec.health.dead`), telsiz/görüş gecikmesi yok. | [Kod] |
| B3 | Grup `npc_group:` etiketi iki yerde ayrı ayrı çözülüyor (`GameNpcDecision.cpp` ~126 ve `NpcGroupTags`). Ayrışma riski. | [Kod] |
| B4 | Responder sınırı sabit: ≥6 canlıda 2, aksi 1. Tehdit sayısı veya yön dikkate alınmıyor. | [Kod] |
| B5 | Tüm ihale mantığı yalnız ses için. Görüş kaybı, kayıp arkadaş, ceset gibi tetikleyiciler panoya düşmüyor. | [Kod] |
| B6 | Doktrin/kuvvet oranı kavramı yok; 10 → 3 kişiye düşen ekip aynı devriyeyi sürdürür. | [Kod] |

## C. Eğitim sistemi (GameRl)

| # | Sorun | Etiket |
|---|---|---|
| C1 | Hiçbir NPC'de policy yok: `game.rl status` → `attached_policies: {}`. Policy yalnız RAM'de, `.rtp`'ye yazılmıyor. | [Canlı] |
| C2 | Gözlemde hedef/oyuncu yönü yok: `player_feet` kullanılmıyor (`(void)player_feet`), `has_target_sight` tek bit. Policy yalnız "gittiği hedefi" görür. | [Kod] `GameRl.cpp` ~262 |
| C3 | Eğitici her adayı aynı tohumla (`args.seed`) ve tek bölümle değerlendiriyor. Gürültülü ödülle tek rollout üzerinden kabul/ret → aşırı uyum ve şanslı adaylar. | [Kod] `train_npc_policy.py` ~105 |
| C4 | Eğitim ortamı FSM, Jolt kapsülü, crowd ve whisker'ı atlıyor; sahada politika bunlarla birlikte çalışacak (sim-gerçek farkı). | [Kod] |
| C5 | Policy bağlıyken A* ve patrol hedefi yerine doğrudan ileri/dönüş uygulanıyor; engelde takılma ve uzun yol hedefi için güvenlik ağı yok. | [Kod] `GameNpc.cpp` ~1620 |
| C6 | Başarı ölçütü yalnız hedefe varış. Taktik doğruluk (yığılma, sektör boşluğu, tepki süresi) ölçülmüyor. | [Kod] |

## D. Test ve altyapı

| # | Sorun | Etiket |
|---|---|---|
| D1 | `check_npc_duty.py` (hem varsayılan hem `--live`) `RoadValley.rtp: embedded texture mismatch` ile düşüyor. Referans olarak `local_assets/RoadValley_archive_20261216/RoadValley.rtp` kullanılıyor; aktif sahne arşivden ayrışmış. NPC koduyla ilgisiz, ama NPC test paketini kırmış gösteriyor. | [Canlı] |
| D2 | Çok ajanlı senaryo testi yok (lider düşmesi, çift uyaran, görüş kaybı). Mevcut testler tek NPC okuma veya tek ses. | [Kod] |
| D3 | Studio pipe'ı kapalıydı; testlerin çoğu `--player` bayrağı ister, varsayılan pipe Studio. `roadvalley_npc_*.py` betiklerinin hepsi aynı varsayımı yapıyor mu kontrol edilmeli. | [Canlı] |
| D4 | `swat_guard_indoor` 8 sn'de 0,00 m: `idle`, `start=valid`. Beklenen (sabit nöbetçi) ama patrol waypoint'siz olduğu için hiç hareketi test edilemiyor. | [Canlı] |

## E. Konum / başlangıç

| # | Sorun | Etiket |
|---|---|---|
| E1 | `ss_sentry` `start_status = no_safe_start`: 7 halkalık (≈2,45 m) güvenli başlangıç araması başarısız. NPC yine de 8 sn'de 2,39 m yürüdü, yani kilitli değil ama başlangıç konumu bir engel/kalabalık yarıçapı içinde. `ss_sentry_east` `recovered`. | [Canlı] |
| E2 | `sim_lod`: `crowd_rejected_probes: 1`, `stuck_agents: 0`. Şimdilik sorun yok; ama oyuncu uzakken ölçüldü. Yakın mesafe/dar geçit için `roadvalley_passage.py` yeniden çalıştırılmadı. | [Canlı] |

## F. Doğrulanan çalışan şeyler

- `belief` 13/13 NPC'de geliyor, şema geçerli (`check_npc_belief.py --player`). [Canlı]
- `emit_clue`: şüphe 0,00 → 0,37 (ss_sentry); yanlış `position` için anlamlı hata. [Canlı]
- Devriye NPC'si (swat_guard_outdoor_05) ipucundan sonra ≈2,4 sn durup devam etti. [Canlı]
- Şüphe doğal olarak ≈3 sn'de 0,42 → 0 düşüyor (`decay 0.12/s` ile uyumlu). [Canlı]

## Önerilen sıra

1. **A1, A2, A3** (Faz 1 düzeltmeleri, küçük).
2. **B1** (hiyerarşiyi gerçekten etkili kılan en büyük kaldıraç) + **A4**.
3. **D1** (test paketini yeşile döndür; yoksa regresyon görünmez).
4. **B2, B5, B6** (gecikmeli kayıp farkındalığı, görev panosu).
5. **C2, C3, C6** eğitimi taktik katmana taşımadan önce.
