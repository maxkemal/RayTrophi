# Oyun-Bağımsız NPC Çekirdeği ve Eğitim Sistemi Mimarisi

> **Durum:** Tasarım Belgesi (Onay Bekliyor) · **Tarih:** 2026-12-17  
> **Kapsam:** `include/Game/`, `src/Game/`, `Api/RtApiGame`, `scripts/ai/`, `MapNpcAuthoringPanel`  
> **İlke:** `docs/dev/GAME_MODULE_BOUNDARY.md` uyarınca %100 oyun-bağımsız çekirdek; mevcut `RoadValley.rtp` ve gelecek tüm oyun türleri (taktik aksiyon, gizlilik, hayatta kalma, kasaba/yaşam simülasyonu) için ortak temel.

---

## 1. Yönetici Özeti ve Mevcut Teşhis

RayTrophi'nin `include/Game/` ve `src/Game/` altındaki mevcut NPC yığını zaten oyun-bağımsızdır ve güçlü bir alt katmana sahiptir (2.5D A* + fine sub-grid, Jolt kapsül + whisker + `NpcCrowd` kaçınma, 3D engelli işitme, atmosfer etkisi, 3 kademeli SimLOD, `NpcDutyTeam` temel hiyerarşisi).

Buna karşın mevcut **NPC Eğitim Sistemi (`GameRl`)** ile **karar/takım çekirdeği** arasında yapısal bir kopukluk vardır:

| Katman | Mevcut Durum | Temel Kısıt |
|---|---|---|
| **Eğitim (`GameRl` + `train_npc_policy.py`)** | 12 girdi → 2 çıktı (`[move, turn]`), tek ajan, Gaussian hill-climbing, RAM-only policy. | Yalnızca düşük seviye direksiyon eğitiyor; A* ve taktiği baypas ediyor. RoadValley'de hiçbir NPC'de aktif değil; `.rtp`'ye kaydedilmiyor. |
| **Sezgiler (`GameNpcPerception`)** | Anlık görüş + 3D ses + hava + tek `evidence` noktası. | Kademeli şüphe birikimi, hız/yön kestirimi, çoklu tehdit hafızası, çevresel anormallik (ceset, açık kapı, kırık obje, telsiz sessizliği) ve moral/stres yok. |
| **Görevler (`GameNpcDecision`)** | Sabit 8 fazlı FSM (`Duty`, `Command`, `Track`, `Inspect`, `Scan`, `Return`, `FaceHome`, `Cover`). | Çakışan öncelikleri tartamıyor; yeni davranış eklemek sabit if/else zincirini kırılganlaştırıyor; kesintiden sonra görev devamı (resume) sınırlı. |
| **Görev Dağılımı (`Assignment` + `NpcDutyTeam`)** | Grup başına tek 0.2s ses ihalesi, sabit responder limiti (`>=6 ? 2 : 1`). | Gerçek takım görev panosu yok; tamamlayıcı roller (`suppress` + `flank` + `overwatch`) ve gerçekçi iletişim gecikmesi yok. |
| **Hiyerarşi (`NpcDutyTeam`)** | `alive / leader / rank / id` sıralaması, anında lider/vekil terfisi, boşalan post devri. | Telepatik/anlık ölüm bilgisi; kuvvet azalınca doktrin daraltma yok; `routeOnly()` (`npc_duty:patrol`) RoadValley'deki 10 SWAT'ın tamamında post devralmayı fiilen kilitliyor. |

**Temel Sonuç:** Mevcut oyunlardaki NPC'lerin daha doğru davranması için eğitim sistemini direksiyon katmanında büyütmek yerine, **sezgi + görev + görev dağılımı + dinamik hiyerarşi çekirdeğini** yükseltmek ve eğitim sistemini **taktik/utility ağırlık optimizasyonu + çok-ajanlı senaryo doğrulama** katmanına taşımak gerekir.

---

## 2. Mimari Prensipler ve Kısıtlar

1. **Oyun-Bağımsızlık:** Çekirdek hiçbir oyun adı, düşman tipi veya sahne kimliği bilmez. Tüm farklılıklar veri odaklı `NpcBehaviorProfile` + tag/bileşen parametreleriyle ifade edilir.
2. **Geriye Dönük Uyumluluk:**
   - Mevcut `RoadValley.rtp` NPC tanımları, `npc_group:*`, `npc_rank:*`, `npc_leader`, `npc_duty:*` etiketleri ve mevcut test sözleşmeleri (`check_npc_duty.py`, `roadvalley_npc_response.py`) kırılmadan çalışmaya devam eder.
   - `GameRl` mevcut 12-girdili `steering_v1` policy biçimini desteklemeye devam eder; eksik/uyumsuz policy'de güvenli fallback uygulanır.
3. **Dosya Boyutu ve Artımlı Derleme:**
   - `GameNpc.cpp` (2004 satır) yeni özellik kodu almaz; yalnızca ince çağrı bağlantıları eklenir.
   - Yeni mantık odaklanmış, küçük başlık/kaynak çiftleri olarak `src/Game/` altına yazılır (`NpcBelief.{h,cpp}`, `NpcBehaviorProfile.{h,cpp}`, `NpcTaskBoard.{h,cpp}`, `NpcSquadCommand.{h,cpp}`, `NpcTrainingArena.{h,cpp}`).
   - Yaygın dahil edilen header'lara (özellikle `GameComponents.h`, `GameNpc.h`) dokunma minimumda tutulur; geçiş verileri dahili runtime haritalarında veya opsiyonel JSON profil referansında yaşar.
4. **Tek Kaynak (UI / Script / IPC):** Tüm yeni okuma/yazma işlemleri `rtapi::gameNpcCommand` ve `rtapi::gameRlCommand` üzerinden geçer; UI ve Python betikleri doğrudan bu servisi kullanır.
5. **PC-First + Android Taşınabilirlik:** Tüm yeni katmanlar saf C++ ve `NpcSimTier` (`Full`/`Reduced`/`Sleep`) ile uyumlu çalışır; `Reduced` modda seyreltilmiş frekansta, `Sleep` modda sıfır maliyetle kalır.

---

## 3. Hedef Katmanlı Mimari

```mermaid
flowchart TD
    P["Katman 1: Algı & Çevre\n(GameNpcPerception: Görüş, 3D İşitme, Hava)"] --> B["Katman 2: Sezgi & İnanç\n(NpcBelief: Şüphe 0..1, Tehdit Hafızası, Anormallikler, Moral/Stres)"]
    B --> C["Katman 3: Takım & Dinamik Hiyerarşi\n(NpcSquadCommand: Gecikmeli Kayıp Keşfi, Terfi, Doktrin Değişimi)"]
    C --> T["Katman 4: Görev Panosu & Utility Karar\n(NpcTaskBoard + NpcUtilityDecision: Auction Atama, Kesilebilir Görev Yığını)"]
    B --> T
    PR["NpcBehaviorProfile\n(Veri Odaklı Profil + Opsiyonel Eğitilmiş Ağırlıklar)"] --> B
    PR --> T
    T --> L["Katman 5: Taktik, Locomotion & Animasyon\n(GameNpcTactics, NpcSafety, NpcInjury, GameNavigation, NpcCrowd)"]
    TR["Katman 6: Eğitim & Senaryo Doğrulama\n(GameRl v2 + NpcTrainingArena: Taktik Policy / Utility Tuning + Çok-Ajanlı Benchmark)"] -. "Profil / Policy Üretir" .-> PR
```

---

## 4. Detaylı Modül Tasarımı

### 4.1. Katman 2 — Sezgi ve İnanç (`NpcBelief.{h,cpp}`)

Anlık sensör verisini ham boolean (`visible`, `heard`) olarak doğrudan FSM'ye vermek yerine, her NPC için geçici bir **inanç durumu (`NpcBeliefState`)** tutulur:

- **Kademeli Şüphe (`suspicion`: `0.0 .. 1.0`):**
  - Görüş mesafesi, FOV merkezine yakınlık, atmosfer `sight_scale`, hedef hareket hızı ve ses şiddetine göre yükselir; uyaran kesilince `decay_rate` ile düşer.
  - Eşikler (`NpcBehaviorProfile` üzerinden ayarlanır):
    - `0.00 - 0.25`: `Calm` (normal görev)
    - `0.25 - 0.60`: `Curious` (kafa çevirme / yavaşlama / yerel tarama)
    - `0.60 - 0.85`: `Alert` (aktif araştırma / takım uyarısı)
    - `0.85 - 1.00`: `Combat` (angajman / takip / taktik)
- **Çoklu Tehdit Hafızası (`StimulusMemory`, ajan başına sabit 4 slot):**
  - `pos`, `est_velocity` (son 2-3 gözlemden tahmin edilen kaçış vektörü), `confidence` (`0..1`), `kind` (`vision | sound | clue | comms`), `observed_at_s`.
  - Görüş kaybolduğunda ajan yalnızca son noktaya değil, `pos + est_velocity * predict_horizon_s` boyunca yürünebilir (NavGrid) en makul noktaya da bakış/arama üretir.
- **Çevresel Anormallik İpuçları (`WorldClue`):**
  - Oyun-bağımsız olaylardan beslenir: `npc.died` (görüş hattında düşen arkadaş), `door.opened` (beklenmeyen kapı değişimi), `fracture.broken`, `npc.ignited`, `comms_lost` (takım arkadaşından uzun süre sinyal yok).
  - Her ipucu şüpheyi artırır ve `StimulusMemory` slotu açar.
- **İç Durum (`InternalState`):**
  - `stress` (`0..1`): isabet alma, yakın patlama, takım kaybı, bastırma ateşiyle artar.
  - `morale` (`0..1`): sayısal üstünlük ve lider varlığıyla yüksek kalır; kayıp ve düşük HP ile düşer.
  - Bu değerler görev skorlarına doğrudan çarpan olur (ör. yüksek stres + düşük moral → `HoldCover` / `Regroup` / `Retreat` skorunu yükseltir).

### 4.2. Katman 3 — Dinamik Hiyerarşi ve Doktrin (`NpcSquadCommand.{h,cpp}`)

Mevcut `NpcDutyTeam` yapısını koruyup genişletir:

1. **Gecikmeli Kayıp Farkındalığı (Telepati Kaldırma):**
   - Bir üye öldüğünde grup bunu anında bilmez. `known_dead` bayrağı iki yoldan biriyle tetiklenir:
     - Hayattaki bir üye ölen arkadaşı görüş/yakınlık içinde tespit eder (`visual_confirm`), veya
     - `check_in_timeout_s` (varsayılan `8-15 s`, profille ayarlanır) boyunca liderden/üyeden telsiz/görüş teyidi gelmez (`comms_timeout`).
   - `npc_comms:instant` veya eski test uyumluluğu için anlık mod opsiyonel olarak korunabilir.
2. **Dinamik Terfi ve Geçici Yetki Devri:**
   - Liderin `known_dead` olması, ağır yaralanıp `Retreat` fazına geçmesi veya `comms_timeout` yaşaması durumunda `deputy` geçici veya kalıcı komutayı devralır.
   - Terfi gerçekleştiğinde gruba tek seferlik `squad.leader_changed` dahili olayı ve kısa bir `reorganize_hold_s` (ör. 1-2s toparlanma) uygulanır.
3. **Kuvvet Oranına Göre Doktrin Değişimi (`SquadDoctrine`):**
   - `alive_ratio = known_alive / initial_size` ve grup ortalama `morale` değerine göre:
     - `Normal`: standart devriye / nöbet düzeni.
     - `Alert`: aktif tehdit var; keşif + destek dengesi.
     - `Consolidate` (`alive_ratio <= 0.6`): uzak/düşük öncelikli devriyeler daraltılır, kritik postlar ve ikili (`buddy_pair`) hareket önceliklendirilir.
     - `Fallback` (`alive_ratio <= 0.35` veya düşük moral): ekip belirlenen toplanma/savunma noktasına (veya liderin en güvenli mevcut postuna) çekilir.
4. **Esnek Görev Devri (`route_lock_weight`):**
   - Mevcut sert `routeOnly()` kilidi yerine `route_lock_weight` (`0.0 .. 1.0`) kullanılır:
     - `1.0`: kesinlikle rotadan ayrılmaz (eski `npc_duty:patrol` test sözleşmesiyle %100 uyumlu varsayılan).
     - `0.3 - 0.7`: normal seslerde rotayı korur ama lider düşmesi, kritik post boşalması veya `Consolidate` doktrininde geçici görev devralabilir; tehdit bitince rotasına döner.

### 4.3. Katman 4 — Grup Görev Panosu ve Utility Karar (`NpcTaskBoard.{h,cpp}` + `NpcUtilityDecision.{h,cpp}`)

Sabit FSM yerine **görev panosu + utility skorlayıcı** modeli:

- **Grup Görev Panosu (`SquadTaskBoard`):**
  - Grup içi her açık ihtiyaç bir `SquadTask` kaydıdır:
    - `InvestigateClue` (ses / anormallik)
    - `FixTarget` (hedefi görüşte tut / bastır)
    - `FlankTarget` (hedefin yan/arka sektörüne yürünebilir yay çiz)
    - `Overwatch` (kritik kapı/geçit veya lider hattını gözetle)
    - `RelievePost` (boşalan kritik noktayı devral)
    - `Regroup` (doktrin daraltmada toplan)
  - Her görevin `priority`, `max_assignees`, `expires_at_s`, `target_pos` ve `required_role_hint` alanı vardır.
- **Maliyet Tabanlı Atama (Auction / Contract-Net):**
  - 0.2s'lik mevcut ihale penceresi genelleştirilir: her uygun üye şu maliyetle teklif verir:
    $$\text{Cost}(i, t) = w_d \cdot \text{dist}(i, t) + w_r \cdot \text{rolePenalty}(i, t) + w_h \cdot (1 - \text{hpRatio}_i) + w_b \cdot \text{busyPenalty}_i + w_l \cdot \text{leaderBias}_i$$
  - Böylece lider gereksiz yere ilk sese koşmaz, yaralı üye kanat sarmaya gönderilmez, `scout` araştırmayı kazanır, iki ayrı temas varsa ekip akıllıca bölünür.
- **Bireysel Utility Skorlayıcı + Histerezis:**
  - Ajan kendi acil görevlerini (`Retreat`, `SeekCover`, `SeekShelter`, `ExplicitCommand`) panodan aldığı görevle karşılaştırır.
  - Aktif göreve `+0.15` commitment bonusu (histerezis) verilerek frame-to-frame görev titremesi engellenir.
  - Kesintiye uğrayan görev (`TaskStack`, derinlik 2) acil durum (ör. kısa siper alma) bitince kaldığı yerden devam eder.
- **Gerçekçi İletişim Yayılımı (`comms_delay_s`, `comms_range_m`):**
  - Bir üye hedef gördüğünde bilgi doğrudan tüm gruba 0 ms'de yazılmaz; ses/bağırma menzilindekilere kısa gecikmeyle (`0.3-0.6 s`), telsizli (`npc_comms:radio`) gruplara tanımlı `comms_delay_s` (`0.8-1.5 s`) sonra ulaşır.

### 4.4. Veri Odaklı Davranış Profili (`NpcBehaviorProfile.{h,cpp}`)

Aynı çekirdeğin farklı oyunlarda ve farklı karakter sınıflarında (SWAT, R-07 robotu, sivil/köylü, vahşi yaratık) bambaşka hissettirmesi için `behavior_profile` JSON nesnesi:

```json
{
  "profile_id": "tactical_squad_v1",
  "perception": {
    "suspicion_gain_vision": 1.4,
    "suspicion_gain_sound": 0.65,
    "suspicion_decay_s": 0.12,
    "predict_horizon_s": 1.8
  },
  "psychology": {
    "stress_sensitivity": 0.6,
    "morale_recovery_s": 0.08,
    "retreat_hp_ratio": 0.35
  },
  "hierarchy": {
    "comms_mode": "radio",
    "comms_delay_s": 0.9,
    "check_in_timeout_s": 10.0,
    "consolidate_ratio": 0.6,
    "fallback_ratio": 0.35,
    "route_lock_weight": 0.55
  },
  "utility_weights": {
    "investigate": 1.0,
    "fix_target": 1.2,
    "flank": 0.95,
    "hold_cover": 1.1,
    "relieve_post": 0.85,
    "regroup": 0.9,
    "seek_shelter": 0.5
  }
}
```

- **R-07 Robotu örneği:** `stress_sensitivity: 0.0`, `retreat_hp_ratio: 0.0`, `flank: 0.2`, `predict_horizon_s: 0.5` → korkusuz, mekanik, düz tarama yapan robot.
- **Sivil / Köylü örneği:** `fix_target: 0.0`, `flank: 0.0`, `seek_shelter: 1.5`, `retreat_hp_ratio: 0.95` → tehditte kaçan/sığınan, anormallikte meraklı bakan sivil.

### 4.5. Katman 6 — Eğitim ve Senaryo Doğrulama Sistemi (`GameRl` v2 + `NpcTrainingArena`)

Mevcut direksiyon RL'i (`steering_v1`) geriye dönük uyumlu bırakılır; yanına asıl faydayı üreten **iki yeni yetenek** eklenir:

1. **Taktik / Utility Policy Modu (`policy_mode: "tactical_v2"`):**
   - **Gözlem (~20-24 float):** Kendi HP/stres/moral, şüphe seviyesi, en yüksek tehdit mesafesi/yönü/güveni, siper varlığı, takım canlı oranı, lider mi/vekil mi, aktif görev tipi, yakın arkadaş sayısı, hava görünürlüğü.
   - **Çıktı (8-10 sürekli ağırlık/logit):** `NpcUtilityDecision` görev skorlarına doğrudan çarpan veya taktik niyet (`fix`, `flank`, `hold_cover`, `investigate`, `relieve_post`, `regroup`, `retreat`) üretir.
   - **Avantajı:** Locomotion, A*, Jolt çarpışma ve crowd avoidance bozulmadan korunur; eğitim doğrudan "doğru karar verme" problemine odaklanır.
2. **Çok-Ajanlı Senaryo & Değerlendirme Paketi (`NpcTrainingArena` / `scripts/ai/npc_scenarios.py`):**
   - Oyun-bağımsız, tekrarlanabilir 6 standart senaryo:
     1. `single_sound_bait`: Tek ses tuzağında tüm ekibin yığılmaması, yalnızca en uygun üyenin gitmesi.
     2. `dual_distraction`: İki farklı yönden gelen uyaranda sektör boşaltmadan bölünme.
     3. `leader_down`: Lider düştüğünde gecikmeli keşif → vekil terfisi → boşalan postun devralınması.
     4. `attrition_consolidate`: Ekip %50+ kayıp verdiğinde doktrinin `Consolidate`/`Fallback`'e geçmesi.
     5. `los_loss_flank`: Görüş kaybında hız tahmini + kanat sarma vs. körleme son noktada bekleme.
     6. `weather_and_injury`: Fırtına + yaralanma altında siper/sığınak/geri çekilme dengesi.
   - **Ölçülebilir Metrikler (Fitness / Skor):**
     - `sector_coverage_ratio` (boşta kalan kritik nokta oranı)
     - `overcommit_penalty` (tek uyarana gereksiz yığılma)
     - `reaction_realism_score` (telepati yok, makul iletişim gecikmesi)
     - `survival_and_objective_score` (hayatta kalma + tehdit bastırma)
     - `stuck_or_oscillation_penalty` (görev titremesi / sıkışma)
3. **Kalıcılık (`.rtp` ve JSON Profil):**
   - `NpcAgentComponent` içine opsiyonel `behavior_profile` (inline JSON veya profil kimliği) ve `policy_ref` eklenir; böylece eğitilen/ayarlanan beyin sahneyle birlikte kaydedilir ve Studio/Player açılışında otomatik yüklenir.

---

## 5. IPC, Python ve UI Yüzeyi

Tüm yeni yetenekler mevcut `rtapi` dilimine (`RtApiGame`) eklenir; yeni umbrella header oluşturulmaz:

- **`game.npc` (IPC & `rt.game.npc`):**
  - `status` çıktısına eklenen alt nesneler (mevcut alanlar aynen kalır):
    - `belief`: `{ suspicion, state, stress, morale, memories[], clues_count }`
    - `decision.task_board`: `{ active_task, task_score, stack_depth, squad_tasks[] }`
    - `decision.team`: mevcut alanlara ek olarak `{ doctrine, alive_ratio, known_alive, comms_mode, leader_known_alive }`
  - Yeni operasyonlar:
    - `set_profile` (`entity` veya `group`, `profile` JSON)
    - `emit_clue` (`kind`, `pos`, `severity`, `radius` — çevresel anormallik enjeksiyonu ve test için)
- **`game.rl` (IPC & `rt.game.rl`):**
  - Mevcut `reset`, `step`, `observe`, `attach_policy`, `detach_policy` korunur (`mode: "steering_v1"` varsayılan).
  - Yeni operasyonlar:
    - `attach_policy` içine `mode: "tactical_v2"` desteği
    - `evaluate_profile` (belirli senaryo setinde profil/policy metrik skoru döndürür)
- **Studio UI & Debug Overlay:**
  - `PlaytestDebugOverlay` (`npcs` katmanı): NPC üstünde şüphe barı, aktif görev etiketi, lider/vekil ikonu ve takım görev atama çizgileri.
  - `MapNpcAuthoringPanel`: Profil önayarı seçici (`tactical_guard`, `mechanical_sentry`, `civilian`), `steering_v1` / `tactical_v2` eğitim modu seçimi ve senaryo benchmark sonuç tablosu.

---

## 6. Fazlandırılmış Uygulama Planı

> **Tespit notları:** Faz 1 sonrası canlı ölçüm ve kod incelemesi bulguları [NPC_CORE_NOTES_20261217.md](NPC_CORE_NOTES_20261217.md) içinde (Faz 1 eksikleri A1–A10, hiyerarşi B1–B6, eğitim C1–C6, test D1–D4). Faz 2 öncesi A1–A3, B1 ve D1 okunmalı.

> **Faz 1 uygulandı (17 Aralık, derleme bekliyor):** `NpcBelief` — şüphe 0..1, 4 slotlu hafıza + hız tahmini, `emit_clue`, stres/moral (moral gerçek takım kaybından), `game.npc status.belief`. Tek davranış değişikliği: görüş kaybında hareketli hedefin tahmini noktasına gidiş. Kapsam dışı kaldı (sonraki adım): şüphenin FSM geçişini sürmesi, olay kaynaklı ipuçları (kapı, ceset), `behavior_profile`.

| Faz | Kapsam | Yeni / Değişen Dosyalar | Derleme Etkisi | Kabul Kriteri |
|---|---|---|---|---|
| **Faz 1: Sezgi & İnanç Çekirdeği** | `NpcBelief` (şüphe 0..1, 4-slot tehdit hafızası, hız tahmini, çevresel ipuçları, stres/moral) + `game.npc status/emit_clue` | Yeni: `src/Game/NpcBelief.{h,cpp}`<br>İnce kanca: `GameNpc.cpp`, `GameNpcDecision.cpp`, `RtApiGame.cpp` | **Artımlı** (`GameComponents.h` / `GameNpc.h` değişmez) | Görüş kaybında tahminî yön taraması; `emit_clue` ile şüphe artışı; mevcut `roadvalley_npc_response.py` PASS. |
| **Faz 2: Dinamik Hiyerarşi & Doktrin** | Gecikmeli kayıp keşfi (`visual_confirm` / `comms_timeout`), geçici lider devri, `SquadDoctrine` (`Normal/Alert/Consolidate/Fallback`), esnek `route_lock_weight` | Yeni: `src/Game/NpcSquadCommand.{h,cpp}`<br>Güncelleme: `NpcDutyTeam.h`, `GameNpcDecision.cpp` | **Artımlı** | Lider ölünce anında telepati yerine keşif/timeout sonrası terfi; ekip %50 kayıpta `Consolidate`; `check_npc_duty.py` geriye dönük PASS. |
| **Faz 3: Görev Panosu & Utility Karar** | `SquadTaskBoard` (Auction maliyet ataması), `NpcUtilityDecision` (kesilebilir 2-derinlikli görev yığını + histerezis), iletişim gecikmesi, `Fix/Flank/Overwatch/Relieve` | Yeni: `src/Game/NpcTaskBoard.{h,cpp}`, `src/Game/NpcUtilityDecision.{h,cpp}`, `src/Game/NpcBehaviorProfile.{h,cpp}` | **Artımlı** | İki eşzamanlı uyaranda akıllı bölünme; tek sese yığılma yok; görev titremesi (oscillation) sıfır. |
| **Faz 4: Profil Kalıcılığı & Görselleştirme** | `NpcAgentComponent` içine opsiyonel `behavior_profile` / `policy_ref` JSON alanı (`.rtp` save/load), `PlaytestDebugOverlay` şüphe/görev/doktrin çizimi, `EntityInspector` + `MapNpcAuthoringPanel` profil seçici | `GameNpc.h`, `GameNpc.cpp`, `PlaytestDebugOverlay.cpp`, `MapNpcAuthoringPanel.cpp` | **Tam / Geniş** (`GameNpc.h` değiştiği için tek pencerede toplanır) | `.rtp` kaydet/yükle sonrası profil ve policy korunur; RoadValley SWAT ve R-07 farklı profillerle çalışır. |
| **Faz 5: Taktik Eğitim & Senaryo Arenası** | `GameRl` `tactical_v2` modu (utility ağırlık / taktik aksiyon çıkışı), `scripts/ai/npc_scenarios.py` 6 standart senaryo + çok-ajanlı CMA-ES / evrimsel profil & policy eğitici, otomatik A/B benchmark | `GameRl.{h,cpp}`, `RtApiGame.cpp`, `scripts/ai/npc_scenarios.py`, `scripts/ai/train_npc_tactics.py` | **Artımlı** | Eğitilen `tactical_v2` profili/policy'si 6 senaryoda varsayılan kural setine karşı ölçülebilir metrik artışı gösterir (Deliverable G şartı). |

> **Derleme Stratejisi Notu:** Faz 1, 2 ve 3 boyunca `GameNpc.h` ve `GameComponents.h` hiç değiştirilmez; bu sayede yalnızca birkaç `.cpp` dosyası yeniden derlenir. `GameNpc.h` üzerindeki kalıcı alan eklemeleri bilinçli olarak **Faz 4'te tek bir derleme penceresinde** toplanır.

---

## 7. Başlamadan Önce Onaylanacak 3 Karar Noktası

1. **RoadValley Varsayılan Davranış Politikası:** Faz 1-3'te yeni çekirdek tüm NPC'lerde varsayılan açık mı olsun, yoksa önce `npc_ai:v2` veya `behavior_profile` tanımlı NPC'lerde opt-in açılıp A/B testinden sonra varsayılana mı geçilsin? *(Öneri: Faz 1-2'de geriye dönük uyumlu varsayılan açık + RoadValley için mevcut testleri koruyan profil parametreleri.)*
2. **İletişim Gerçekçiliği:** Varsayılan takım kaybı farkındalığı anlık (eski davranış) mı kalsın, yoksa `comms_mode: "radio"` (`comms_delay_s: 0.9`, `check_in_timeout_s: 10.0`) varsayılan yapılıp yalnızca eski test bayrağıyla anlık moda mı dönülsün?
3. **Eğitim Hedefi Önceliği:** Faz 5'te ilk eğitici olarak **Utility profil ağırlıklarını optimize eden (insan tarafından okunabilir JSON üreten)** evrimsel/CMA-ES eğiticiyi mi öne alalım, yoksa doğrudan **sinir ağı (`tactical_v2` MLP)** eğitimini mi? *(Öneri: Önce okunabilir Utility ağırlık optimizasyonu — hata ayıklaması ve oyun tasarımcısının ince ayarı çok daha kolay — ardından `tactical_v2` MLP.)*
