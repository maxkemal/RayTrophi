# AT-1 teslim notu — atın günlük davranışları

## Veri ve çözücü
- `motions/ungulate.json`: 8 yeni klip (`idle`, `tail_swish`, `rear`, `buck`, `paw`, `head_shake`, `neigh`, `drink`); yeni anahtarlar ve süre/açıların tümü yaklaşık/kinematik tahmindir. Süre/mesafe 0,645 m referans kalça oranına çevrildi; 1,36 m at için gerçek süreler tabloda. 50–60° şahlanma hedefi paket tarifinden; yayınlanmış at zaman/açı ölçüsü olarak sunulmadı.
- `motions/horse.json` yalnız `graze` override; `rigs/horse.json` profil adı `horse`; geyik eski otlaması ve önceki bütün recipe değerleri korunuyor. Yeni 8 ungulate eylemi geyikte de seçilebilir.
- Python/C++ yeni isteğe bağlı x, jaw_yaw, bağımsız ear pitch/yaw, blink axis + üst/alt kapak açı kanalları; eski kanalların hesabı aynı. `breath`, `twitch`, `nostril` görsel scalar track. Kuyruk gecikmesi mevcut zincirle, yele mevcut viewer gecikme etkisiyle.
- Şahlanma: tek veri düzeltmesi ile ön bacak toplama %50 azaltıldı, gövde merkezi arkaya 0,528 m kayar ve 45° üstü fazda arka destek çizgisinde tutulur. Gerçek kütle ağırlıklı dinamik COM solve değil; kinematik trunk-centre proxy ölçüldü.

## Gerçek ölçüm
Mevcut `check_action_jumps.evaluate_action_frames` eşik/kod değiştirilmeden kullanıldı. Temas küreleri zemin, gerçek authored dudak çizgisinin son noktası otlama/içme, arka toe-tip XZ zarfı şahlanmanın kinematik desteği.

| At klibi | saniye | frame | jump FAIL | zemin mm | worst jump % |
|---|---:|---:|---:|---:|---:|
| idle | 9.00 | 541 | 0 | 0.000 | 0.017 |
| tail_swish | 3.00 | 181 | 0 | 0.000 | 0.110 |
| rear | 3.60 | 217 | 0 | 0.000 | 0.274 |
| buck | 1.50 | 91 | 0 | -0.000 | 0.910 |
| paw | 2.50 | 151 | 0 | -0.000 | 1.051 |
| head_shake | 1.50 | 91 | 0 | -0.000 | 0.000 |
| neigh | 2.00 | 121 | 0 | -0.000 | 0.000 |
| drink | 5.00 | 301 | 0 | 0.000 | 0.266 |
| graze | 7.30 | 439 | 0 | 0.000 | 0.347 |

`rear`: maksimum gövde 53,025°, arka ayak kayması ~0 mm, >45° 62 frame, kinematik destek dışına 0 mm, eklem sınırı ihlali yok (hind stifle 70–124°, hock 131–164°).
`graze`: minimum dudak 21,937 mm; ≤30 mm 125 frame. Bir ön ayak öne adım; baş kısa çekilme, çene yaw, kuyruk. `drink`: 25,472 mm, ≤30 mm 99 frame. Otlama/içmede ön omuz sınırı sırasıyla 2,9°/2,4° aşım var, diğer paket ölçütleri PASS.
`idle`: dikiş sonu max 0,102 mm konum farkı, rot farkı 0; viewer loop true 9 s 270 frame.
Eski at 11/11 eylem (`graze` istisna), geyik 12/12 eylem: poz+world rotasyon SHA256 birebir eşit. Eski yürüyüş verisi/solver yolu değişmedi (yürüyüş frame hash bu pakette yeniden alınmadı). Geyik yeni 8/8 jump ve ground PASS.

## Test ve önizleme
- `python -B scripts/test/check_at_actions.py --deer --legacy docs/dev/.captures/at1_review/legacy_hashes.json --out docs/dev/.captures/at1_review/at1_measured.json` **PASS**, 66,68 s. 9 at + 8 geyik; 0 jump FAIL.
- `cl /nologo /std:c++20 /EHsc /Zs /I RayTrophiStudio\source\include RayTrophiStudio\source\src\Animation\RigMotionSolver.cpp` **PASS**, exit 0 (VS2022 vcvars64; /std:c++17 mevcut requires nedeniyle yanlış standarttır). C++ canlı runtime eşlik ölçümü yok; Studio açılmadı/build yapılmadı.
- Root exporter: `docs/dev/.captures/horse_live/index.html`, 25 klip; 8 yeni+graze; TR, idle loop true, FX scalars aktif. JS node PASS, gerçek headless WebGL smoke PASS: `docs/dev/.captures/horse_live/at1_smoke.png`.

## Kalan sınırlar
Kütle-ağırlıklı COM ve dinamik denge çözümü değil, kinematik proxy; engine-level idle tekrar modu (gait loop dışında) geniş header değiştirmemek için dokunulmadı, viewer döngüsü var. Breath/twitch/nostril görsel katmanda scalar, engine deri simülasyonu değildir; hareketlerin görsel/naturallik kabulü kullanıcıda. Yeni hareketlerin ölçülmüş tür bazlı açısal/timing kaynağı bulunmadığı için tahmin. KAS-2 donmuş geometri/deri konusu ayrı paket.
