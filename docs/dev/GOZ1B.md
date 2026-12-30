# GÖZ-1B — küçük türlerin göz çevresi (veri)

## Değişiklik
Yalnız `bodies/cat.json`, `hare.json`, `fox.json`, `jackal.json`: `eye.face` ve gerektiğinde üç bitişik baş halkasının z/y/en konumu. Gözün merkez, radius, width, height, forward, slant, iris, pupil değerleri aynen korundu (değişim 0 mm). Baş halkası sayıları, ağız/diş/baş dışı bütün veri aynı. `body_cage.py`, `BodyCage.cpp`, ölçüm eşiği değişmedi.

Önce geçerli 2×2 yüz pencereleri, sonra yalnız seçili üç baş halkasının z/y/en bileşenleri en çok ±5 mm sınırında deterministik bellekte arandı. Boylamsal ring sırası korundu. En iyi adaylar yuvarlanmış JSON değerleriyle tekrar doğrulandı.

| tür | yüz önce→son | >90 önce→son | ters önce→son | max açı önce→son | arama adayları |
|---|---|---:|---:|---:|---:|
| cat | [3,1]→[4, 1] | 4→0 | 4→0 | 142.93→81.38° | 1 |
| hare | [3,1]→[2, 1] | 4→0 | 4→0 | 154.51→75.51° | 16 |
| fox | [3,1]→[3, 1] | 3→0 | 0→0 | 100.40→82.06° | 23 |
| jackal | [3,1]→[3, 1] | 3→0 | 0→0 | 98.21→81.99° | 23 |

Baş halka değişimleri (index, Δz/Δy/Δen mm; y ve z hem üst hem alt koordinata uygulanır):
- cat: 4: (0.000,0.000,0.000); 5: (0.000,0.000,0.000); 6: (0.000,0.000,0.000)
- hare: 2: (-5.000,-3.166,-0.393); 3: (-5.000,-3.166,-0.393); 4: (-5.000,-3.166,-0.393)
- fox: 3: (1.711,2.399,5.000); 4: (-3.116,3.472,5.000); 5: (5.000,-2.091,2.876)
- jackal: 3: (1.711,2.399,5.000); 4: (-3.116,3.472,5.000); 5: (5.000,-2.091,2.876)

## Test
- `python -B scripts/test/check_eye_crease.py --self-test` PASS (closed box / folded hata enjeksiyonu).
- `python -B scripts/test/check_eye_crease.py` PASS 3,03 sn. 11 tür toplam >90° = 0, ters yüz = 0. En kötü tilki 82,1°, at 31,6°. Baş dışı fark 0,0000 mm.
- 11 tür max: bear69,1; cat81,4; dog80,2; fox82,1; hare75,5; horse31,6; jackal82,0; lynx74,4; puma75,6; red_deer50,6; wolf81,4 (°).
- Yerel ajan `rt_rig_body_ipc.py` doku irisli türde dinamik 7, fallback 8 mesh kontrolünü çevrimdışı PASS doğruladı (root bilgisi); canlı IPC/Studio çalışmadı. Root bağımsız 11 tür doğrulaması 3,08 sn PASS.

## Görseller
`docs/dev/.captures/goz1b_review/four_side.png`, `four_front.png`; sekiz tekli `<tür>_<side/front>.png`. Gerçek 2-level Catmull-Clark mesh ve değişmemiş göz küreleri, smooth vertex normal, gri gövde/koyu göz. Kedi/tilki/çakal gözünün üst kenarında küçük koyu küre çıkıntısı görülüyor, görünüş kabulü kullanıcı değerlendirmesine açık; ölçümde fold yok. Önizlemede başa çerçeve kurulsa da tam kesilmemiş ağ çizilir; boyun kesik kenarı görüntüleme amaçlı ilk çerçeveye aitti. `candidates.json` adaylar ve metrikler, `search.py`/`render.py` çıktıların yordamı.
