# Gerçek fauna modelleri ilk canlı kabul listesi (M5)

> **Durum:** **AKTİF 2026-12-23** — Yaşayan Dünya §4.0.10 **M5**. Gerçek rig'li modeller ilk kez oyunda/Studio'da göründüğünde **ucuzdan pahalıya** uygulanacak 12 maddelik kabul listesi.

> [!IMPORTANT]
> **[SESSİZ HATA]** etiketi, ilk bakışta makul görünüp gözden kaçabilecek hataları işaretler (ör. ay ışığında tüy parlaması, donuk poz, ters yüz, gölgede eski geçici şekil).

## Test sırası (ucuzdan pahalıya)

| # | Kontrol | Ne görülmeli | Bozuksa ne demek | Komut / yol |
|---|---|---|---|---|
| 1 | **Çevrimdışı GLB sağlık kontrolü** | `weights bad=0`, `over4=0`, `loop_err=0.0000`, `walk`/`run` `min_y >= -0.005 m` | Kemik ağırlığı taşması, kopuk döngü veya zemine gömülen kare | `python scripts/fauna/check_model.py RayTrophiStudio/assets/fauna/models/red_deer.glb --stride 1.18` |
| 2 | **V1 şema & fuzz** | `PASS Q2/V1 schema fuzz` | Tür JSON'undaki `model` alanı yanlış tip veya bilinmeyen anahtar içeriyor | `python scripts/test/fuzz_fauna_schemas.py` |
| 3 | **Model pişirme durumu (`G5`)** | `fauna.status.models.<tür>` alanı `state="ready"`, hata metni boş, üçgen/bellek sayısı beklendiği gibi | `error` ise dosya yolu/format bozuk (tür sessizce geçici şekle döner) | `python scripts/test/rt_ipc.py` → `fauna.status` |
| 4 | **Bozuk model yedeği** | Geçersiz `model.path` verildiğinde çökme yok, tür geçici şekle döner ve hata `fauna.status.models`'de görünür | `error` alanı boşsa veya uygulama çökerse yedek yolu kırık | `fauna.animals.set` / geçici bozuk tür testi |
| 5 | **Dişi ve erkek ayırt edilebilirlik** | Sürüde boynuzsuz, %85 boyda dişi geyik başı deliksiz görünür | Kafada delik veya siyah yama varsa `deer_variant.py` delik kapama/normal yönü hatalı | Studio/Player `RoadValley.rtp` yakın kamera |
| 6 | **[SESSİZ HATA] Yüz normalleri / ters yüz** | Gövde, kulak ve bacaklar düz/pürüzsüz ışık alır; içeriden görünen saydam bölge yok | Ters sarım (backface culling) veya yanlış oktahedral normal çözümü | Yakından 360° kamera dönüşü |
| 7 | **[SESSİZ HATA] Donuk poz / klip geçişi** | `idle`, `walk`, `run`, `graze`, `rest` arasında 0,2–0,4 s yumuşak geçiş; duran hayvanda nefes/baş hareketi var | Poz hep aynı karede kalıyorsa `G2` fazı güncellenmiyor veya saat durmuş | `game.playtest start`, 10 sn izle |
| 8 | **Ayak kayması (`strideM`)** | Yürüyen ve koşan hayvanın yere basan toynağı/patisi zeminde kaymaz | `walk`/`run` fazı dünya hızına değil sabit zamana bağlı | Yakın yan açı + yavaş yürüyüş |
| 9 | **Zemin teması ve `rest` pozu** | Eğimde hayvan yüzeye oturur; `rest` pozunda göğüs/bacak zeminin içine gömülmez | `M3` bulgusu: `red_deer` `rest` `-0.15 m`, `wolf` `-0.08 m`, `fox` `-0.04 m` ofset/klip ayarı gerekiyor | Düz alan ve 25° yamaçta karşılaştır |
| 10 | **Kürk dokusu (G3b) & [SESSİZ HATA] gece tüy parlaması (G6)** | Gündüz 2K kürk deseni piksel başına net; gece/gölgede hayvan ve kabuk tüy çevredeki kayadan belirgin parlak değil | Köşeye pişmiş bulanık renk (G3b eksik) veya tüy/canlı shader'ı yazarın güneşini/pozlamasını kaçırıyor | `python scripts/test/rt_night_sky.py` + gece 00:00 ekran kontrolü |
| 11 | **Raster / gölge / RT tutarlılığı** | Aynı poz ve yer raster, güneş gölgesi ve Vulkan RT'de örtüşür; `dropped == 0`, `issue == ""` | Ayrı poz tablosu veya TLAS yeniden kurulum/bariyer hatası | `python scripts/test/rt_creature_scene.py` |
| 12 | **60 canlı performans ve tam paket** | 60 canlıda raster `< 0.5 ms`, RT geometri `< 1.5 ms`, 4 kabuk tüy `≤ 1 ms`; saat durunca `frames` sabit | Kare başı CPU köşe işi, aşırı TLAS yeniden kurulumu veya boşuna yeniden çizim | `python scripts/test/rt_living_all.py` (≤ 4 dk) |

## Notlar

- `red_deer.glb`, `red_deer_female.glb`, `wolf.glb` ve `fox.glb` yalnızca yerel test varlıklarıdır (git dışıdır).
- Canlı koşu öncesi **Studio/Player EXE tarihleri** `rt_living_all.py` çıktısında kontrol edilir.
