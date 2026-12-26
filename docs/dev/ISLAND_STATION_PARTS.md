# Ada İşaret İstasyonu Parça Dökümü (A3)

> **Durum:** ÖNERİ — 2026-12-23 · Karar Claude'da. Hiçbir model üretilmedi.
> Kaynak: `RayTrophiStudio/assets/models/` altındaki **86** `.model` kütüphane dosyası.

## 1. Kuzey Denizi Yamaç İşaret İstasyonuna Uyan Parçalar

| Kategori | Model ID | Başlık | Kullanım |
|---|---|---|---|
| `architecture` | `brick_wall` | Brick Wall | İstasyon alt gövde / rüzgâr duvarı |
| `architecture` | `wall_opening` | Wall with Opening | Kapı ve pencere açıklıklı duvar |
| `architecture` | `door` / `door_frame` / `door_leaf` | Door seti | Dış ve iç giriş kapısı (menteşeli yaprak) |
| `architecture` | `window` | Window | Rüzgâr/yağmur gören sabit veya kasa pencere |
| `architecture` | `gable_roof` | Gable Roof | Basit beşik çatı (malzeme sac/ahşap yapılabilir) |
| `architecture` | `stairs` / `open_stairs` | Stairs / Open Stairs | İstasyon giriş ve iç kat merdiveni |
| `architecture` | `railing` | Railing | Balkon, yürüyüş yolu, merdiven korkuluğu |
| `exterior` | `picket_fence` | Picket Fence | Çevre sınırı / rüzgâr kırıcı çit |
| `exterior` | `park_bench` | Park Bench | Dış dinlenme / seyir bankı |
| `exterior` | `street_lamp` | Street Lamp | Dış alan fener direği (rust/wear ile eski metal) |
| `exterior` | `bollard` | Bollard | Patika / uçurum sınırı uyarı direği |
| `exterior` | `trash_bin` | Litter Bin | İstasyon bahçe ekipmanı |
| `equipment` | `barrel` | Barrel | Yağmur suyu / yakıt fıçısı |
| `equipment` | `crate` | Crate | Malzeme / telsiz sandığı |
| `equipment` | `jerrycan` | Jerrycan | Jeneratör yakıt bidonu |
| `equipment` | `ladder` | Ladder | Çatı / kule bakım merdiveni |
| `equipment` | `pallet` | Pallet | Depo paleti |
| `equipment` | `bucket` / `hammer` | Bucket / Hammer | Bakım aletleri |
| `interior` | `table` / `chair` / `stool` | Table / Chair / Stool | Operatör odası mobilyaları |
| `interior` | `bookshelf` / `dresser` | Bookshelf / Dresser | Kayıt defteri / harita dolabı |
| `interior` | `bed` | Bed | Nöbetçi yatağı |
| `interior` | `floor_lamp` | Floor Lamp | İç mekân lambası |
| `nature` | `rock` | Rock | İstasyon çevresi kaya varyantları |
| `profiles` | `i_beam`, `angle`, `channel`, `square_tube`, `t_beam` | Yapı profilleri | Direk, rüzgâr destek ayağı, platform taşıyıcıları |
| `parts` | `corner_bracket`, `flange`, `mounting_plate`, `elbow` | Bağlantı parçaları | Direk ayakları, kablo/boru dirsekleri |
| `mechanical` | `hex_bolt`, `hex_nut`, `hinge`, `handwheel` | Donanım | Kapak, kapı ve vana ayrıntıları |

*(Kullanılmayanlar: klasik `column`/`fluted_column`, `bust_plinth`, `goblet`, `candlestick`, `vase`, `sofa`, `round_table`, `planter`, `weapons/*` — üslup olarak dağ işaret istasyonuna uymuyor.)*

## 2. Eksik Parçalar ve En Yakın Studio Yolu

| Eksik Parça | Neden Gerekli | En Yakın Studio Yolu |
|---|---|---|
| **Sinyal / Radyo Kulesi (`mast` 20 m)** | `island.json` `mast: [-14, -166, 20]` kafes kule | `profiles/{angle,i_beam,channel}` + `parts/mounting_plate` ile `model.*` kafes kulesi tarifi |
| **İkaz / Tepe Lambası (Beacon)** | Kulenin ucunda görünür işaret ışığı | `basic/{cylinder,dome}` + emisyon malzemesi + `light.set` |
| **Rüzgâr Ölçer / Hava İstasyonu** | Dağ istasyonu kimliği | `basic/{cylinder,sphere}` + `parts/corner_bracket` ile küçük `model.*` tarifi |
| **Güneş Paneli / Jeneratör Kutusu** | İstasyonun enerji kaynağı | `basic/box` + `profiles/angle` + `equipment/jerrycan` ile basit `model.*` tarifi |
| **Çatı Bacası / Havalandırma Borusu** | Soba / ısıtma izi | `basic/tube` + `parts/elbow` + `parts/flange` + `basic/cone` (yağmur şapkası) |
| **Patika Yön Tabelası (Signpost)** | Kumsal → dere → vadi → istasyon yönlendirme | `basic/box` + `profiles/square_tube` + boyalı/dokulu tabela yüzeyi |
| **Ahşap Yaya Köprüsü** | Dere geçişi | **A2 hazır:** `scripts/island/models/footbridge.json` |
| **Çelik/Ahşap Halatlı Korkuluk / Kedi Yolu** | Uçurum kenarı gözlem platformu | `architecture/railing` + `profiles/i_beam` + `architecture/open_stairs` |
| **Yıpranmış Çatı Sacı (Oluklu Metal)** | Kuzey denizi rüzgâr/yağmur üslubu | `architecture/gable_roof` + oluklu normal/pürüzlülük dokusu (`E:/bridgeKlasoru/Downloaded/surface`) + `wear.apply` (`painted_metal`/`rust`) |
