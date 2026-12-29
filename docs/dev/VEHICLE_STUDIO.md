# Araç stüdyosu: aracı motorun kendisi üretir

> **Durum:** AKTİF 2026-12-28 — ilk araç şekli onaylı (`scripts/vehicle/scout.py`); motor yeteneği V1–V5 paketlerinde. Koordinasyon ve kabul Claude'da.

Hedef: onaylı arazi aracı Blender ve Python olmadan, motorda, metinden üretilir; gerçek kütle ve menteşelerle sürülür.
Python yalnız başvuru şeklidir, motorun parçası değildir. Hareket ve sürüş sözleşmesi: `MECHANICAL_RIG_SYSTEM.md`.

## 1. Temel karar

- Yeni bir modelleyici yazılmaz. Kaporta, var olan metin derleyicisine (`ModelGen`, `model.*`) yeni işlemler olarak girer. `SEMANTIC_GEOMETRY_COMPILER.md` kuralları geçerlidir: metin modelin kendisidir.
- `ModelGen` ve `Mech` "araba" sözcüğünü bilmez. Aynı işlemler uçak gövdesi, buzdolabı, dolap ve zırh için de çalışır. Araca özgü olan yalnız `.model` metni ve ölçüleridir.
- Bir tarif üç şeyi birlikte verir: parçalar (ayrı nesneler), eklemler (`mech.json`), kütleler.

## 2. Kaporta işlemleri (V1)

Çalışan tarif `scripts/vehicle/panels.py`; aynı sonucu vermek yeterli, yöntemi aynen kopyalamak şart değil.

| İşlem | Anlam |
|---|---|
| `skin ad = height axis=x f=<ifade>` | Kılavuz yüzey: eksendeki konum, öteki iki eksenin ifadesi. Üçgen üretmez |
| `skin ad = join wall=a top=b r=` | İki yüzeyi yuvarlak omuzla tek yüzeye bağlar (kaput ve yan, tavan ve yan) |
| `panel ad = skin=s outline=… hole=… r=… gap lift roll depth` | Yüzeyden kesilen sac: kenar kıvrımı ve içe dönük flanş |
| `path ad = …` | Adlandırılmış çizgi (tekerlek boşluğu); panel, davlumbaz ve astar aynı çizgiyi kullanır |
| `box … r=` | Kenarı gerçekten yuvarlak kutu, normali kesin |

İfadelere `smooth(a,b,x)`, `corner(d,r)`, `abs min max exp` gerekir.

Kurallar:

1. **Normal kılavuz yüzeyden gelir, üçgenden değil.** Yansıma kapı aralığını kesintisiz geçer. Aracın kalitesi buradan gelir.
2. Komşu paneller aynı `skin` üstünde kesilir; aralık `gap` ile verilir, elle kaydırılmaz.
3. Panel açık sac kabuktur, kapalı katı değildir: "tek kapalı katı" ve `through_holes` denetimi panele uygulanmaz. Katı işlemlerin denetimi değişmez.
4. Sağ taraf aynadır; üçgen yönü ve normal birlikte çevrilir.
5. Kalite (mobil, oyun, sinematik) adım ve kenar bölmesini değiştirir, dış çizgiyi değiştirmez.
6. Kesişen dış çizgi, yüzeyden taşan nokta, tersine dönen iç kıvrım: satır numaralı hata.

## 3. Montaj ve eklem (V2)

- `model.build … assembly=true`: her `part` ayrı flat SoA nesne olur, boş bir üst nesneye bağlanır, tek geri alma adımıdır. Parçanın başlangıç noktası pivotudur.
- Metin satırı: `joint door_L = hinge at=… axis=0,1,0 min=0 max=65deg channel=door.left`; tekerlek satırı `wheel …`. `*.mech.json` buradan yazılır, elle ikinci kez girilmez.
- Kütle: malzemeye `density`, panele sac kalınlığı (0,8 mm), içi boş parçaya `mass=`. Gövde kütlesi, ağırlık merkezi ve atalet parçalardan toplanır; `model.inspect` parça parça gösterir.
- `model.set` ile ölçü değişince parça adı ve elle atanmış malzeme korunur, `mech` yeniden bağlanır.

## 4. Tam fiziksel davranış (V3)

| Paket | İçerik | Kabul |
|---|---|---|
| V3a | Kapı, kaput, bagaj gerçek menteşeli gövde: kilit, açık tutma torku, sınırda yumuşak durma, tekme ya da rüzgârla açılma | 30° yatık araçta kilitsiz kapı kendi ağırlığıyla döner, kilitli kapı 20 m/s çarpmasız sürüşte açılmaz; kapı açmak aracı kaydırmaz (< 1 mm); 60 ve 120 Hz açılma süresi farkı < %3 |
| V3b | Dört çeker: ara diferansiyel, kilitler, düşük vites, rijit aks (iki tekerlek birbirine bağlı çöker), viraj çubuğu, açık kapı ve yük ile değişen ağırlık merkezi | Tek teker havadayken kilitsiz araç kalır, kilitli araç çıkar; statik yan devrilme açısı `atan(iz/2h)` ile %5 içinde; 0,25 m basamağı düşük viteste çıkar |
| V3c | Zemin: malzemeye göre tutunma ve yuvarlanma direnci (kuru toprak, çamur, kum, kar, ıslak kaya), motorun var olan ıslaklık, kar ve iz verisinden | Aynı yokuşta kuru çıkar, çamurda patinaj; çamur seviyesi okunur, sabit yazılmaz |
| V3d | Hasar: darbe enerjisine göre ezilme, parça kopması (tampon, ayna, kapı), cam kırılması | Aynı hızda aynı duvar aynı sonuç; hasarsız araçta kare süresi değişmez |
| V3e | Suda sürüş (W6 yüzdürme), su yutma, tekerlek suyu | V3c kabulünden sonra yazılır |

Süre bütçesi: sürülen araç < 0,25 ms/kare, uzaktaki < 0,02 ms.

## 5. Panel (V5)

Character Studio kabuğu. Solda aşamalar ve parça ağacı, ortada Studio viewport'u, sağda seçili parçanın ayarları, altta sürüş grafikleri (hız, devir, süspansiyon, tekerlek kayması). Test pisti hazır sahne parçasıdır: düzlük, rampa, tümsek, slalom, yan eğim. Panel durum tutmaz; her değer `model.*` ve `mech.*`'ten gelir.

## 6. Sıra ve sahiplik

| Paket | Kim | Dosyalar | Ne zaman |
|---|---|---|---|
| V1 kaporta, V2 montaj | Antigravity | `ModelGen/*`, `RtApi/RtIpc/RtPythonModelGen`, `tests/model_gen_test.cpp` | M2c düzeltmesinden sonra |
| V3a, V3b | Codex | `Mech/*`, `RtApi/RtIpc/RtPythonMech`, `tests/mech_*` | P37 ayı ve tavşan tesliminden sonra, M2c kapanınca |
| V4 ayrıntılı araç metni, SimReady parçaları | Claude | `scripts/vehicle/*`, `assets/models/vehicles/*` | şimdi |
| V3c–V3e, V5 | sonra dağıtılır | | V2 ve V3b kabulünden sonra |

## 7. V1 kabulü

1. `scout.py`'nin yan yüzü (çamurluk, kapı, arka panel) ile kaput metinden kurulur. Konum farkı < 0,5 mm, normal farkı < 0,5 derece; ölçüm betiği teslimde.
2. Panel aralığının iki yanında yüzey normali farkı < 0,5 derece (kıvrım hariç).
3. Dört panel < 100 ms (tek thread, oyun kalitesi). Var olan `model_gen_test` ve kütüphanedeki 86 model aynı üçgen sayısını verir.
4. `model.help` tek sayfa kalır; yeni işlemler tek satır anlatılır.

## 8. SimReady parça denemesi (2026-12-28)

Beş paket 2,1 GB. Yükün çoğu 100 MB'a varan genel krom, çelik ve deri PNG'leri; fizik dosyaları birkaç MB (fren takımında 54 MB).
Doku ve fizik olmadan 217 MB indi. Birim metre, ölçüler gerçek.

| Parça | Ham üçgen | Denenen | Karar |
|---|---|---|---|
| V8 motor (0,90 × 0,88 × 0,79 m) | 958.765 | 45 bin, iyi | Kullan; kaput altına sığması için küçültme ya da daha alçak yerleşim gerekir |
| Fren takımı | 452.538 | 8 bin: kaliper iyi, disk bozuk | Kaliper kullan, diski `lathe` ile üret |
| Koltuk | 1.469.922 | 14 bin, parçalandı | Kullanma; araca uygun sade koltuğu biz üretiriz |
| Direksiyon | 794.136 | 12 bin, orta | Kullanma; binek araba tarzı |
| Amortisör (0,40 m) | 156.452 | 5 bin, iyi | Kullanma; yay sıkışmalı, bizimki zaten yay |

Malzeme: genel dokular alınmaz, renk, metallik ve pürüzlülük kendi malzemelerimizden verilir.
Açık iş: `asset.fetch` için "yalnız geometri" seçeneği.

## 9. Ayrıntılı başvuru aracı (V4, 2026-12-28)

- `scout.py` + `scout_details.py`: 280 nesne, 483 bin üçgen (motor 42 bin, tekerlek başına tek örnek yeter). Kaput altı, kabin, kapı içi, cıvata, plaka, anten.
- Ağır USD parçasını hafifletme: `import_part.py` (dokusuz, malzemeyi bizimkine eşler). Motor ve kaliper dosyası depoda DEĞİL; `engine=` ve `caliper=` verilmezse araç onlarsız üretilir. Kaynak SimReady, CC BY 4.0, atıf şart; motor üstündeki yazı kendi plakamızla kapatılır.
- `mech=cikti.mech.json`: menteşe, tekerlek ve taşınan parçalar aynı tariften. `Mech::parse` PASS (279 parça, 4 tekerlek). `pose:door.left=1` gibi seçenekler aynı tanımla poz verir; kapılar, kaput, bagaj ve direksiyon görüntüde denendi.
- **V2 için:** bir parça birden çok nesne taşır (kapı 9 malzeme). Şimdi her ek nesne `fixed` parça yazılıyor; V2'de parça başına çok malzemeli tek nesne olmalı.
- Eksik: kütle ve ağırlık merkezi elle yazıldı (1700 kg), parçadan toplanmıyor; ölçüler birbirine bağlı değil.

## 10. Motorda ilk sürüş (2026-12-28, 27 Aralık exe'si, Studio + IPC)

`scout.py glb=arac.glb mech=arac.mech.json` → `scene.import_model` → `mech.create` → `mech.set_mode vehicle` → `game.playtest start`. GLB'de hareketsiz parçalar malzemeye göre birleşir: 280 yerine 89 nesne, 21 MB. İçe aktarma adların başına `N_` koyar, tanımdaki `object` adları buna göre çevrilmeli.

| Ölçüm | Sonuç |
|---|---|
| Duruş | tasarım yüksekliğinden -18 mm, kayma 0,4 mm |
| Hızlanma | 0–50 yaklaşık 3,5 sn, 10 sn'de 98 km/s, yanal sapma 0 |
| Fren (~98 km/s) | 58 m; yavaşlama 6,2 m/s² = 0,9·√0,5·g → zemin sürtünmesi 0,5'te kalmış (`physics.get_body` 0,5) |
| Tam direksiyon | yarıçap 4,6 m (17 km/s), `steer=+1` sağa |
| 15 cm engebe, sağ-sol sırayla | süspansiyon 22–25 cm çalışıyor, devrilme yok (en düşük up 0,92) |
| 20° rampa | çıkıyor; el freninde 2 sn'de 7 cm kayma |
| Kapı, kaput | `door.*` kanallarıyla sürüş kipinde açılıyor |

Açık: ön cam içeriden bakınca kabini bozuk ve fazla güçlü gösteriyor (Material görünümü, geçirgen cam; `ior` 1,0 yapmak çözmedi, kaynağı bulunmadı); ışın izleme görüntüsü gürültülüydü, malzeme kabulü yapılmadı; çarpışma tek kutu; hız ölçümünde tek örnek hatası olabiliyor, seriye bak.

Derleme 16 (2026-12-28): klavye `game.input_map` + `mech.set_driver` ile çalışıyor (gaz, fren, sağ, sol, el freni; bırakınca sıfırlanıyor). Studio'da tuşlar ancak görüntü alanına bir kez tıklanınca araca ulaşıyor.

## 11. Orman ve çamur parkuru (kullanıcı hedefi, 2026-12-28; TASLAK)

Hedef: gerçekçi orman yolunda tam gösterim. Çamur aracı yavaşlatır ve kaydırır, lastik izi kalır, sıçrar, araca bulaşır. Sürüş hissini kullanıcı beğendi (süspansiyon, fren, ivmelenme).

**Dinamikte ölçülmemiş olan:** hızlı virajda gövde yatması ve kayma, yan yamaçta devrilme sınırı, arka/önden kayma dengesi, tek teker havadayken çekiş. Parkurdan önce bunlar ölçülür.

**Çamur üç katman.** Yolun tamamı MPM olamaz: 2026-12-05 ölçümünde 4x4 m, 10 cm hücreli 20 bin parçacık bile 15 ms çözücü (3,5 ms GPU; gerisi her karede yükle/indir). O yüzden:

| Katman | Görev | Kapsam |
|---|---|---|
| Ç1 iz alanı | Zemin yükseklik + nem + sıkışma ızgarası (öneri 5 cm hücre). Lastik basıncıyla batma, kenara yığılma, kalıcı iz; batmadan direnç ve tutunma araca geri döner | bütün yol, araç çevresindeki karolar etkin |
| Ç2 sıçrama | Tekerlek kaymasından hızlı topak ve damla; yere ve araca düşer. Araçta ıslak boya tuvali (`paint.wet_*`) çamur kanalı: kalınlık, kuruma, akma; silecek ve su geçişi temizler | araç çevresi |
| Ç3 MPM çukuru | Bir iki gösteri çukurunda gerçek `Mud` MPM; tekerlek çarpıştırıcı, tepki kuvveti araca | 4x4 m civarı; yalnız madde durumu GPU'da kalınca |

Kabul: aynı yokuşu kuruda çıkan araç çamurda patinaj yapar; iz geri dönüşte yerinde durur ve ikinci geçişte daha derin olur; 60/120 Hz batma farkı < %5; gövdeye yapışan kütle okunur; Ç1+Ç2 < 2 ms/kare (hedef, ölçülmedi).

**Bitki ve zemin** (`E:/bridgeKlasoru/Downloaded`, yerel, repoya girmez): Baltık çamı, kızılağaç, orman meşesi, keçi söğüdü (üç dört çeşidi, rüzgâr verisi var, DOKU YOK; boyama `scripts/island/leaf_paint.py`, okuma `bake_nanite_trees.py`); kayın ve dişi eğrelti, bataklık otu, saz, yaban otu; yosunlu kaya, kütük, kök; `ground_forest_*`, `moss_ground_*`. Klasörde çamur yüzeyi YOK: üretilecek ya da `asset.search` ile alınacak.

**Parkur bölümleri (~600 m halka):** orman toprak yolu (ısınma) → kütük ve kök geçişi → yan yamaç → derin çamur + iz → dere geçişi (yıkanma) → kayalık tırmanış → manzara noktası.

**Sıra:** (1) sürtünme, tork eğrisi, ABS + dinamik ölçümler; (2) gri blok parkur, sürülerek ayarlanır; (3) V3b dört çeker ve kilitler; (4) Ç1; (5) Ç2; (6) orman, ışık, sis, ses; (7) Ç3.

### Gri taslak (2026-12-28, derleme 16)

`scripts/vehicle/track.py <klasör>` tek merkez çizgisinden 641 m'lik halkayı üretir: yükseklik verisi, GLB (1,0 M üçgen, bölüm başına nesne), yol + hız dosyası. Zemin şimdilik ağ gövdesi (`physics.add_body shape=mesh`); arazi çarpışması karaktersiz kurulmadığı için araziye geçiş bekliyor. `autodrive.py` yolu IPC ile sürer ve bölüm bölüm ölçer, `chase.py` takip kamerasıdır.

İlk tur: 139 sn, takılma ve devrilme yok, yoldan en çok 0,57 m sapma. Yan yatma 20,2° (17° yan yamaçta), burun 23° (kayalık tırmanış, en düşük 8,9 km/s, tam gaz payı %2). Yani taslak bu araca KOLAY geliyor: çamur gazı en çok %33. Zemin tutunması gerçek olunca (V3c, Ç1) çamur ve tırmanış yeniden ayarlanır. Zemin sürtünmesi bu turda hâlâ 0,5.

### 11.x Show reel hedefi (kullanıcı fikri, 28 Aralık 2026)

Parkur sahnesi aynı zamanda Studio'nun tanıtım videosudur: Studio arayüzü, RayFusion, RT ve render/fizik kalitesi tek sahnede.
Akış: Studio'da kurulum → RayFusion canlı sürüş → süspansiyon ve çamur yakın çekimleri → aynı karenin RT hali.
Çekimden önce şart: çamurda iz, sıçrama, araca bulaşma (Ç1, Ç2) ve sahnenin RT görüntüsünün kabulü.
Sahne `scripts/vehicle/trail_scene.py` ile baştan kurulur (prepare, build, light, plant).

### 11.y Zemin ve orman (28 Aralık 2026)

- Zemin gerçek arazidir: 320 m kare, 2048 maske, 1024 ağ. Dört katman: orman tabanı, nemli toprak, ıslak çamur (`moss_ground_vjuieadr`'den üretildi), kaya. Çarpışma, aynı yüksekliklerden gizli ağdır (`trail_collider`), arazinin kendi çarpışması karaktersiz de kurulunca sökülecek.
- Yerel kütüphaneden 16 serpme grubu. Taranmış ağaçların gövdesi inceydi (meşe tabanı 14 cm); `old_trees.py` gövdeyi, kök yayılmasını ve tacı büyütür. Yola uzanan sekiz meşe kendi üreticimizden (`oaks` adımı).
- Kaya, kütük ve ağaçlar serpmedir, **çarpışmaları yok**: yoldan çıkan araç içlerinden geçer. Yol üstündeki on kütük çarpışmalıdır.
- RayFusion'un plastik görünmesinin ölçülen nedeni ışın yapısındaki 65.536 örnek tavanı: aşılınca RT gölge ve dolaylı ışık tümden kapanıyor (panoda P38). RT'de tanrı ışını yok (P39).

