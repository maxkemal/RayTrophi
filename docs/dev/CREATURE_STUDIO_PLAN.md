# Creature Studio: canlı üretimi ve yaşayan sistemin motor eksikleri

> **Durum:** AKTİF — 2026-12-26. Plan ve görev dağılımı. Sözleşme başlığı `include/Fauna/CreatureRecipe.h` yazıldı ve tek başına `/Zs` geçti; aile kodu yok. Kurallar ve sahiplik [LIVING_WORLD_WORK_PACKAGES.md](LIVING_WORLD_WORK_PACKAGES.md) §1–§3'te aynen geçerli, farklar burada §4'te.
>
> Yeni iş sırası: [FAUNA_CREATOR_STUDIO_MASTER_PLAN.md](FAUNA_CREATOR_STUDIO_MASTER_PLAN.md) §7. Bu dosya sözleşme, bütçe ve paket ayrıntısı için geçerli.

Bir ajan yalnız şunları okur: bu dosya, sözleşme başlığı ve panonun §1'i.

## 1. İnceleme sonucu (26 Aralık)

Living World paneli iş görüyor: 14 sayfa, hazır ayar, geri alma, "neden yok" satırları. Asıl darboğaz panel değil, içerik ve tür yönetimi.

**Görünen gövde.** 24 türün 10'unda gerçek model var, kalanı geçici boru gövde ya da damga.

| Grup | Modeli olan | Olmayan |
|---|---|---|
| Hayvan 4/9 | kızıl geyik, karaca, kurt, tilki | ayı, yaban domuzu, tavşan, dağ keçisi, sincap |
| Kuş 1/5 | serçe | karga, ördek, şahin, baykuş (arı kuşu GLB'si var, türü yok) |
| Balık 0/3 | | sazan, alabalık, golyan |
| Böcek 5/7 | arı, kelebek, uğur böceği, yusufçuk, çekirge | ateş böceği ve sinek sürüsü (bilerek damga) |

**Kodda bulunan hatalar ve sınırlar**

| # | Bulgu | Yer |
|---|---|---|
| H1 | ★ Tür dosyası eklemek kayıtlı sürüyü geçersiz kılar: üç çekirdek de tür **sayısını ve sırasını** birebir ister. Kuş ve balıkta loga hata düşer, sürü kaybolur | `BirdWorldImpl.cpp:379`, `FishWorldImpl.cpp:330`, `AnimalWorldImpl.cpp:1182` |
| H2 | ★ Player paketi yalnız tür JSON'larını kopyalar, `assets/fauna/models` gitmez. Paketli oyunda bütün canlılar geçici gövdeye düşer | `package_player.ps1:813` |
| H3 | Tek bozuk tür dosyası bütün grubu kapatır | `AnimalHost.cpp` `createWorld`, kuş ve balık `setup` |
| H4 | Tür aç/kapat yalnız böcekte. `AnimalWorld::enableSpecies` var ama çağıran yok; kuş ve balıkta işlev de yok | |
| H5 | Sesler C++ içinde tür adına bağlı: yeni tür sessiz doğar | `FaunaSoundHost.cpp:109–141` |
| H6 | Tehdit yalnız oyuncu. NPC, araç ve silah sesi canlıları ürkütmez; `fauna.disturb` yalnız böceğe gider | `playerThreat()` |
| H7 | Çiçek noktası yalnız kendi bitki üreticimizden gelir. İçe aktarılmış çiçek böcek çekmez. Böcek türlerinin istediği çalı, taç ve leş noktalarını ise hiçbir kod yayımlamıyor | `FaunaSceneFeed.cpp` `flowerHeight` |
| H8 | 33. hayvan türü hatasız çizilmez (`kMaxBeastLooks` 32). `max_light` 5000'e izin verir, çizim 512'de keser | `CreatureInstances.cpp:44`, `InsectRender.cpp:34` |
| H9 | Performance sayfasında kuş ve balık yok. Overview "0 active" der, nedenini söylemez | `LivingWorldPanel.inl` |

**Canlı örnek (açık Studio, salt okunur).** Böcekler açık, yoğunluk 1,6, sınır 180, canlı sayısı **0**. `fauna.sample`: yedi türün hepsinde sıcaklık çarpanı 0. Yani soğuk dağ sahnesine çayır ayarı uygulanmış; motor doğru davranıyor ama panel bunu ilk ekranda söylemiyor ve soğuğa uygun böcek türümüz yok.

## 2. Karar: evet, üretim sistemi gerekli

Bitkide işe yarayan düzen canlıya uygulanır: **kısa tarif + tohum → motor içinde üretilen model.** Gerekçe:

1. **Çeşit.** Elle ya da Blender betiğiyle tür başına bir model çıkıyor. Tarif aynı aileden onlarca tür ve birey verir.
2. **Dağıtım.** Eldeki geyik, kurt ve tilki üçüncü taraf kökenli test varlığı, oyuna giremez. Üretilen canlı bizimdir ve pakete model dosyası değil birkaç KB tarif girer (H2'nin kalıcı çözümü).
3. **Test.** Tarif IPC'den sürülür; ajan tür üretir, ölçer, düzeltir.

**Nasıl bağlanır.** Aile `CreatureSource` üretir (iskelet, üç kademe, klip, doku). Bu, GLB ile **aynı** pişirme yoluna girer; çizim, gölge, RT, disk önbelleği ve poz seçimi değişmez. Tür JSON'unda `model.path` yerine `model.recipe` yazılır.

### 2.1 Tam prosedürel üretim (kullanıcı kararı, 26 Aralık)

Hedef GLB'leri C++'a kopyalamak değil, **orandan canlı üretmek**. Eldeki GLB ve Blender betikleri yalnız ölçüt ve yöntem kaynağıdır. Beş katman, hepsi parametreli:

| Katman | Nasıl | Kaynak |
|---|---|---|
| **İskelet** | Parametreden kurulur: bacak çifti sayısı, omur, boyun, kuyruk, kanat, oranlar. Rol ve zincir adları rig sistemiyle aynı | `RigTemplates.cpp` (`quadruped`, `insect6`, `avian`, `humanoid_detailed`) sözlük ve başlangıç oranı; sabit pozları kopyalanmaz |
| **Gövde** | Kemik çevresinde kapsül, elips ve kas hacimleri; yumuşak birleşim; tek kapalı deri. Ağırlık aynı hacimlerden | Ağ çıkarma: `MeshModifiers.cpp` ve `FoamSurface.cpp` örnek alınır |
| **Parça** | Göz, kulak, boynuz, gaga, pençe, yüzgeç, kabuk, telek, kanat zarı: sokete takılan parametreli parça | `insect_shape.py`, `sparrow.py` |
| **Yüzey** | Desen (benek, çizgi, maske, karın geçişi), kürk boyu, pul; dokuya pişer | `canid.py`, `sparrow_paint.py`, `insect_textures.py` |
| **Hareket** | Adım üreteci: bacak başına faz, basma oranı, kaldırma, omurga dalgası. Yürüyüş, tırıs, dörtnal, üçayak (böcek), sekme, sürünme, yüzme aynı üreteçten | `solveLeg`; insanda `RigWalkRecipe` |

**Çeşit üç yoldan gelir:** parametre, tohum ve ön ayar karışımı (`mix`: kurt 0,7 + kedi 0,3). Hayali canlı da böyle çıkar; ayrı mod gerekmez.

**Rig bağı iki yönlü değildir.** Üretilen canlı "karakter olarak sahneye ekle" ile `NodeHierarchy` + `RigAnatomy` alır; IK, denetimler, eklem sınırları, ağırlık boyama ve poz çekme hazır rig araçlarıyla çalışır. Sahnedeki elle düzenleme tarife geri yazılmaz; tarif değişirse yeniden üretilir.

**İnsan (kapı 4).** Plan sözleşmede yer aldı, aile sonra yazılır. İskelet `humanoid_detailed`, yürüyüş hazır `RigWalkRecipe`. İnsan sürü çiziminde değil sahne karakteri yolunda yaşar; bu yüzden karakter köprüsü (X5b) önce gelir. Yüz, el, saç ve giysi ayrı iştir; dört ayaklı ailesi kapı 2'yi geçmeden başlanmaz.

**Yapılmayacaklar.** Yeni çizim yolu yok. Var olan iyi GLB'ler silinmez: aile, `sparrow`, `wolf` ve `red_deer` ile yan yana önizlemede daha iyi olmadıkça onların yerini almaz. Hazır tür kütüphanesi büyütmek hedef değil; aile başına birkaç örnek tarif yeter.

**Aileler, kolaydan zora:** eklembacaklı → balık → dört ayaklı → kuş → kurbağa/kertenkele/yılan. Kuş ve dört ayaklı en riskli iki aile; K2 ve K3 kapalı kanatta takılmıştı, yöntem `sparrow.py`'deki gibi (dinlenme pozu kapalı kanat, telek başına kemik).

**Bütçe (değişmez).** Poz ≤ 8.000.000 bayt/model. Kademeler: böcek ≤ 8.500 / 700 / 80, balık ≤ 4.000 / 600 / 60, dört ayaklı ≤ 16.000 / 5.000 / 1.500, kuş ≤ 15.000 / 1.100 / 60 üçgen. Doku en çok 2048 / 512 / 128. RT toplamı 98.304 üçgen ve 3.072 canlı.

### 2.2 Gerçekçilik: üretim + sculpt + boya (kullanıcı kararı, 26 Aralık)

Üreteç doğru oranı, deriyi, UV'yi ve iskeleti verir; ince ayrıntı motorun hazır sculpt (`sculpt.*`) ve mesh boyama (`paint.*`) sistemiyle eklenir. Yeni sculpt ya da boya sistemi yazılmaz.

**Köprü (S1).** `fauna.author.add_editable`: kademe 0, tek nesne, ağırlıkları ve UV'siyle sahneye düz mesh olarak gelir. X5b iskeleti eklediğinde aynı nesneyi kullanır.

**Tarif değişince emek kaybolmaz (S2).** Elle yapılan iş tarifin içine değil, yanına **düzeltme katmanı** olarak yazılır:

- *Sculpt:* üretilen yüzeye göre fark; her nokta (bölge, UV) adresinde yüzey yönü çerçevesinde bir vektör, bölge başına 16 bit harita. Köşe numarası saklanmaz: tohum ya da parametre değişince köşeler değişir.
- *Boya:* `PaintLayerData` katmanları; UV bölge düzeni aynı kaldığı sürece doğrudan taşınır.
- Üretim sırası: tarif → yüzey → sculpt farkı → normal → boya → pişirme. Üç kademe aynı atlası kullandığı için fark üçüne de uygulanır; küçük ayrıntı uzak kademede normal haritasına düşer.
- Bölge listesi ya da UV düzeni değiştiyse (ör. boynuz eklendi) eşleşmeyen bölgenin düzeltmesi **atılmaz**, adıyla uyarı olarak bildirilir.

**Topoloji (S3).** Bugünkü deri kapalı, tek parça ve uyarlamalı **üçgendir**. Sculpt, boya ve oyun için yeterlidir; dirsek ve diz çevresinde düzenli kenar halkası yoktur. İnsan yüzü ve yakın plan için gerekir. Yol: önce eklem halkaları (bölge silindirik haritasında v = sabit çizgilerine oturan köşe sıraları), sonra yalnız gerekirse dörtgen ağ. Dörtgen ağ kapı 4'ten önce başlamaz.

**Kabul ölçütleri (her aile, her kademe; `creature_skin_test` ilk üçünü geyikte ölçüyor):**

| Ölçüt | Sınır |
|---|---|
| Kapalı, manifold, dejenere üçgen yok | 0 hata |
| UV çakışması (uzak yerlerden aynı doku noktası) | 0 |
| UV yoğunluğu p5 / p95, ortancaya göre | ≥ 0,5 / ≤ 1,5 |
| UV dikişi | Karın ve uzuv iç yüzünde; sırt ve yüz ortasından geçmez |
| Eklem 90° bükülünce hacim kaybı | ≤ %15, kendi içine geçme yok |
| Sculpt farkı: aynı tarif yeniden üretilince | Köşe sapması ≤ 0,5 mm |
| Boya: aynı tarif yeniden üretilince | Piksel aynı |

Son dört satırın testi henüz yok.

### 2.3 Az token'la üretim

Tarif JSON'u zaten kısa (~40 token); yeni dil yazılmaz. Token'ı keşif ve geri bildirim yiyor:

- `fauna.author.families` parametresizken yalnız ad ve bir satır özet; `{family}` ile o ailenin parametreleri. Hepsi birden dökülmez.
- `.build` kısa sayısal rapor: boyut (m), üçgen, en dar uzuv, ayak kayması (mm), uyarılar. Hata alanı adıyla ve geçerli aralığıyla söyler. Köşe, eklem ve klip dizisi dönmez.
- `.build` yalnız değişen alanı kabul eder (`draft` + `set`), tarif baştan gönderilmez.
- `.preview` tek görüntü: ön, yan, üst ve bir yürüyüş karesi yan yana, en çok 512×512.
- **Kabul:** yeni bir tür (ör. "kısa bacaklı benekli kedi") keşif dahil en çok 6 çağrı ve 2.000 token'la üretilir; sayı ölçülüp yazılır.

### 2.4 Görsel hızlı üretim (panel, X5)

- Önizleme büyük ve solda; sürgü sürüklenirken `draft` deri (~0,4 sn), bırakınca tam üretim. Üretim arka planda; eski istek iptal edilir, arayüz beklemez.
- Gövdede bölgeye tıkla → yalnız o grubun sürgüleri. Tıklama `SkinSample.region`'dan çözülür.
- "Çeşitler": altı tohum küçük resim, tıklayan seçilir. İki ön ayar arasında tek karışım sürgüsü (`mix`).
- Geri al/yinele tarif düzeyinde. "Projeye ekle" ve "Düzenlenebilir mesh olarak ekle" ayrı düğmeler.

### 2.5 Oyuna uygun saç ve tüy

Tel tel groom üretim içindir, oyunda taşınmaz. Mesafeye göre üç temsil:

| Nerede | Temsil | Durum |
|---|---|---|
| Karakter saçı, yele, kuyruk | **Kart**: groom dokulu alfa kesmeli mesh'e pişer. Ağırlık, gölge, RT, LOD ve boya hazır yoldan | YAZILDI: `hair.bake_cards`, `rt.hair.bake_cards`, Hair panelinde "Game Hair Cards" |
| Yakındaki sürü hayvanı | Kabuk tüyü (`fauna_fur.*`) | Var; GPU'da ölçülmedi, hedef 4 hayvanda ≤ 1 ms |
| Uzak | Doku ve normal | Var |

Kabuk için ucuzlatma sırası (C6, Claude; önce ölçülür): kabukları kademe 1 mesh'inden çizmek; piksel başına Voronoi yerine hazır döşenebilir kaplama dokusu; karma alfa kesme ve derinlik yazma ile dıştan içe çizmek.

Aile kürkü: X4 yele ve kuyruk için tel üretip `Hair::buildHairCards`'ı doğrudan çağırabilir (sahne gerekmez); ayrı groom sistemi yazılmaz.

## 3. Paketler

Yazan sırayla ilerler, başkasını beklemez. Eksik parça sözleşmeye göre testte taklit edilir.

### Codex · çekirdek, omurgalılar, tür yönetimi

| Sıra | Paket | Bitti ölçütü |
|---|---|---|
| X1 | **Tür kaydı güvenliği (H1, H3).** Kayıtta tür kimliği yüklemede ada göre eşlenir; eklenen tür boş başlar, silinen türün bireyleri düşer, kalan sürü yerinde kalır. Bozuk dosya yalnız kendi türünü kapatır, hata `fauna.status`'ta görünür. **Yeni tür verisi (A5) X1 derlenmeden dağıtılmaz** | Üç çekirdekte: tür ekle, sil, sıra değiştir → kalan bireylerin yeri bit bit aynı. Eski kayıt okunur |
| X2 | **Üretim çekirdeği.** `src/Fauna/Authoring/`: tarif okuma, mesh/iskelet/bacak çözücü araçları, `checkSource`, `bakeCreature(source)`, `writeCreatureGlb`, `model.recipe`, önbellek anahtarına tarif + sürüm. Mesh araçlarını ilk iş olarak `AuthoringKit.h`'de yayımla, A2 ve A3 onu kullanacak | Basit deneme gövdesi: tarif → pişirme ve tarif → GLB → pişirme aynı tabloyu verir. Aynı tarif aynı baytlar |
| X2b | **Gövde yüzeyi ve adım üreteci (§2.1).** `AuthoringKit`'e: hacim birleşiminden tek kapalı deri, ağırlık, UV ve üç kademe; çok bacaklı adım üreteci; `mix` çözümü (`presetParams`). Bugünkü `ellipsoid` göz ve böcek boğumu içindir, omurgalı gövdesi onunla kurulmaz | Omuz ve kalçada delik, iç yüz, kendini kesme yok; derinin tek parça olduğu sayılır. 2, 4, 6 ve 8 bacakta basan ayak ≤ 5 mm kayar. `mix` 0 ve 1 uçları ön ayarların aynısı |
| X3 | **Tür yönetimi (H4).** `fauna.species` dört grubu döndürür; tür başına `enabled` ve `density`; `fauna.reload`; projeye ait tür (`fauna.species_set` / `species_remove`, RTP içinde saklanır, `assets/`'a yazmaz) | Kapat/aç kalan türleri oynatmaz. Proje kaydet/aç sonrası tür durur |
| X4 | **Dört ayaklı ailesi.** Tek iskelet, oranla ayrışan ön ayarlar: toynaklı, köpekgil, kedigil, ayı, tavşan, sincap, domuz, keçi. Boynuz, yele, kuyruk, kürk boyu, desen. Klipler: idle, walk, run, graze, rest, alert | Modeli olmayan beş türün tarifi hazır. Ayak kayması ≤ 5 mm, rest pozunda zemine gömülme yok |
| X5 | **Studio yüzü ve IPC.** Living World'de "Create creature" sayfası: aile, ön ayar, parametreler (yalnız `Family::parameters()`), tohum, klip ve kademe seçimi, önizleme, "projeye ekle", GLB dışa aktarma. IPC/Python: `fauna.author.families`, `.build`, `.preview`, `.save`, `.export`. H9 da burada: Overview'da sıfırın baskın nedeni, Performance'ta kuş ve balık | Panelde yapılan her şey IPC'den de yapılır. 240 ve 640 px |
| X5b | **Karakter köprüsü.** `CreatureSource` → sahne karakteri: `NodeHierarchy`, `RigAnatomy`, ağırlık, klipler. IPC `fauna.author.add_character`. Rig koduna yalnız çağrı, değişiklik yok | Dört ayaklı ve böcek sahnede: `rig.preflight` temiz, IK denetimi kurulur, klip oynar, kaydet/aç sonrası aynı |
| X6 | **Kuş ailesi.** Serçe, karga, şahin, baykuş, ördek, martı oranları; tüneme, yürüme, uçuş, süzülme, suda yüzme | Kapalı kanat üç açıdan temiz. Temiz değilse klip yazmadan dur |
| X7 | **Uyarı ve ses (H5, H6, H7).** Ortak uyarı listesi: oyuncu, NPC, araç, ateş sesi; dört grup da okur, `fauna.disturb` hepsine gider. Ses tür JSON'unda `sounds` alanı. Scatter grubuna isteğe bağlı habitat etiketi (çiçek, çalı, taç) | C++'ta tür adı kalmaz. İçe aktarılmış çiçek etiketlenince arı gelir |
| X8 | **Yaşam alanı.** Tür başına bölge: scatter grubu, arazi maskesi ya da çizilen çokgen. Nüfus çarpanı tür başına (bugün hepsine tek çarpan) | Bölge dışında birey doğmaz. Bölge değişince diğer türler oynamaz |

### Antigravity · eklembacaklılar, su canlıları, davranış, veri

Prob işi bitti; hemen başla.

| Sıra | Paket | Bitti ölçütü |
|---|---|---|
| A1 | **Paket düzeltmesi (H2).** `package_player.ps1`: yerel oyun (`-Local`) modelleri kopyalar. Açık paket yalnız kendi ürettiklerimizi alır (kelebek, arı, uğur böceği, yusufçuk, çekirge); üçüncü taraf kökenli geyik, karaca, kurt, tilki, serçe, arı kuşu **girmez** ve betik bunu adıyla yazar. Liste elle tutulur, tahmin edilmez | Kuru koşuda iki paketin dosya listesi. Studio/Player açma, gerçek paket üretme |
| A2 | **Eklembacaklı ailesi** (`ArthropodFamily.cpp`). Parametreli aile: boğum oranları, 3 ya da 4 bacak çifti, 0–2 kanat çifti, anten, çene. `insect_kit.py`, `insect_shape.py`, `insects.py` yöntem kaynağıdır, beş tür ayrı ayrı kopyalanmaz; hepsi aynı ailenin ön ayarı olur. Ön ayarlar: arı, kelebek, uğur böceği, yusufçuk, çekirge + yeni: karınca, örümcek (8 bacak), geyik böceği, güve, yaban arısı. X2'yi beklerken ölçüleri (A4) çıkar | Beş eski tür GLB'siyle yan yana en az o kadar iyi. Her ön ayardan 5 tohum, hepsi `checkSource` geçer |
| A3 | **Balık ailesi** (`FishFamily.cpp`). Gövde kesiti, yüzgeç takımı, pul/benek deseni, omurga dalgasıyla `swim`. Ön ayarlar: sazan, alabalık, golyan, levrek, turna, küçük tropik | Üç mevcut balığın tarifi hazır. Yüzgeç zarı saydam |
| A4 | **Ölçü tablosu** `scripts/fauna/creature_reference.json`. X4 ve X6'nın türleri için boy, omuz, bacak/gövde oranı, kanat açıklığı, adım, çırpma hızı. Her sayının kaynağı yazılır; bulunamayan `null` kalır | 20 tür, kaynaksız sayı yok |
| A5 | **Tür verisi.** Soğuğa ve geceye uygun böcekler, A2/A3/X4 ön ayarlarına bağlı tür dosyaları, sahneye göre hazır ayar önerisi (dağ, çayır, kıyı, gece). X1 derlenene kadar dosyalar `assets/fauna/` dışında bekler | Şema testi geçer. 5 °C ve yağışsız gündüzde en az iki böcek türü uygun |
| A6 | **Yeni davranış, kendi çekirdeklerinde.** Yürüyen böcek (karınca izi, gövdeye tırmanma, örümcek), ördeğin suda yüzmesi, sincabın ağaca çıkması, şahinin küçük hayvan avlaması. Hepsi kayıtlı saatle, 30 ve 120 kare/sn'de aynı | Var olan türlerin yolları bit bit aynı. Her davranışa ayrı test ve bozma denemesi |
| A7 | **Kurbağa, kertenkele, yılan aileleri.** Yeni klip gerekirse adını yaz, `Clip` listesine Claude ekler | A2 ölçütleriyle aynı |
| A8 | **Kalite sayfası.** Tarif → GLB → `preview_sheet.py`: üç açı, bütün klipler, üç kademe, yanında referans GLB. `check_model.py` ailelere göre genişler | Bir komutla bir ailenin bütün ön ayarları |

### Claude · sözleşme, bağlama, çizim, kabul

| Paket | İş |
|---|---|
| C1 | Sözleşme başlığı ✔. IPC/Python kaydı, yetki, overlay, proje listeleri; ajan notlarını bağlama |
| C2 | H8: tür görünümü sınırını kaldırmak, çizim sınırını ayarla eşitlemek |
| C3 | Yeni klipler (saldırı, sıçrama, tırmanma, havada asılı) ve önbellek sürümü; A6 ve X4 istedikçe |
| C4 | Her kapıda canlı test ve GPU ölçümü (raster, gölge, RT) |
| S1 | Düzenlenebilir mesh köprüsü (§2.2), X5 taslağı oturunca |
| S2 | Sculpt ve boya düzeltme katmanı (§2.2), S1 ve kapı 2 görülünce |
| S3 | Eklem halkaları (§2.2), S2'den sonra |
| C6 | Kabuk tüyünü ölçüp ucuzlatmak (§2.5) |
| C5 | Yaşam döngüsü kararı: yavru, yuva, göç. Kapı 2 görülmeden tasarlanmaz |

### Kapılar (derlemeyi kullanıcı alır)

| Kapı | İçinde | Ne görülecek |
|---|---|---|
| 1 | X1, X2, X2b, X3, A1, A2, C2 | Studio'da tarifle üretilmiş karınca, örümcek ve kelebek; tür aç/kapat; eski projede sürü yerinde |
| 2 | X4, X5, X5b, A3, A4, A5 | Panelden canlı üretme; hiçbir hayvan ve balık boru gövde değil; dağ sahnesinde böcek var |
| 3 | X6, X7, X8, A6, A7, A8 | Kuşlar, uyarı ve ses, bölgeler, yeni davranışlar |
| 4 | İnsan ailesi | Kapı 2 görülünce paketlere bölünür |

## 4. Sahiplik (WORK_PACKAGES §2'ye ek)

| Alan | Yazar |
|---|---|
| `include/Fauna/CreatureRecipe.h` | Claude. Değişiklik isteği panoya |
| `src/Fauna/Authoring/`: çekirdek, `AuthoringKit.*`, `QuadrupedFamily.*`, `BirdFamily.*` | Codex |
| `src/Fauna/Authoring/`: `ArthropodFamily.*`, `FishFamily.*`, `AmphibianFamily.*`, `ReptileFamily.*` | Antigravity |
| `src/Fauna/*Host*`, `*SceneFeed*`, `Models/`, `Sound/`, `Population/`, `ModelSpec.h`, `Api/RtApiFauna*`, `RtApiAnimals.cpp`, `UI/LivingWorldPanel.*`, `FaunaUI.cpp`, `AnimalsUI.*` | Codex |
| `src/Fauna/{Animals,Birds,Fish,Insects}/`, `assets/fauna/`, `scripts/fauna/`, `package_player.ps1` (yalnız fauna bölümü) | Antigravity. X1 ve X3 süresince bu dört klasörün kayıt okuma ve tür açma işlevleri Codex'in; A6 X3'ten sonra başlar |
| `src/Fauna/Render/`, shader'lar, IPC/Python kayıt dosyaları, proje listeleri | Claude |

C++ işi kaynağa doğrudan yazılır; panoda derleme satırı varken yazılmaz. Yeni `.cpp` adları bağlama notunda verilir.

## 5. Sinsi başarısızlıklar

- Tür eklendi, eski projede sürü sessizce sıfırdan doğdu: X1 yok demektir.
- Paketli oyunda canlılar var ama hepsi boru gövde: model yüklenemeyince hata değil geçici gövde çizilir. `fauna.status.models` satırındaki `model` alanına bak.
- Tarif Studio'da güzel, Player'da farklı: ailenin `version()` değeri artırılmamış, disk önbelleği eski.
- Saç kartı pişti, görüntü iyi ama hayvan yürüyünce saç iki kat kayıyor: kartlar bağlama pozunda değil. Pozlu karakterde pişirip klibi oynatarak bak.
- Canlı yok, ayar açık: önce `fauna.sample` nedenine bak, yoğunluğu artırma.
