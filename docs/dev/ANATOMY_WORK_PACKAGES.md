# Anatomi iş paketleri (Antigravity üretir, Claude kabul eder)

> **Durum:** AKTİF — 2026-12-29. Codex'in 1B.2 at arka bacağından devam. Arka plan ve eski ölçümler: [CHARACTER_TISSUE_ROADMAP.md](CHARACTER_TISSUE_ROADMAP.md). Sıra ve kapsam için bu dosya geçerlidir.

## 1. Hedef: tek veri, iki ürün

| | Sinematik (Character Studio) | Eğitim (Player, veteriner öğrencisi) |
|---|---|---|
| Doku | kemik, kas, tendon, lif, fasya, yağ, deri | aynısı + bağ, kıkırdak, damar, sinir, toynak içi, organ |
| Ölçüt | deri inandırıcı şişer, kayar, hacim kaybetmez | yapı doğru yerde, doğru adla, kaynağı belli |
| Çıktı | kare başına deri farkı (bake) | katman kaldırma, seçme, soru, hareket altında inceleme |

Aynı kemik ve kas dosyası ikisini de besler. Damar ve sinir animasyon hesabına hiç girmez.

**Odak (kullanıcı, 2026-12-29): doğru hayvan hareketi ve davranışı.** Bu iş için doku listesi kemik, kas, tendon,
bağ, yağ, deri ve **deride görünen damardır** (30 Aralık kararı); sinir, organ ve iç damar beklemede. Doku hareketin **görünüşünü** düzeltir, hareketi üretmez:
eklem sınırı, ayak teması, ağırlık aktarımı ve zamanlama rig tarafının işidir. Kötü pozu kasla gizleme.

**Doğruluk kuralı.** Her yapı `source` ve `status` taşır: `draft` (tahmin), `sourced` (kaynakla
karşılaştırıldı), `reviewed` (veteriner hekim onayladı). `reviewed` değerini ajan YAZAMAZ.
Eğitim ekranı `draft` yapıyı açıkça "taslak" gösterir. Kaynak bulunamazsa alan boş kalır, uydurulmaz.
Kaynak metni ve çizimi kopyalanmaz. Dışarıdan 3B veri ancak lisansı yazılıp kullanıcı onaylarsa girer.

## 2. Yol haritasında değişen sıra

- Kuvvet ve XPBD (eski 1B.6, 1B.7) **ertelendi**. İğ biçimli üç kasla çarpışma çözmek, yanlış
  şekli doğru hesaplamaktır. Önce şekil ve hacim, sonra deri. Kas geometrisi hedefe ulaşmazsa açılır.
- Motor bağlantısı 1B.8'i beklemez, D-1 kabulünden sonra tasarlanır.
- Yeni tür (kurt, geyik) at arka bacağı bitmeden açılmaz.

## 3. Bugünkü durum (Claude, 2026-12-29)

- Üç at testi geçti: 40 kemik × 241 kare; kas; kalça düzeltmesi (en kötü hacim kaybı %19,2 → %1,1).
- Kemikler iyi bir taban. **Kaslar değil:** üç adet, daire kesitli, iki ucu sivri iğ. Kemiğe tek noktada
  değiyor, aralarında ve deriyle aralarında büyük boşluk var. Yarıçap uzunluktan bağımsız, yani kas
  kısalınca şişmiyor (`anatomy_viewer.html`, `drawGuide`).
- C++ `MusclePose` derlenip Python ile karşılaştırılmadı (`build_muscle_pose_port.bat`).

## 4. Her pakette geçerli kurallar

1. Tek seferde tek paket. Teslimden sonra dur, kabulü bekle.
2. Yalnız paketin dosyalarına dokun. `src/`, `include/`, `.vcxproj`, IPC ve Studio AN-5'e kadar kapalı.
   Bu dosyaların çoğu commit edilmedi: `git checkout`, `restore`, `clean`, `stash` YASAK.
3. Geometriyi yalnız Python hesaplar. Görüntüleyici çizer, aynı formülü ikinci kez yazmaz.
4. Her ağ düz `points` + `triangles` (indeksli). Türe özgü ad ve sayı JSON'da, kodda değil.
5. Testler bir dakikanın altında. Bağımsız testler aynı anda çalıştırılır. Eşik gevşetilmez;
   tutmuyorsa sayıyı yaz ve teslim et.
6. Teslim en çok 600 karakter: dosyalar, `PASS/FAIL` satırları, ölçülen sayılar, bilinen kusur.
   Görüntü repoya girmez. `%TEMP%\rt_antigravity_anatomi` kabulden sonra silinir.

Ortak komutlar:

```powershell
python -B scripts/test/check_anatomy_horse.py
python -B scripts/test/check_anatomy_muscles.py
python -B scripts/character/body_viewer.py RayTrophiStudio/assets/characters/bodies/horse.json --muscles --anatomy --clips walk gallop --out "$env:TEMP/rt_antigravity_anatomi"
```

### 4.1 Kim ne yapar (kullanıcı kararı, 2026-12-29)

**Neon** baş ajandır: yöntem, geometri, test tasarımı, son denetim ve `TESLIM` onundur.
**Helyum** onun alt ajanıdır: okuma, veri girişi, arayüz, test koşturma. Panodaki her `GOREV:` satırında `NEON:` ve `HELYUM:` işleri ayrı yazılır.

| Paket | Neon | Helyum |
|---|---|---|
| AN-1R | Üç düzeltmenin tamamı ve testleri | Kusur ölçümlerini ve testleri koşturur, sayıları döker |
| AN-2 (tek teslim) | Bağlantı ve kesit planı, kas–kas çakışması, son denetim | 13 yeni kasın `horse.json` girişi, `source` alanları |
| AN-3 + AN-4 (tek teslim) | Tendon yolları, kalınlık ölçümü, testler | Bağ listesi, eksik kas haritasının renkleri |
| AN-5 | Tamamı | Yalnız ölçüm koşturur |
| AN-6 | Tasarım ve son denetim | Arayüz |

- Aynı dosyaya aynı anda tek ajan yazar. Helyum'un yazdığını Neon okumadan teslim etmez.
- Test eşiğini ve ölçü tanımını Helyum değiştiremez. Kaynağı bulunamayan kas `draft` kalır.
- Paketler ancak öncekinin `KABUL` satırından sonra başlar.

### 4.2 Bütçe (kullanıcı kararı)

Bütün maliyeti tek kişi kendi cebinden karşılıyor. Aynı ölçüt için en çok **iki** ayar denemesi; tutmazsa sayıyı ve
tahmini nedeni `SORU:` olarak yaz ve dur. Büyük dosyayı baştan okuma, tam testi yalnız teslimden önce koştur.
Görselden 3B model çıkarma yapılmaz. Yeni türde oran ve siluet referansı yerel hazır modellerden alınır;
ağları ve dokuları kopyalanmaz, depoya girmez. İç anatomi kaynağı veterinerlik eserleridir.

## 5. Paketler

> **AN-1 KABUL (Claude, 2026-12-29, 23:22 sürümü):** 6 kas × 241 kare; dönme ≤ 6,2°, kemiğe girme ≤ %0,6, hacim ≤ %0,2,
> kare sırası farkı 0,0000°. Açık: tendonlar kasın içinde kalıyor, görünmüyor (AN-2 madde 0).

### AN-1 · Gerçek kas biçimi (yalnız mevcut üç kas)

Dosyalar: yeni `scripts/character/anatomy_muscle.py`, yeni `scripts/test/check_anatomy_muscles.py`;
`anatomy_mesh.py` (yalnız `package`), `anatomy_viewer.html`, `assets/characters/anatomy/horse.json`.

- `guides` kalkar, `muscles` gelir. Her kas: `id`, `name`, `origin`, `insertion`, `via`, `sections`,
  `tendon` (iki uç için ayrı oran), `source`, `status`.
- `origin` ve `insertion` tek nokta değil **bölgedir**: kemik + 3–8 ipucu noktası, her biri en yakın kemik
  köşesine bağlanır. Kasın uç kesiti bu bölgenin biçimini alır.
- `via`: kemiğe bağlı ara noktalar. Yol bunlardan geçen yumuşak eğridir, kemiğin içinden geçmez.
- `sections`: 5–7 kesit; genişlik, kalınlık, dönüş. Yassı kas yassı görünür.
- Hareket: kesit ölçeği hacmi sabit tutacak kadar büyür (`sqrt(L0/L)`), uçlar kemik bölgesinde kalır.
- Python her örnek kare için halka merkezi, yönü ve ölçeğini yazar. Görüntüleyici dinlenme kesitini
  bunlarla taşır. Kas, tendon, lif ve fasya katmanları aynı halkalardan çizilir.

Kabul (dinlenme + 241 kare): kapalı ağ, NaN yok; bağlantı kayması ≤ 0,1 mm; kas hacmi değişimi ≤ %5;
komşu kare arasında halka yönü sıçraması ≤ 15°; dinlenmede köşelerin %99'u kemiğe en çok 2 mm girer.
**Sinsi:** hacim testi geçer ama halkalar bükülüp ağ kendi içinden geçer. Dörtnal 23/48'e bak.

### AN-1R · AN-1 düzeltmesi (Claude kabul turu 1, 2026-12-29)

Tutan: yassı kesit, kemiği dolanan yol, hacim (gerçek ağda ≤ %0,2), `source`/`status` dürüst. Üç düzeltme:

1. **Halka yönü geçmişe bağlı.** `pose_state(prev_state=…)` yönü önceki kareden taşıyor; aynı poz, geliş yoluna
   göre rectus femoris'te 180°, gastrocnemius'ta 19°, gluteus'ta 13° farklı. Test aynı taşımayı geri aldığı için hep
   0,00 ölçüyor. `prev_*` parametreleri kalkar: ilk halkanın yönünü origin kemiği, son halkanınkini insertion kemiği
   verir, aradaki dönme farkı uzunluk boyunca yumuşak dağıtılır. Sonuç yalnız o karenin matrislerine bağlıdır.
   Kabul: kareler ileri, geri ve karışık sırayla aynı sonuç (≤ 0,01°); yürüyüş, tırıs ve dörtnalda, son kareden ilk
   kareye geçiş dahil, bağlandığı kemiğe göre komşu kare farkı ≤ 15°; sprint ve tekme rapor.
2. **Hareket ederken kemiğe giriyor.** Test yalnız dinlenmeye bakıyor. Uçlardaki ikişer halka hariç, 2 mm'den derin
   köşe: rectus femoris dörtnalda %30, sprintte %34; gastrocnemius sprintte %33. Yol, pozlanmış kemiğin
   yüzeyinden dolanmalı. Kabul: yürüyüş, tırıs, dörtnalda her karede ≤ %1; sprint ve tekme rapor (bilinen rig hatası).
   Testteki 25 mm'den derin girişi sıfır sayan sınır kalkar; içeride olma kararı kapalı kemik ağına göre verilir.
3. **Uçlar ve çizim.** Uç kesit yalnız bölgenin merkezini kullanıyor, bölge noktasına 17,6 mm'ye kadar uzak. Uç halka
   bölge noktalarının biçimini alır ve kemiğiyle taşınır; kabul: her bölge noktası uç kesite ≤ 3 mm. Görüntüleyici kası
   tendon bölgesinde ×0,68 daraltıyor, yani çizilen ağ test edilen ağ değil. Kas ve tendon biçimi Python'dan gelir.

Her yeni denetim, bilerek bozulmuş bir girdiyle FAIL verdiğini de göstermelidir (`--self-test`).
Bir ölçüt tutmazsa eşiği ya da ölçü tanımını değiştirme, sayıyı yaz.

### AN-1R2 · Yöntem değişikliği (Claude kabul turu 2, 2026-12-29)

Tutan ve KORUNACAK: kare sırasından bağımsızlık (0,0000°), hacim, bölgeye oturan uçlar, `--self-test`.
Kalan sorun rectus femoris: panoda 20,7°, 23:05 sürümünde 99,7°. İtme adımını ayarlamaya devam etme; neden o değil:

| Ölçüm (itme yok, genişlik ekseni yöntemi, sol) | yürüyüş | tırıs | dörtnal | sprint |
|---|---:|---:|---:|---:|
| Bugünkü ara nokta `[68, -62, 118]`: kare başına dönme / yolun bükülmesi | 13,6° / 82° | 13,3° / 91° | 17,9° / 103° | 20,8° / 103° |
| Ara nokta yok | 2,3° / 0° | 1,6° / 0° | 1,5° / 0° | 2,0° / 0° |

1. **Ara nokta fazla önde.** Kas kendi içinde 103° bükülüyor. Ara noktayı kemiğe yaklaştır; hedef bükülme dörtnalda ≤ 45°.
2. **Halka yönü genişlik ekseninden gelsin.** Teğeti teğete döndürme kalkar. `horse.json`'da kas başına `width_axis`
   (varsayılan kemiğin yan ekseni, X). Her halkada: eksenin origin ve insertion kemiğiyle taşınmış halleri uzunluk boyunca
   karıştırılır, teğete dik bileşeni alınıp birim yapılır. Bacak kasları bu eksene dik düzlemde büküldüğü için takla olmaz.
   Dik bileşen 0,3'ün altına inerse hata ver.
3. **Kemikten uzaklaştırma sade olsun.** Kemik başına bir kez, kendi uzayında işaretli uzaklık ızgarası (ağ zaten örtük
   yüzeyden çıkıyor); pozda ters kemik dönüşümüyle örneklenir. İtme yalnız merkez eğrisine, halkalar boyunca yumuşatılmış
   uygulanır, halkanın yönünü değiştirmez. Python üçgen döngüsü kalkar.
4. **Koddaki kemik adları kalkar** (`bind_muscles`, `needed_ids` ve `coxa…calcaneus` listesi). O taraftaki bütün kemikler
   kullanılır, uzaktakiler kutu testiyle elenir.
5. **Hız.** `package` yalnız `--clips` ile istenen klipleri paketler; şimdi 17 klibi (1.446 kare) hesaplıyor, 5 dakikada bitmedi.
   Hedef: kas testi ve iki klipli önizleme ayrı ayrı ≤ 60 sn.

Kabul: AN-1R ölçütleri aynen, eşikler değişmez. **Teslimden sonra dosyalara dokunma**; ölçülen sayı ile dosya aynı sürüm olmalı.

### AN-2 · Arka bacağın 13 yeni kası (tek teslim)

0. **NEON, önce bu:** tendon görünür olsun. Bugün kas ağı uçlara kadar kırmızı ve tendonu örtüyor. Python kas karnını
   tendon sınırında bitirir, tendon oradan kemiğe kadar sürer; geçiş yumuşak, basamak yok. Hacim ikisinin toplamıdır.
1. **NEON:** kas yerleşim planı ve koşut test. 16 kas 60 sn'de bitsin: iş parçacığı yerine süreç, `--muscles a,b` süzgeci.
2. **HELYUM:** `horse.json` girişleri, 4–5 kaslık üç grupta; her gruptan sonra yalnız o grubun testi.
   - Kalça: gluteus superficialis, tensor fasciae latae, biceps femoris, semitendinosus, semimembranosus.
   - Uyluk ve ön bacak: vastus lateralis, vastus medialis, tibialis cranialis, peroneus tertius.
   - Parmak kasları: yüzeysel ve derin fleksör, uzun ve yan ekstansör. Tendonlar topuk hizasında biter, gerisi AN-3.
3. **HELYUM:** bağlantılar kaynakla karşılaştırılır, `source` alanına eser ve sayfa yazılır. Bulunamayan `draft` kalır.
4. **NEON:** kas–kas çakışması ve son denetim.

Kabul: AN-1R ölçütleri 32 kasın hepsinde; derinin dışına taşma dinlenmede ≤ 1 mm; iki kasın çakışan hacmi küçük olanın
≤ %5'i. Uyluk kesitinde kemik ile deri arasının dolu oranını **raporla**.
**Sinsi:** kaslar tek tek düzgün, yan yana gelince birbirinin içinden geçer.

### AN-2F · Kas kütlesi: boşluğu doldurma (Claude ara incelemesi, 23:39 sürümü)

Tutan: tendon görünürlüğü (madde 0), 16 kasın yerleşimi, yeni deri ve çakışma testleri.
**Kusur (tarif eksikti, Claude):** çakışma ve taşma yasak, doluluk yalnız rapordu; kaslar inceltilerek geçiyor. Uylukta
ince şeritler ve büyük boşluk var. Elle kesit ayarını BIRAK, kesiti boşluk belirlesin:

1. **NEON · Büyütme (yalnız dinlenme pozunda, bir kez).** Halka artık elips değil, 16 yönde ayrı yarıçap `r[halka][yön]`.
   Başlangıç bugünkü ince kesit. Bütün kaslar birlikte küçük adımlarla (≈ 2 mm) büyür; bir yön şunlardan ilkine
   gelince durur: kemik + 1 mm, deri − yağ payı (başlangıç 8 mm), komşu kas + 0,5 mm, kasın `max_mm` sınırı.
   Sonra yarıçaplar komşu halka ve yönler arasında yumuşatılır; yumuşatma sınırı aşamaz. Tendon bölgesi büyümez.
2. **NEON · Pozda** aynı `r` tablosu taşınır, hacim ölçeği aynen uygulanır. Yön yöntemi ve uç bağlantıları değişmez.
   Görüntüleyici `rx/ry` yerine Python'un verdiği tabloyu çizer.
3. **HELYUM ·** `horse.json`: `sections` yalnız başlangıç; kas başına `max_mm`. Kaynaklar: 16 kasta da `source` boş,
   eser + sayfa yazılır, bulunamayan `draft` kalır.
4. **TFL (tensor fasciae latae):** ara noktası dörtnalda kası S biçiminde kırıyor, sprint 24'te genişlik ekseni 0,23'e
   iniyor ve test duruyor. Ara noktayı kaldır ya da pelvis ile diz arasındaki doğruya yaklaştır.
   Sprint ve tekmede bu hata testi durdurmaz, raporlanır.

Kabul (dinlenme): uyluğun dış yarısında, uyluk kemiği boyunun %25, %50 ve %75'inde kemik ile yağ payı arasındaki alanın
**≥ %70'i** dolu; çakışma ≤ %5; deriden taşma ≤ 1 mm. İç yarının oranı yalnız raporlanır, çünkü adduktor, gracilis
ve sartorius henüz yok; o boşluğu komşu kasla doldurma. Hareket: AN-1R ölçütleri; kas–kas çakışması raporlanır.
Testler: kabul testi ≤ 60 sn, `--self-test` ince kası da FAIL etmeli.
**Sinsi:** oran tutar ama kaslar şişirilmiş balon gibi durur; kas sınırları ve oluklar seçilebilmeli.

### AN-2M · Kalın kasın hareketi (Claude kabul turu, 23:49 sürümü)

Teslim sayıları doğru, eşik gevşetilmemiş. Tutan: tendon, dinlenmede dolu kas kütlesi, 12 kasın hareketi.
**Kök neden:** `_push_rings_clear_of_bones` kasın kalın yarıçapını kullandığı için merkez eğrisini fırlatıyor. Yol, dinlenme
boyunun katına çıkıyor: rectus 5,5, TFL 2,2, vastus medialis 3,3. Hacim ve katlanma hataları bunun sonucu. Claude denemesi (sol, üç klip):

| Kas | Kemiğe girme | Yol uzaması | Katlanan yüz |
|---|---|---|---|
| gastrocnemius | %0,3 → %0 | 1,03 → 1,03 | %1,4 → %0 |
| biceps femoris | %0 → %0 | 1,49 → 1,27 | %2,4 → %0,8 |
| gluteus medius | %0 → %0 | 1,45 → 1,33 | %6,0 → %3,0 |
| vastus medialis | %0 → %0 | 3,28 → 1,22 | %0,5 → %1,6 |

1. **NEON · İt değil, ez.** Merkez itmesi yalnız ince çekirdekle yapılır (yarıçap en çok 10 mm). Sonra her halkanın her yönü
   ayrı kısılır: (a) o yönde kemiğe kalan mesafe, (b) eğrinin iç tarafında `0,75 / eğrilik`. Hacim, kısılmayan yönlere
   ölçek 1,6'yı geçmeden dağıtılır. Komşu kare kararlılığı için kısma yönler ve halkalar arasında yumuşatılır.
2. **NEON · Biçim.** TFL gövdesi üstte kısa, gerisi uzun fasya: `tendon [0,06, 0,55]`, `max_mm 50`. Kutu gibi duran uçlar
   incelerek biter. Yan ekstansör deriden 2,4 mm taşıyor; tibialis cranialis ile peroneus tertius %9,7 çakışıyor.
3. **HELYUM · Kaynaklar.** 16 kasın `source` alanı (yol haritasındaki eserlerden, sayfa numarasıyla).
4. **HELYUM · Eklem açıları (H-1 hazırlığı).** Atın kalça, diz ve topuk hareket aralığı: yürüyüş, tırıs, dörtnal; yayın ve
   sayfa ile küçük tablo, `docs/dev/HORSE_GAIT_ANGLES.md`. Bulunamayan hücre boş kalır.

Kabul: kapı klipleri **yürüyüş ve tırıs**; dörtnal, sprint, tekme H-1'e kadar rapor. AN-1R ölçütleri, ters hacim yok, yol uzaması
≤ 1,4, katlanan yüz ≤ %3. Dış uyluk doluluğu %25'te ≥ 60, %50'de ≥ 70, %75'te ≥ 50 (diz yakını tendondur; Claude değiştirdi).

### H-1 · At hareketinin açıları

> **AN-2M KABUL (Claude, 2026-12-30).** Yöntem doğru, 32 kasın 29'u temiz. Rectus ve TFL'nin kalan hatası harekettendir: kalça 50°'den
> az büküldüğünde ikisinde de hacim hatası ≤ %1, kemiğe girme ≤ %0,3. Dış uyluk %25 doluluğu (56,9 < 60) açık kalır, AN-5'te kapanır.

**Kök neden (ölçüldü):** `rig_motion.py` `paw()` içinde arka tarağın havadaki eğimi sabit `22`: tarak öne yatık kalıyor, topuk bükülmüyor, bütün
katlanma kalçaya biniyor. Gerçek atta diz ile topuk birlikte bükülür; bizde ilişki yaklaşık 0. Bellekte denenen değerler (sol, 48 kare):

| Klip | Şimdi: kalça, diz–topuk ilişkisi | `22→-10`, `-24→-30`, `lift ×0,6` |
|---|---|---|
| yürüyüş | -48..16 (64°), 0,08 | -24..19 (43°), 0,86 |
| tırıs | -63..12 (75°), -0,07 | -33..16 (49°), 0,80 |
| dörtnal | -97..28 (126°), -0,16 | -53..30 (83°), 0,94 |

1. **NEON · Veriye taşı.** İki sayı `gait` verisine alınır: `hind_swing_lean` (varsayılan 22) ve `hind_reach_lean` (varsayılan -24). Varsayılanlar
   kodda kalır, köpek ve kedi değişmez. Aynı değişiklik `RigMotionSolver.cpp` `pawAt()` ile `Gait` yapısına ve okuyucusuna (C++ derleme yok).
2. **NEON · At değerleri.** `motions/ungulate.json` tablodaki değerlerden başlar; geyik aynı dosyayı kullanır, onu da ölç. Sprint için `stride` da
   kısaltılabilir. Dörtnalda kalan açının bir kısmı pelvise verilebilir (`flex`).
3. **NEON · Test.** `scripts/test/check_horse_gait.py` (≤ 20 sn): aşağıdaki ölçütler, bir de bozuk girdiyle kendini sınama.
4. **HELYUM.** (a) 16 kasın boş `source` alanı; bulunamayan boş kalır, teslimde sayısı yazılır. (b) Atın uyluk / kaval kemiği boy oranı, yayın ve
   sayfa ile, `HORSE_GAIT_ANGLES.md`'ye; bizde 0,307 / 0,419 m, uyluk kısa görünüyor. Yalnız rapor, iskelete dokunma.

Kabul:
- kalça bükülmesi: yürüyüş ve tırıs en çok 50°, dörtnal en çok 60°; açıklık: yürüyüş ≤ 45°, tırıs ≤ 55°, dörtnal ≤ 90°. Sprint rapor.
  Bunlar kas sınırından gelen motor hedefidir, yayın değeri değil (yayımlanmış yürüyüş üst sınırı 33°);
- diz–topuk ilişkisi ≥ 0,7; ayak yerdeyken hedeften sapma ≤ 1 mm; tırnak havadayken yere girmez; kare başına kalça adımı bugünkünden büyük değil;
- `check_anatomy_muscles.py` yürüyüş ve tırısta yalnız %25 doluluk hatası verir. Dörtnal rapor;
- köpek, kedi, kurt pozları değişiklikten önceki ile birebir aynı.

### Q-1 · Hareket denetçisi (CODEX; H-1 ile aynı anda yürür)

Atın kalça hatası aylarca görülmedi, kaslar ortaya çıkardı. Aynı türden hatalar öbür hayvanlarda da olabilir. İstenen: bir komutla
bütün dört ayaklıları ölçen ve en kötüleri sıralayan araç. İleride ajanlar ürettikleri animasyonu da bununla sınar.

**Yalnız yeni dosyalar:** `scripts/test/check_motion_quality.py` ve `docs/dev/MOTION_QUALITY.md`. `rig_motion.py`, `RigMotionSolver.cpp`,
`motions/`, `rigs/` ve anatomi dosyaları şu an Antigravity'de: oku, DEĞİŞTİRME. Bulduğun hatayı düzeltme, raporla.

1. **Kapsam:** `plan: quadruped` olan bütün iskeletler, kendi yürüyüş seti (`rig.motions["gaits"]`; modüldeki genel `GAITS` değil, Claude
   bu tuzağa düştü). Süre kalırsa eylemler (`rig_actions.py`). Kuşlar kapsam dışı.
2. **Ölçüler,** her bacak ve klip için: yerdeyken ayak kayması (mm), zemine girme (mm), eklem açıklığı ve sınıra dayanma, diz–topuk
   ilişkisi, kare başına en büyük açı ve ivme sıçraması (döngü başı–sonu dahil), sol–sağ faz farkı düşülünce simetri. Boya bağlı ölçüler
   kalça yüksekliğine bölünerek de yazılır; yoksa fare ile at kıyaslanamaz.
3. **Çıktı:** en kötü 15 bulgunun tablosu (hayvan, klip, bacak, kare, ölçü, değer) ve `--json`. Eşik yalnız kesin fizik hatalarında FAIL verir
   (kayma, zemine girme, NaN, sıçrama); eklem açıları için yayın kaynağın yoksa eşik uydurma, sıralı rapor ver.
4. **Karşılaştırma:** `--save` ve `--compare` ile iki sürüm arasında değişen hayvan ve klipleri listeler. Temel sürüm `git show HEAD:` ile
   `%TEMP%\rt_codex_q1` içine alınır, iş bitince silinir. H-1'in "köpek, kedi, kurt değişmedi" sözünü bu sınayacak.
5. **Kendini sınama:** `--self-test` her ölçüyü bilerek bozulmuş pozla yakalar.

Kabul: tam koşu ≤ 60 sn; HEAD sürümünde atın sol arka kalçası tırısta 75° ± 2, dörtnalda 126° ± 2, diz–topuk ilişkisi 0,2'nin altında çıkar
(Claude'un bağımsız ölçümü); self-test tam; belge ≤ 80 satır ve ilk 15 bulguyu içerir. **Sinsi:** "0 bulgu" çoğu zaman ölçmeyen araçtır.

> **H-1 ve Q-1 KABUL (Claude, 2026-12-30).** Dörtnal kalça açıklığı 126° → 83°; kasların bütün ölçütleri tuttu (yalnız %25 doluluk açık).
> C++ tarafı derlenmedi. Uyluk kemiği kısa olabilir (0,307 / 0,419 m), ama denemede dizi 8 cm indiriyor ve yazılan oranların kaynağı
> zayıf: iskelete dokunulmaz.

### İLKE · Yalnız deride görünen etki (kullanıcı kararı, 2026-12-30)

Kemiği animasyon ve fizik hareket ettirir, kas ÇEKMEZ. 16 kaslı Python modeli çevrimdışı başvurudur ve **donduruldu**: yeni kas, bağ, lif
eklenmez. Oyunda kas ağı, SDF, çarpışma çalışmaz; yalnız önceden hesaplanmış deri düzeltmeleri ve ucuz bir yağ yayı çalışır.
Eski AN-3 (bağ), AN-4 (yağ haritası), AN-6 (inceleme kipi) **askıda**; AN-5'in yerini D-1 alır.

### D-1 · Kaslardan deri düzeltmesi (ANTIGRAVITY)

Dosyalar: yeni `scripts/character/skin_effects.py`, `scripts/test/check_skin_effects.py`; `body_viewer.py/.html` A/B düğmesi.

1. **NEON · Kaynak.** Deriye yakın kaslar: gluteus medius ve superficialis, TFL, biceps femoris, semitendinosus, vastus lateralis, gastrocnemius;
   tendon olarak yalnız topuk (Aşil) ve ön parmak ekstansörü. Deri farkı = kas yüzeyinin **kemiğe göre** dinlenmeden sapması, yağ
   kalınlığıyla yumuşatılmış. Öteki kaslar deriye etki vermez.
2. **NEON · Sıkıştırma.** Fark, bacak başına **en çok 12 biçime** (blend shape) indirilir; ağırlıkları yalnız kalça, diz, topuk açısından
   hesaplanır. Zaman ya da klip adı girdi olamaz. Eğitim: yürüyüş, tırıs, sprint; **sınama: dörtnal ve tekme** (eğitimde yok).
3. **NEON · Biçim.** `muscle_pose.py` `targets()` / `coefficients()` düzeni korunur ki C++ `MusclePose` aynı veriyi oynatsın. Mevcut hacim
   düzeltmesi (`horse_correctives.py`) çift sayılmaz: sıra yazılır, birlikte ölçülür.
4. **HELYUM.** Ölçüm tablosu; `HORSE_GAIT_ANGLES.md`: teslimde geçen "He 2023" belgede yok, silinen yürüyüş sınırları (PeerJ 2023) geri konur,
   doğrudan okunmamış kaynak "doğrulanmadı" diye işaretlenir. `source` alanlarını aramayı bırak.

Kabul: sınama kliplerinde 12 biçim, tam hesaba göre ortalama hata ≤ 2 mm, en kötü ≤ 8 mm; gövde hacmi ≥ %98,8; sıkışan yüz sayısı A'yı
geçmez; komşu kare titremesi A'dan fazla değil; dinlenmede fark 0; test ≤ 60 sn. Teslimde **etkinin büyüklüğü** de yazılır (bölge başına en
büyük mm). **Sinsi:** bütün ölçütler etki sıfıra yakınken de tutar; dörtnalda kalça ve arka uylukta en az 5 mm hareket görünmeli.
A/B kararını kullanıcı gözle verir; kazanan kalır, kaybeden kod silinir.

### D-1K · Kas çizgisini kabartma dokusuna almak (AŞAMA 1 KABUL, gerisi D-1L)

> **D-1 KISMİ KABUL (Claude, 2026-12-30).** Sıkıştırma, hacim, titreme ve dinlenme tutuyor (dörtnal ortalama 0,21, en kötü 2,7 mm). Tek FAIL
> tekme 14,5 mm: kalça 56° açılıyor, eğitimde en çok 26° vardı; tekme eğitime katılınca 7,5 mm. Eğitim kliplerini Claude dar seçmişti.
> **Görüntüde A ile B zor ayrılıyor**, bazı yerler çukur gibi. Neden: uylukta deri ağı kenarı 22,6 mm, kaslar arası oluk 20–30 mm. Ağ bu
> çizgiyi taşıyamaz; şekli büyütmek balon yapar.

Dosyalar: `skin_effects.py`, `check_skin_effects.py`, `body_viewer.py/.html`, gerekirse yeni `scripts/character/muscle_relief.py`. Kas modeli
(`anatomy_muscle.py`, `anatomy/horse.json`), `motions/`, `rigs/` ve C++ değişmez. Pişen doku dosyası depoya yazılmaz, üretimle oluşur.
Önce 1'i bitirip testi PASS yap, sonra 2'ye geç. Aynı ölçüt için en çok iki ayar denemesi; tutmazsa sayıyı yaz ve dur.

1. **Eğitim pozları klipten değil açı ızgarasından:** kalça, diz, topuk açıları iskelet sınırları içinde örneklenir (eylemler dahil), bütün
   klipler yalnız sınamadır. İki uçta da taşma ölçülür. `DELTA_CLAMP_M` sprint ve tekmede değerleri kesiyor: sert kesme yerine yumuşak doyma.
2. **İnce çizgi dokuya:** 7 yüzey kasının sınırları ve topuk tendonu, çevrimdışı kas modelinden deri UV'sine **kabartma** olarak pişirilir
   (dinlenme oluğu + gerilme oluğu, en çok iki doku). Şiddeti D-1'in açı ağırlıkları sürer. Oyunda maliyet iki doku okumasıdır.
   Kaba şekil (≥ 5 cm) blend shape'te, ince çizgi dokuda kalır; ikisi aynı oluğu iki kez saymaz.
3. **Görüntüleyici:** A (mevcut), B (yalnız şekil), C (şekil + kabartma); yan ışık düğmesi.

Kabul: D-1 ölçütlerinin hepsi, tekme ≤ 8 mm dahil; dokunun dikişinde sıçrama yok; dinlenmede C, B'ye göre yalnız ince oluk ekler. Son karar
kullanıcının A/B/C bakışıdır; kaybedenler silinir. **Not:** C++ `MusclePose` ağırlıkları kas boyundan hesaplıyor, D-1 açıdan: veri düzeni uyuyor,
sürücü uymuyor. Motora taşırken sürücü değişecek.

### D-1L · Sık ağ ve pişmiş normal (CODEX, BAŞLADI; tarif 01:20'de değişti)

> **D-1K aşama 1 KABUL (Claude, 2026-12-30).** Açı ızgarası doğru yöntem: dörtnal 4,7, tekme 8,31 mm. 8 mm Claude'un seçtiği yuvarlak bir
> sayıydı; tek uç nokta için **tekme sınırı 10 mm** yapıldı, dörtnal 8 mm kalır. D-1K madde 2 ve 3'ün yerini bu bölüm alır.

**Yön (kullanıcı kararı, 2026-12-30): tek kaynak sık ağdır.** Sinematik sık ağı doğrudan çizer; oyun seyrek ağı, sık ağdan pişmiş normal haritasıyla
çizer. Elle çizilen ayrı yükseklik resmi YOK. Önceki tarif (yandan izdüşen iki resim) geçersizdir.

1. **`scripts/character/muscle_relief.py`, sık ağ:** gövde ağı istenen bölgede iki kez bölünür (23 → ~6 mm), geçiş kenarında çatlak yok, deri ağırlıkları
   taşınır. 7 yüzey kasının komşuluk sınırına oluk, topuk tendonuna sırt **konum** olarak işlenir: 15–25 mm geniş, dinlenmede en çok 1,5 mm, en gergin
   ızgara pozunda en çok 4 mm. Sınır en yakın kasın kimliğinden çıkar ve yumuşatılır. Sol ve sağ aynalı.
2. **Pişirme:** sık ağın normali seyrek ağa göre iki haritaya yazılır (dinlenme, gerilme). Python gövdesinin UV'si yok: önizlemede dörtgen başına küçük
   kare (1 piksel kenar payı) yeter. Motorda UV atlası ve normal pişirme hazır (`GameFurBaker.cpp`, `UV::atlas`); işlev UV'den bağımsız yazılsın.
3. **Şiddet:** gerilmenin ağırlığı bacak başına 0–1 tek sayı, yalnız kalça/diz/topuk açısından; dinlenmede 0. Sık ağ ve harita aynı sayıyı kullanır.
4. **Görüntüleyici:** **A · Mevcut**, **B · Oyun** (seyrek ağ + şekil + pişmiş normal), **C · Sinematik** (sık ağ), **Yan ışık**. Köşe sayısı ve kare süresi yazılır.
5. **`scripts/test/check_muscle_relief.py`** (≤ 30 sn, `--self-test`): oluk derinliği/genişliği, çatlak yok, sol–sağ eşit, dinlenmede gerilme 0, komşu karede ağırlık
   sıçraması yok, B ile C normalleri arasındaki açı farkı (ortalama ≤ 5°), her kas sınırı gerçekten var (düz ağ FAIL).
6. **Bölgeye bağlı olma:** kod kalçayı adıyla bilmez. Girdi bir bölge verisidir (yüzey kasları, tendonlar, sürücü eklemler); G-1 aynı kodu tüm gövdede kullanır.

Kabul: iki test PASS (`check_skin_effects.py` tekme sınırı 10 mm, başka eşik değişmez), A/B/C aynı karede çalışır, konsol hatasız; teslimde bakılacak üç kare.
**Sinsi:** çizgi kas yerine leke gibi durabilir; gluteus–biceps ve biceps–semitendinosus oluğu yan ışıkta tek, sürekli çizgi olarak seçilmeli.
C++, `motions/`, `rigs/`, `anatomy/horse.json` değişmez.

### G-1 · Tüm gövdenin yüzey anatomisi, at (ANTIGRAVITY, BAŞLADI)

Kalça **yöntem denemesiydi**: 16 kasın hacmi tek tek kuruldu. Gövdenin kalanı öyle YAPILMAZ. Deride görünen her kas yalnız bir **yüzey yaması**dır: başlangıç,
bitiş, genişlik, kabarma (mm), kenar oluğu (mm), hangi eklem açısıyla gerildiği. Hacim ağı, kas uzunluğu çözücüsü ve bölge başına ayrı paket yok.

- **Dosyalar:** yeni `RayTrophiStudio/assets/characters/anatomy/horse_surface.json`, yeni `scripts/test/check_surface_anatomy.py`. Başka dosya değişmez
  (Codex aynı anda D-1L'de).
- **Boyun:** brachiocephalicus, sternocephalicus, aralarındaki şah damarı oluğu, splenius, trapezius, serratus ventralis (boyun).
- **Omuz ve göğüs:** supraspinatus, infraspinatus, deltoideus, triceps (uzun ve yan baş), pectoralis descendens ve ascendens, kürek kemiği çıkıntısı.
- **Ön bacak:** extensor carpi radialis, ortak parmak uzatıcısı, ulnaris lateralis, arka yüzde bükücü tendonlar, bilek ve dirsek kemik çıkıntıları.
- **Gövde:** latissimus dorsi, serratus ventralis (göğüs), obliquus externus, longissimus kabarıklığı, kaburga izi, kalça kemiği çıkıntısı.
- **Baş:** masseter, yüz kemiği sırtı. Göz, ağız ve burun mevcut baş işinde kalır.
- **Arka taraf:** D-1'in 7 yüzey kası aynı biçime çevrilir, yeniden ölçülmez.
- Her yama eklem yerel uzayında yazılır, kaynağı ve güveni (kesin / yaklaşık) belirtilir. Hazır ağ ya da çizim kopyalanmaz.

- **NEON:** veri biçimi, yamaların yeri ve ölçüleri, sürücü eklemler, son denetim. Önce biçimi ve boyun bölgesini kur, sonra kalanı aynı biçimle doldur.
- **HELYUM:** her kas için başlangıç/bitiş kaynağını bulup tabloya yazar, D-1'in 7 kasını biçime çevirir, testi yazar ve koşturur. Kaynağı olmayan sayı
  "yaklaşık" yazılır, uydurulmaz. Yer ve ölçü kararı vermez.
- Aynı ölçüt için en çok iki deneme; tutmazsa sayıyı yaz ve dur.

**Test (≤ 30 sn, `--self-test`):** her yamanın uçları ve orta çizgisi deriye ≤ 40 mm; komşu yamalar arasında ad verilmemiş boşluk listelenir; sol–sağ aynalı; sürücü
eklemler rig'de var; kabarma ≤ 20 mm, oluk ≤ 4 mm. Bölgeler ayrı ayrı değil **tek teslimde** gelir.

**Sonrası (G-2):** D-1L kodu bu veriyle tüm gövdede koşar; tek A/B/C bakışı, tek kullanıcı kararı. Kurt ve öteki dört ayaklılar aynı yama listesini kendi
oranlarıyla kullanır. Motora geçiş G-2 onayından sonra tek pakettir.

> **G-1 KABUL (Claude, 2026-12-30).** 35 yama, 6 bölge, test PASS. G-2'de düzeltilecek üç şey: (1) arka bacak genişlikleri kalça denemesinden geldi ve dar
> (biceps femoris 46 mm); G-2 bunları deri üstündeki gerçek kas izinden yeniden alır. (2) 2815 köşe hiçbir yamaya yakın değil; baldırın ön ve yan yüzü eksik,
> toynak, kulak ve kuyruk ise bilerek boş. (3) Bütün `source` alanları boş, ölçülerin hepsi "yaklaşık".

> **D-1L KISMİ KABUL (Claude, 2026-12-30).** Boru hattı doğru: iki test PASS, çatlak yok, B ile C gözle aynı. **Görünüş kalmadı:** kas çizgisi ilk kez
> seçiliyor ama (a) bölünen bölgede kareli desen var, (b) çizgiler titrek ve kırık, damar ya da yara izi gibi, (c) bölgenin sırt ve böğür kenarı belli oluyor.

### D-1M · Pürüzsüz sık ağ ve pürüzsüz çizgi (CODEX, BAŞLADI)

Dosyalar D-1L'nin aynısı. Üç kök neden, üç düzeltme:

1. **Kareli desen** (kullanıcının teşhisi doğru): `muscle_relief.subdivide` her dörtgeni doğrusal bölüyor; yeni köşeler eski düz yüzün üstünde kalıyor, eski poligon
   sınırları kırık çizgi olarak duruyor. **Yeni bölme yöntemi yazma:** gövde zaten `body_cage.py` / `BodyCage.cpp` içinde kemik ağırlıklarıyla birlikte
   Catmull–Clark ile bölünüyor. Sık ağ aynı kuralın bir ya da iki ek seviyesidir; komşu yüzler hesaba katılır, sonra yalnız istenen bölge tutulur ve kenarı
   dikilir. Kaba köşeler ≤ 1 mm oynar. Şekil farkları aynı ağırlıklarla taşınır. Normal pişirme bu yüzeyden yapılır.
2. **Titrek çizgi:** sınır, en yakın kasın kimliğinin değiştiği üçgen kenarlarından geçiyor. Her kas çifti için tek bir yol çıkarılır, deri üstünde yumuşak eğriye
   (spline) oturtulur, oluk bu eğriye olan uzaklıktan hesaplanır. Kısa kopuk parçalar (< 60 mm) atılır; oluk uçlara doğru söner.
3. **Bölge kenarı:** etki ve normal farkı kenarda en az 60 mm'de söner.

Testte bugünkü hatayı yakalayacak iki yeni ölçü: oluktan uzak yerlerde sık ağ normali ile eğri yüzey normali arasındaki fark (P95 ≤ 1°) ve çizginin 40 mm'deki
yön değişimi (P95 ≤ 25°). **Bugünkü ağ ikisinde de FAIL vermeli**; vermiyorsa ölçü yanlıştır. En çok iki deneme.

> **D-1M KISMİ KABUL (Claude, 2026-12-30).** Karelenme bitti, çatlak 0, testler PASS (yalnız koşunca 26 sn). **Çizgi fikri yanlıştı (Claude'un tarifi):** düz deriye
> kazınan ince oluk kas değil çizik gibi duruyor, uyluğu yatay kesiyor. Gerçek atta görünen şey kasın geniş kabarmasıdır; oluk iki kabarmanın buluştuğu yerdir.

### G-2 · Tüm gövde, kabaran kaslar (ASKIDA, BAŞLAMA)

> **Kullanıcı itirazı (30 Aralık, haklı):** deriyi kas deforme eder; kasın kendisi doğru yapıda değilse taklit kabarma da bozuk görünür. Aşağıdaki 2. madde
> (elle verilen yama kabarması) bu yüzden uygulanmaz. 1. madde (tüm gövde bölme) geçerli kalır.
>
> **Bugünkü kodun eksiği:** `skin_effects.full_delta_side` deriyi kasın üstüne oturtmuyor. Kasın yalnız dinlenmeye göre **farkını** alıyor, %65 ile çarpıp 16 mm'de
> doyuruyor. Dinlenmede deri kas biçimini hiç taşımıyor; bu yüzden biçim sonradan çizgiyle taklit edildi.
>
> **Yarın bakılacak yön (Claude tarif yazar, kullanıcı onaylar):**
> 1. Kaslar gerçek hacim ve yerleşimiyle: yüzey kaslarının sırası, kalınlığı ve tutunduğu yer; önce kas tek başına, derisiz bakılıp onaylanır.
> 2. Deri = kasların dış yüzeyi + yağ ve deri kalınlığı; üstünde kayan, kopmayan bir örtü. Oluk ve kabarma buradan kendiliğinden çıkar.
> 3. Bu hesap çevrimdışıdır; sonuç sık ağa, oradan oyun için şekle ve normale pişer. "Oyunda kas hesabı yok" kararı değişmez.
> 4. Açık soru: gövdenin bugünkü dış biçimi mi kasa uyacak, kas mı gövdeye sığdırılacak. Kalçada dene, tek görüntüyle karar ver, sonra tüm gövde.

1. **Sık ağ bütün gövdedir (kullanıcının dikiş uyarısı):** yerel bölme ve dikiş yelpazesi sökülür. `body_cage.subdivide` tüm gövdeye uygulanır (bir seviye ~92 bin,
   iki seviye ~368 bin köşe; ikisi de ölçülür). T-kavşağı, geçiş üçgeni ve bölge kenarı kalmaz; ağ baştan sona dörtgendir. Oyun ağı 23.002 köşede hiç değişmez.
2. **Kas = kabarma:** `anatomy/horse_surface.json` yamaları kullanılır. Yama kesiti geniş ve yuvarlak tepe (yan sınırda sıfır eğim), uçlara doğru incelir. Komşu iki yama
   yumuşak birleşir, oluk kendiliğinden çıkar; ayrıca çizgi kazınmaz. En yakın 3B kas kimliğinden sınır çıkarma sökülür. Damar oluğu (`jugular_groove`) ve tendon ayrı kalır.
3. **Gövde şişmez:** yama yüksekliği dinlenmede gövdenin bugünkü siluetine göre artı/eksi dağıtılır; hacim farkı ≤ %1, siluet kayması ≤ 6 mm.
   Gerilme yalnız yamanın `driver_joints` açılarıyla, 0–1.
4. **Veri düzeltmesi:** bu pakette `horse_surface.json` da değişebilir. Arka yama genişlikleri gerçek kas izine çıkar (biceps femoris 46 mm değil, uyluğun yan yüzünün
   büyük bölümü); baldır yamaları eklenir. Lifler uyluk boyunca iner, yatay kesmez.
5. **Görüntüleyici:** A/B/C aynı düğmeler, tüm at; ek olarak **yama renkleri** düğmesi (hangi kas nerede).

Test: `check_muscle_relief.py` yeni kurala çevrilir, eski çizgi ölçüleri silinir; T-kavşağı 0, dörtgen dışı yüz 0, hacim, siluet, sol–sağ, B/C normal farkı ≤ 5°, komşu kare sıçraması.
Süre ≤ 30 sn. C++, `motions/`, `rigs/` değişmez; commit yok. En çok iki deneme. **Sinsi:** kabarma balon gibi durabilir; 5 m'den bakınca at, 1 m'den bakınca kas görünmeli.

### D-2 · Yağ salınımı (D-1 kabulünden sonra, BAŞLAMA)

Karın, sağrı ve boyun altında birkaç yaylı bölge (`SecondaryMotion` yolu); ayak basma darbesiyle titrer. Ağ çözümü yok.

### H-2 · Denetçinin bulduğu hareketler (CODEX)

Önce `check_motion_quality.py`: ilk 15 listesinin hepsi aynı ölçü (konum ivmesi), öteki hatalar görünmüyor. Ölçü başına en kötü 3 yazılsın.
Sonra yalnız **veriyle** (`motions/*.json`, `rigs/` içindeki motions seçimi) düzelt; çözücü kodu, C++ ve iskelet ölçüleri değişmez:

1. at ve geyik `stalk`: diz–topuk ilişkisi -0,29, kalça açıklığı 75°. H-1 anahtarları (`hind_swing_lean`, `hind_reach_lean`) bu klipte yok.
2. ayı `gallop` / `sprint`: kalça açıklığı 118° / 131°, bütün hayvanların en kötüsü.
3. kedi sağ ön dirsek: yürüyüş, dörtnal ve sprintte rig sınırını 6,35° aşıyor; sprintte karede 33° dönüyor.

Kabul: üçünde de ölçü iyileşir, hiçbir FAIL yok, ayak kayması 0; `--compare` yalnız hedeflenen hayvan ve klipleri değişmiş gösterir.
Ayının ayarı köpeği değiştirmemeli. Hedef sayıyı uydurma; önce/sonra tablosu ver.

### H-3 · Eylemler ve kalan türler (CODEX)

> **H-2 KABUL (Claude, 2026-12-30).** Üç hedef de düzeldi, 48 klip bit-eşit, 0 FAIL.

**DOKUNMA:** `motions/ungulate.json` ve at/geyik (Antigravity D-1 bu kliplerle ölçüyor), `body_viewer.*`, `skin_effects.py`, `horse_correctives.py`,
`muscle_pose.py`, çözücü kodu, C++, iskelet ölçüleri.

1. **Denetçi eylemleri de ölçsün** (`rig_actions.py` `solve()`): zıplama, yatma, yuvarlanma, saldırı, tekme ve iskeletin kendi listesindeki
   her eylem. Döngü olmayan klipte baş–son birleşimi ölçülmez. Zemine girme yalnız ayakla değil, `body_contacts` ve `limb_contacts`
   küreleriyle ölçülür (yatma ve yuvarlanmada gövde değer). Havadayken ağırlık merkezinin düşüşü 9,81 m/s² ile kıyaslanır.
   `--self-test` her yeni ölçüyü bozuk girdiyle yakalar.
2. **Veriyle düzelt:** (a) vaşak ve puma: kedide yaptığın düzeltmenin karşılığı, vaşak yürüyüşünde topuk sınırı 2,8° aşılıyor; (b) tilki ve
   çakal dörtnalında ön bilek sınırı 4,3° / 1,2° aşılıyor; (c) ayı yürüyüşünde diz açıklığı 83°, karede 15°; (d) eylemlerde en kötü üç bulgu.
3. **Bekçi:** `check_horse_gait.py` kedi özeti artık bilerek eski, test FAIL veriyor. Köpek ve kurt sınaması kalsın, kedi satırı çıksın.

Kabul: eylemler dahil tam koşu ≤ 60 sn; sınır aşımı hedeflenen kliplerde 0; `--compare` yalnız hedeflenenleri değişmiş gösterir; at ve geyik
bit-eşit; hiçbir ölçü iyileşirken aynı klipte başkası belirgin kötüleşmez (kötüleşen varsa tabloya yaz). Veriyle düzelmeyen bulguyu
zorlama: kök nedeni dosya:satır ile yaz, bırak. **Sinsi:** hareketi küçülterek de bütün ölçüler iyileşir; adım boyu, hız ve zıplama
yüksekliği önce/sonra tabloda olsun.

> **H-3 KABUL (Claude, 2026-12-30).** Tür düzeltmeleri tuttu, yürüyüşlerde 0 FAIL. Denetçi eylemlerde 134 FAIL buldu; bunlar yeni değil,
> ilk kez ölçüldü.

### H-4 · Yatma, yuvarlanma, sendeleme (SIRADA, D-1K'den sonra; BAŞLAMA)

En kötüler: at ve geyik `roll` bacak zemine 110 / 91 mm giriyor; köpek `lie` ve `roll` ön pati hedefinden 81 / 58 mm sapıyor; kurt `recoil` ön pati
karede 15 mm kayıyor. Veriyle düzelmiyor: bacak çözücüsü eklem sınırına dayanıp patiyi kaçırıyor. Çözüm Python ve C++ çözücüde birlikte
yapılır. Ayrıca `cat.json` ve `wild_feline.json` 85 KB'lık kopyalardır, çünkü C++ yükleyicisi iç içe `base` okumuyor; aynı pakette
yükleyiciye `base` zinciri eklenip kopyalar küçültülür.

### AN-6 · (ASKIDA) İnceleme kipi (küçültüldü, kullanıcı kararı 2026-12-29)

Dosya: `anatomy_viewer.html`. Yalnız dıştan içe katman kaldırma, yapı kartı (ad, bağlantılar, kaynak, durum)
ve kaydedilebilir görünüm. Müfredat, sınav, soru bankası ve öğrenci takibi YAPILMAZ; ders içeriğini
isteyen veteriner hoca veri olarak hazırlar. Kabul: boş alan "kaynak yok" yazar; 1024 ve 1920'de taşma yok.

## 6. Hedef ve sıra (kullanıcı kararı, 2026-12-30; hiçbiri BAŞLAMADI, Claude başlatır)

**Hedef: kas, damar, yüz ayrıntısı, yüz hareketi ve kürkü birlikte taşıyan hayvan.** Sinematik sık ağla, oyun ondan pişen haritayla çizer. Önce at, sonra kurt.

1. **G-2 · Tüm gövde:** kabaran yamalar, dikişsiz sık ağ (tarif yukarıda). Kullanıcının tek görsel kararı.
2. **G-3 · Damar:** yalnız deride görünenler: yüz damarı, şah damarı, ön ve arka bacak iç yüzü, karın altı. Kas yamasıyla aynı veri biçimi (yol, genişlik,
   kabarma) ve aynı sık ağ/pişirme yolu. Belirginlik tek sayıdır: efor ve ısıyla artar, dinlenmede azalır. Kan akışı hesabı yok.
   **Damar deride gerçek kabarıklıktır, renk ya da çizgi boyası değil** (kullanıcı kararı): sinematikte sık ağda konum, oyunda ondan pişmiş normal. Kesiti
   yuvarlak ve yumuşak kenarlı, yolu dallanan ve hafif kıvrımlı; kas oluğunu izler, üstünden geçtiği kasla birlikte kayar. İnce damar 6 mm ağa sığmaz:
   damar yolu boyunca ağ yerel olarak sıklaşır. Yükseklik ve genişlik G-3 tarifinde kaynaktan yazılır.
3. **Y-1 · Yüz ayrıntısı:** göz çevresi, burun deliği, dudak ve çene kırışıkları sık ağda; gerilme haritası gövdedekiyle aynı yöntem.
   **Kafa oranı:** tepe–burun ucu 63,8 cm, cidago 157 cm = %40,6; ölçülmüş spor atlarında 63/162 = %38,9 (Padilha ve ark. 2017, 17 at). Kafa ~%4 (2,5 cm) kısalır,
   burun ucu inceltilir. Göz, çene, dil ve dudak eklemleriyle **birlikte** değişir.
   Mevcut `paint` baş resmi bu yolla değişir, ikisi birlikte yaşamaz.
4. **Y-2 · Yüz hareketi:** bugün `rig.face` 7 hazır ifade taşır ve **at, kurt, kedi tablosu birebir aynıdır**; at kurt gibi hırlıyor. Tek tek yüz hareketlerine
   geçilir (kulak, iç kaş, göz kırpma, burun deliği, üst/alt dudak, çene), ifade bunların karışımıdır ve her tür kendi listesini taşır (yayımlanmış at, köpek ve
   kedi yüz hareketi kodlama sistemleri kaynak alınır). `rig.face.get/set`, IPC ve Python aynı kalır, alan eklenir. Y-1 kırışıkları aynı sayılarla sürülür.
5. **K-1 · Kürk:** kürk zaten var (`hair.*`, `hair.bake_game_fur`). İş: kürk sık ağın şeklini ve deri hareketini izlesin; kısa tüylü atta kas ve damar kürkün
   altından okunsun, uzun tüylü kurtta yalnız büyük kütle okunsun. Belirginlik kıl boyuyla azalır.
6. **M-1 · Motora geçiş:** G-2 onayından sonra başlayabilir, 2–5'i beklemez. Ağlar flat SoA; her ayar `rtapi::`, IPC ve Python'da da vardır.
   Sonraki her adım aynı yola veri ekler, yeni C++ yolu açmaz.

Sinir, organ, toynak içi ve öğrenci ders ekranı askıdadır.

## 7. Kabul akışı (token tasarrufu)

1. Antigravity `TESLIM: AN-x` yazar.
2. Sonnet farkı ve testleri okur, en çok 15 satır yazar: kapsam dışı dosya, gevşetilen eşik, kaynak alanı,
   test sayıları. Karar vermez.
3. Claude bu özete, iki görüntüye ve en şüpheli tek yere bakar; `KABUL` ya da en çok üç maddelik düzeltme yazar.
4. Aynı paket iki kez dönerse Antigravity durur, Claude tarifi değiştirir.
