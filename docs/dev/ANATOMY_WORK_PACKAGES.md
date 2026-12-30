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

### KAS-1 · Kalçada gerçek kas yapısı (KISMİ, devamı KAS-1B)

> G-2'nin 2. maddesinin yerine geçer. G-2'nin tüm gövde bölmesi bundan sonra yapılır.

**Ölçüm (Claude, 2026-12-30; dinlenme pozu, sol taraf).** Kaynak: Payne ve ark. 2005, J Anat 206:557, PMC1571521, Tablo 4 (7 at, ortalama ~510 kg).
Bizim at 474 litre; hedef = kaynak hacmi × 0,93 (yaklaşık ölçek, yoğunluk 1 sayıldı).

| Kas | Bizde cm³ | Hedef cm³ | Oran |
|---|---|---|---|
| Gluteus medius | 2818 | 7520 | %37 |
| Biceps femoris (3 baş) | 2577 | 6950 | %37 |
| Semitendinosus (2 baş) | 1678 | 3870 | %43 |
| Semimembranosus | 1662 | 3360 | %49 |
| Vastus lateralis / medialis | 726 / 875 | 1520 / 1650 | %48 / %53 |
| Tensor fasciae latae | 675 | 1270 | %53 |
| Rectus femoris | 1761 | 2010 | %88 |
| Gastrocnemius (2 baş) | 1041 | 1430 | %73 |
| Gluteus superficialis | 1459 | 570 | %258, fazla kalın |
| Adductor / gracilis / vastus intermedius | yok | 3440 / 1540 / 440 | eksik |

Kalça ve uyluk toplamı hedefin ~%42'si. Dış deriden en yakın kas noktasına ortanca 31 mm, sağrıda 53 mm, %90'da 84 mm. Yani deri bugün kasa değil boşluğa oturuyor.
Bütün kaslar tek eksenli tüp; oysa sağrı ve uyluk kasları geniş, birbirinin üstüne yatan levhalardır.

**Yapılacak:**
1. **Eksik kemik:** sakrum, son bel ve ilk kuyruk omurları. Gluteus medius, biceps ve semitendinosus'un omur başları buraya tutunur; tutunma yeri yoksa sağrı dolmaz.
2. **Çok başlı, levha biçimli kas:** biceps 3, semitendinosus 2, gastrocnemius 2 baş; adductor, gracilis, vastus intermedius eklenir. Kesit deri altında yayılır, kemik tarafında yaslanır.
3. **Hacim hedeftir:** her kas hedefinin ±%15'i. Kaslar iç içe geçmez (≤ 2 mm), kemiğe girmez, komşular arası boşluk ≤ 5 mm. Kaynak ve ölçek JSON'a `source` ile yazılır.
4. **Önce derisiz bakış:** yan, arka, çapraz; dinlenme ve dörtnal. **Burada durulur, kullanıcı onaylar.**
5. Onaydan sonra deri: KAS-2 (aşağıda). `full_delta_side`'ın fark × 0,65 ve 16 mm doyma yolu orada sökülür.
6. Hesap çevrimdışı; sonuç sık ağa, oradan oyun ağına şekil ve normal olarak pişer. Oyunda kas hesabı yoktur.

**Karar (kullanıcı, 2026-12-30): gövde kasa uyar.** Hacimler sabittir. Bu pakette kas bugünkü deriden taşabilir; taşma yalnız ölçülüp raporlanır, kas ezilmez.
Kas tek başına yetmez: yağ, kas–deri arası bağlar ve ağın akışı birlikte çalışır (KAS-2, AĞ-1).

**Dosyalar:** NEON `anatomy_muscle.py`, `anatomy_mesh.py`, `anatomy/horse.json`; HELYUM yeni `scripts/test/check_muscle_structure.py` (hacim, iç içe geçme, kemiğe girme,
komşu boşluk, sol–sağ, taşma raporu; `--self-test`; ≤ 60 sn). `body_cage.py`, `skin_effects.py`, `bodies/`, C++ değişmez. Commit yok. En çok iki deneme.

**Sinsi:** hacim doğru, yerleşim yanlış olabilir; tek tek hacim PASS verirken bütün "sosis demeti" gibi durur. Bu yüzden 4. maddedeki bakış testin yerine geçmez, testten sonra gelir.

> **KAS-1 KISMİ (Claude, 2026-12-30).** Sayılar bağımsız koşuda aynı çıktı: hacim, kemik, ayna, iç içe geçme PASS. Kalan kusur biçimdir: her baş iki **noktaya** tutunan
> elipsoit. Bu yüzden sağrı kası arkadan papyon, yandan balon görünür; derin kaslar (rectus, vastus intermedius) yüzeye ada olarak çıkar; taşma 52 mm'ye varır.

### KAS-1B · Tutunma alanı ve levha biçimi (KAPANDI, yerine KAT-1)

1. **Tutunma nokta değil, çizgi ya da alandır.** Her başın `origin`/`insertion` değeri kemik üstünde sıralı bir nokta dizisi olur; kas bu iki çizgi arasında gerilir:
   - gluteus medius: kalça kanadının ön kenarı + sakrumun sırtı, öne bel üstüne uzanan dil; iki yan orta hatta omur sırtına kadar gelir, arada V boşluk kalmaz.
   - biceps femoris: sakrum/kuyruk başı + oturak çıkıntısı; aşağıda yelpaze gibi diz kapağı, kaval sırtı ve topuk kirişine yayılır. Uyluğun yan yüzünü o kaplar.
   - semitendinosus: kuyruk başı + oturak çıkıntısından kavalın iç yüzüne; atın arka siluetini o çizer.
   - tensor fasciae latae: kalça çıkıntısından üçgen açılıp geniş zara geçer. Vastus/rectus: femurun önünde tek kütle, diz kapağına toplanır.
2. **Kesit elipsoit değil levha:** kalınlık lif boyunca ve en boyunca profil taşır; kenarda incelir, komşunun üstüne biner. Hacim yine ±%15.
3. **Katman sırası:** Varsayılan `groups` ayarında 13 kas 8 grup + 1 dolgu olarak çözülür; 13 kasın verisi `full` için kalır ("Hız kararı"). Dolgu dış yandan ve arkadan 0 köşe görünür; yalnız uyluğun iç yüzünde açıktadır.
4. **Ağ temizliği:** her baş tek parça, 2 parçaya ayrılma yok, dört yüzlü kenar 0, sınırda testere dişi yok (sınır çizgisi yumuşak).
5. **Boşluk ölçüsü değişti (Claude'un kararı):** kasların buluştuğu köşelerde gerçekte yağ vardır. Komşu aralığı P95 ≤ 6 mm ve toplam boşluk hacmi ≤ %3; en büyük değer yalnız raporlanır.
   KAS-2 bu boşluğu yağla doldurur. Hacim, kemik, girişim ve ayna sınırları aynı.
6. **Taşma:** yalnız rapor. Biçim doğruysa küçülmesi beklenir; 25 mm'yi aşan yerin nedeni yazılır (kas mı yanlış, gövde mi dar).

Dosyalar ve inceleme sayfası KAS-1 ile aynı. En çok iki deneme, test ≤ 60 sn, commit yok. Kendi görüntünü yan ve arkadan gerçek at anatomi çizimiyle karşılaştır, farkı sözle yaz.
**Sinsi:** bütün sayılar PASS iken kas yine balon olabilir; papyon ve ada görünüyorsa teslim etme.

### Hız kararı (Claude, 2026-12-30; kullanıcı: "hâlâ kalçadayız")

- **KAS-1B son kalça turudur.** Kalan biçim kusuru tüm gövdede veri düzeltmesi olur; yalnız kalça için yeni paket açılmaz.
- Çözücü bir kez yazılır, gerisi veridir. Kas verisi çözücüyü beklemeden bütün gövde için **şimdi** hazırlanır (İSK-1).
- **Yalnız deriyi iten büyük dış kas grupları modellenir (kullanıcı, 30 Aralık).** Bir yanda ~20 grup; derindekiler ayrı kas değildir, bölge başına tek **dolgu** kütlesidir (en çok 6).
  Dolgu yalnız dış kasın doğru yükseklikte durması içindir: kasılmaz, ayrıntısı yoktur, kemikle gider. Baş ayrımı ancak dıştan ayrı görünüyorsa yapılır.
  - **Yazılmış ayrıntılı kaslar silinmez (kullanıcı, 30 Aralık).** Her ayrıntılı kas `group` alanıyla büyük grubuna ya da dolgusuna bağlanır. Tek ayar: `muscle_detail` = `groups` (varsayılan) |
    `full`. İkisi aynı çözücüden geçer, ayrı kod yolu açılmaz; grubun hacmi üyelerin toplamından hesaplanır, elle ikinci kez yazılmaz. Ayar bakış sayfasında düğmedir; motora geçişte (M-1)
    panel, `rtapi::`, IPC ve Python'dan açılır. Kabul sınırları `groups` için aranır; `full` yalnız çökmeden çözülür ve ölçüsü raporlanır, yeni ayrıntılı kas yazılmaz.
  - Kalça ve arka bacak (KAS-1B, 8 grup): gluteus medius, gluteus superficialis + tensor fasciae latae, biceps femoris, semitendinosus, semimembranosus, quadriceps (rectus + vastus'lar tek kütle),
    gastrocnemius, baldır önü. Dolgu 1: adductor + gracilis + derinler; iç uyluğun yüzünü o verir. Birleşen grubun hacmi parçaların toplamıdır.
  - Gövdenin kalanı (İSK-1, ~12 grup): trapezius, latissimus, deltoid + kürek üstü kasları, triceps, göğüs, ön kol önü, ön kol arkası, boyun yanı (splenius/serratus), brachiocephalicus,
    sırt boyu, karın yanı, çiğneme kası. Dolgu: boyun derini, omuz altı, göğüs kafesi üstü, bel.
- Öteki dört ayaklılar sıfırdan çizilmez: aynı kas listesi, kemik işaret noktalarıyla ölçeklenir; yalnız fark yazılır (kedi omzu, köpek uyluğu, ayı kütlesi).
- İnsan aynı çözücüyü kullanır; açık lisanslı insan anatomi kaynakları varsa lisansı doğrulanıp referans alınır.

**Ortak kas biçimi (dondu; KAS-1B ve İSK-1 ikisi de bunu yazar):**
`{id, target_cm3, source, confidence, depth, filler, heads:[{id, reference_cm3, origin:{bone, line:[[x,y,z]…]}, insertion:{bone, line:[…]}, via:[{bone, point}], thickness:[[u,oran]…], edge:oran}]}`
Noktalar mm ve kemik yerelinde, bugünkü `axial_bones`/`muscles` ile aynı eksende. `line` en az 2 nokta, sıra önden arkaya. `depth` 0 = deri altı. `filler` true = dolgu kütlesi.

> **KAS-1B: yerleşim KABUL, biçim RED, yöntem KAPANDI (Claude, 2026-12-30).** Grup yeri, tutunma çizgisi, hacim toplama ve `groups`/`full` ayarı kalır. Boşlukta büyüyüp yer kapışan hacim
> çözücüsü iki pakette aynı tür kusuru verdi (blok yüz, girişim, V boşluk, kopuk bağ). Ayarla düzelmez; `groups` için sökülür. `full` verisi ve çözücüsü yalnız bakış için kalır, deri onu okumaz.

### KAT-1 · Dıştan içe kas katmanı, bütün at (KISMİ, devamı KAT-2)

Yalnız deriyi iten dış gruplar gerektiği için hesap dıştan başlar. Her grup yine **gerçek kapalı hacimdir**: ölçülmüş hacmi, kemikte tutunması ve kasılması vardır; boyanmış yama kabarması değildir.

1. **Dış yüzey:** AĞ-1 **oyun ağı** (23.770 köşe; sık ağ değil), `skin_mm + fat_mm` kadar içeri alınır. Bu yüzey tektir; komşu gruplar onu paylaşır, bu yüzden girişim ve boşluk yapı gereği oluşmaz.
2. **Bölge:** her grup yüzeyde bir alan kaplar; sınırı tutunma çizgileri ve lif yönü verir. Sınır yumuşaktır; iki kasın yuvarlak kenarı arasında oluk kendiliğinden çıkar, içi yağ olur.
3. **Kalınlık:** grubun iç yüzü, dış yüzeyden içeri kalınlık kadardır: ortada dolgun, kenarda ince, uçta tendona iner. Kalınlık hedef hacme çözülür (±%10). Altı kemiğe değiyorsa ve hacim
   yetmiyorsa **dış yüzey dışarı çıkar: gövde kasa uyar**. Aradaki derin boşluk dolgudur; ağı yoktur, kemikle gider.
4. **Kemiğin deri altında olduğu yer** (kalça çıkıntısı, diz kapağı, kaval, topuk, kürek sırtı, dirsek) kassızdır; dış yüzey kemiğe `skin_mm` ile oturur.
5. **Kasılma:** tutunma yolunun boy oranı + `efor` 0–1. Kısalan grup hacmini koruyarak kalınlaşır (±%3), tepe tutunma yönünde kayar. Dolgu kasılmaz.
6. **Sıra:** önce arka bacak + kalça. Sınırlar geçerse durmadan bütün at: `anatomy/horse_body.json` (HELYUM hacimleri İSK-1B'de giriyor; gelmediyse o grupta geçici tahmin, adıyla raporlanır).

**Sınırlar:** hacim ±%10 (tahminlerde yalnız rapor); kemiğe girme ≤ 1 mm; açık ya da çok yüzlü kenar 0; sol–sağ 0; komşu yüz açısı P95 ≤ 8° (sık ağda); `efor` 0→1 farkı > 3 mm ve komşu grupta < 1 mm;
dış yüzeyin bugünkü gövdeden sapması bölge bölge rapor. Ters yüz sayısı yalnız raporlanır, KAS-2'de 0 olacak.

**Üçgen bütçesi (kullanıcı uyarısı; KAS-1B kalçada 1,47 milyondu):** bütün at, iki yan, bütün gruplar toplam ≤ 100 bin üçgen. Kas yüzeyi düzgündür, sıklık gerekmez; ince ayrıntı sık deriye
yumuşak bölmeyle aktarılır. Küp/voksel ızgarasından ağ üretilmez. Yüz açısı sınırı bir kez bölünmüş yüzeyde ölçülür. Kas ağı oyuna gitmez, yalnız deriyi pişirmek için vardır.

**Dosyalar:** yeni `scripts/character/muscle_layer.py`, `scripts/test/check_muscle_layer.py` (`--self-test`, ≤ 60 sn), kas verisine yalnız alan eklenir. `horse_body.json`'daki kemikleri ve hacimleri HELYUM yazar,
sen yazma. `RigMotionSolver` ve `rig_*.py` NEON'da (H-4). C++ ve commit yok. En çok iki deneme.
**Teslim:** test sonuçları tek satır; yan, arka ve çapraz görüntü: solda kas katmanı, sağda aynı açıdan gri düz deri. Ardından DUR, kullanıcı bakar; sonra KAS-2.
**Sinsi:** dış yüzey bugünkü gövdeden geldiği için sonuç "aynı at" gibi görünüp kas hiç katkı vermiyor olabilir. Kaslar kapalı/açık yüzey farkını mm olarak grup grup yaz.

> **KAT-1 KISMİ (Claude, 2026-12-30).** Ortak dış yüzey yöntemi doğru: gluteus medius ilk kez kas gibi, 19.632 üçgen, voksel yok. Bozan iki şey: (1) grup alanları otomatik bölündü; quadriceps iki
> parça, karın quadriceps ve semimembranosus'a verildi, sınırlar yüz yüz merdiven. (2) **Tarif hatası (Claude):** ölçülmüş hacmin tamamı görünen alana sığdırılmak istendi; oysa kasın bir bölümü komşusunun
> altındadır. Dar alanda sivri çıkıntının nedeni bu.

### KAT-2 · Kas haritası, sonra katman (CODEX, 2. aşama)

**1. aşama · Harita (bütün at, kısa iş, sonunda DUR).** Her dış grubun deride kapladığı alan elle yazılmış kapalı eğridir; otomatik geodezik bölme sökülür. Eğri noktaları kemik işaret noktalarına
göre verilir (öteki türlere böyle taşınır), yan/arka/iç bakıştan deriye izdüşürülür. Yeni `anatomy/horse_muscle_map.json`. Köşe başına yumuşak ağırlık; sınır yüz kenarını değil eğriyi izler.
Haritasız yer (karın altı, kasık kıvrımı, topuk altı, kemik çıkıntıları) kassızdır.

Kısaltma: TC kalça çıkıntısı, TR femur dış çıkıntısı, TI oturak çıkıntısı, KD kuyruk dibi, PA diz kapağı, TT kaval sırtı, CA topuk çıkıntısı.
| Grup | Alan |
|---|---|
| gluteus medius | TC → bel sırt hattı → KD → TR → TC (bugünkü sonuç iyi, korunur) |
| gluteus superficialis + TFL | TC tepe, aşağı açılan üçgen: TC → TR → PA'nın üst dışı → kasık kıvrımının önü → TC. Karna geçmez |
| biceps femoris | KD yanı → TR arkası → PA dışı → TT → baldırın üst arka üçte biri → TI → KD. Uyluk yanının en büyük alanı |
| semitendinosus | KD → TI → baldırın iç arkası; 8–12 cm şerit, arka silueti çizer |
| semimembranosus | TI'nin iç yanı → uyluğun iç arkası → dizin iç yanı; yandan görünmez |
| quadriceps | TR altı → PA; TFL ile biceps arasında ve uyluğun ön kenarında tek dar şerit |
| gastrocnemius | biceps'in alt kenarından çıkar → CA; baldırın arkası, aşağıda kirişe incelir |
| baldır önü | TT'nin dış yanı → topuğun ön üstü |
Gövdenin 12 grubu aynı biçimde yazılır; yer için `horse_surface.json` ve `horse_body.json` tutunma çizgileri kullanılır.
Test: her grup tek parça, alanlar örtüşmez, karın 0 yüz, ayna 0, sınır eğrisi kırık değil. **Teslim:** bugünkü gri at üstünde renkli harita; yan, arka, çapraz-ön, iç bacak: 4 görüntü.

**Görüntü kuralı:** inceleme görüntüleri köşe normaliyle yumuşak gölgelenir; yüz normaliyle çizilen (blok blok) görüntü teslim edilmez.

**1b · AĞ-2 · Deri yüzeyinin düzeltilmesi (CODEX, harita görüntülerinden hemen sonra, aynı turda).** Kullanıcı: deri kötü remesh gibi. Ölçüm (gövde ve bacak üstü, baş hariç): komşu yüz açısı ortanca 4°
ama P99 39°, en çok **179° (dinlenmede üst üste katlı)**, 20°'yi aşan 404 kenar; en/boy P95 7, en çok 20. Bir kez bölününce de 578 keskin kenar kalıyor; yumuşak gölge bunu örtmez. Eski ağda da vardı
(376 kenar, 161°), AĞ-1 düzeltmedi.
- Keskin kenarlar bölge bölge listelenir (omuz, kasık, boyun dibi, kuyruk dibi) ve orada yüzey yumuşatılır: hacim koruyan düzleştirme, siluet ≤ 4 mm, bilinçli kıvrım (kasık derisi) yuvarlak kıvrım olur.
- Uzun ince dörtgenler: gövde boyunca halka aralığı eşitlenir. Köşe sayısı 23.770 ± %10, topoloji kuralları (AĞ-1) aynen geçer.
- **Kabul (baş hariç, dinlenme):** en büyük komşu açı ≤ 60°, 20°'yi aşan kenar ≤ 60; bir kez bölünmüşte P99 ≤ 10°; en/boy P95 ≤ 4; siluet ≤ 4 mm; ayna 0 (ağırlık dahil).
- Önce/sonra yan görüntüsü, yumuşak gölgeli. `body_topology.py` ve `horse_topology.json` dışına çıkılmaz.

> **Harita koşullu KABUL, AĞ-2 RED (Claude, 2026-12-30).** Harita anatomi çizimine benziyor; aşağıdaki düzeltmelerle doğrudan 2. aşamaya geçilir, ayrıca harita turu yok.
> AĞ-2 en/boy oranını düzeltti ama keskin kenarı 416 → 660'a, yerel ters yüzü 2 → 68'e çıkardı, uylukta yeni bir çizgi var. **AĞ-1 taban kalır**, `--ag2` yolu sökülür. AĞ-1 yumuşak gölgede temiz
> görünüyor; koltuk altı ve kasıktaki keskin kenarlar KAS-2'de deri çözülürken giderilir. Göz altındaki katlanma GÖZ-1 paketidir.

**Harita düzeltmeleri (2. aşamanın ilk adımı):**
- **Latissimus** dikdörtgen değil yelpaze: sırt boyunca geniş, öne-aşağı daralıp dirseğin arkasında triceps'in altına girer. Arka kaburgaların altı ve böğür ona ait değildir.
- **Karın yanı** büyür: arka kaburgalardan TC'ye ve kasık kıvrımının önüne kadar bütün böğür; altta karın çizgisine yaklaşır.
- **Göğüs (pectoral)** omzun yanında değil önünde ve altındadır: göğüs ucundan iki ön bacağın arasına. Yandan yalnız dar bir kenarı görünür. Boşalan üst kol yanı triceps'e verilir.
- **Triceps** büyük üçgen: kürek arka kenarının tamamı → dirsek çıkıntısı. **Masseter** gözün altında değil, çenenin arka yarısındaki geniş yanaktır; bugünkünün yaklaşık üç katı.
- **TFL** aşağıda diz kapağının üstüne kadar iner; **biceps** kaval sırtına ulaşır.
- Komşu kaslar arasında gri aralık ≤ 10 mm; geniş boşluk yalnız kemik çıkıntısı ve karın altında kalır.
- **Kas ve zar ayrımı (kullanıcının verdiği renkli kas modelinden, yalnız gözlem; görsel depoya girmez).** Haritaya ikinci bir alan türü eklenir: `kind: "fascia"`. Zar gergin, düz ve incedir: kasılınca
  kendisi kabarmaz, altındaki kası yumuşatarak gösterir, kenarında oluk yapmaz.
  | Yer | Tür |
  |---|---|
  | Sırt: cidagonun arkasından sağrıya, omurganın iki yanında geniş bant | zar; altındaki sırt boyu kası yalnız hafif dolgunluk verir |
  | Sağrının üst-ön yarısı (gluteus medius üstü) | zar; kas kütlesi büyük ve pürüzsüz okunur |
  | TFL'nin altı: kalça çıkıntısının altındaki kısa kastan diz kapağına inen geniş, düz levha (uyluğun ön yanı) | zar; quadriceps bunun altında, ayrı şerit olarak görünmez |
  | Karın altı ve kasık önü | zar |
- **Aynı modelden kas sınırları:** latissimus'un arka kenarı sırttan dirseğe çapraz iner, arkasında **kaburgalar açıktır**. Karın yanı, kaburgaların alt uçlarında ön kısımla parmak parmak kenetlenir ve
  böğürde yukarı döner. Biceps ile semitendinosus uyluğun **arka yarısında** iki–üç uzun dikey demet hâlinde diz altına iner; biceps uyluğun önünü kaplamaz. Triceps omuzdaki en büyük kütledir.
  Trapezius cidagodan kürek sırtına inen küçük üçgendir. Boyunda çapraz inen 3–4 geniş demet vardır; göğüs ucu boynun dibinde öne kabarır. Masseter bütün arka yanağı kaplayan yuvarlak kütledir.
  Ön kol kasları ön bileğin, baldır kasları topuğun **üstünde biter**; altı yalnız kemik ve kiriş.
- **Kalça yarığı (kullanıcı gördü):** bacağın gövdeye dikildiği halka boyunca çukur çizgi var; AĞ-1'de kasıktan uyluğa kısa (x 0,12–0,19, y ≈ 0,96, z ≈ -0,36…-0,39 m, komşu açı 122°'ye kadar),
  AĞ-2'de kuyruğa kadar uzamıştı. Katman kurulmadan önce AĞ-1'de bu halkanın ±6 cm çevresi yüzey boyunca yumuşatılır; dış uylukta 25°'yi aşan kenar 0. Ön bacak–omuz halkası da aynı ölçüyle bakılır.
  Kasık derisi tek yumuşak kıvrım olarak kalır, uyluğun dış yüzüne taşmaz.
- **Tırtık:** kas sınırı köşe sahipliğiyle değil, eğriye olan **işaretli uzaklıkla** hesaplanır (kalınlık ve oluk bu uzaklığın düzgün fonksiyonudur). Böylece sınır ağın karelerinden bağımsız olur.

**2. aşama · Katman (CODEX, ŞİMDİ).** KAT-1 kodu sürer, şu değişikliklerle:
- Dış yüzey bugünkü gövdeden en çok 20 mm ayrılır. Kalınlık anatomik üst sınırla verilir (gluteus medius ~90, biceps ~60, ST/SM ~70, quadriceps ~70, gastrocnemius ~45 mm). Görünen alana sığmayan hacim
  **gizli pay** olarak dolguya yazılır, raporlanır; dışarı itmek için kullanılmaz.
- Komşu iki kasın yan duvarı aynı köşeleri paylaşır ve birlikte hareket eder; girişim yapı gereği 0. İç yüzde seyrek ağ; bütün at ≤ 100 bin üçgen.
- Kasılma hacmi: görünen pay korunur (±%3).
- **Teslim, bütün at:** gri düz deri, bir kez bölünmüş ağ, yumuşak gölge; yan, çapraz-ön, çapraz-arka. Üç sütun: bugünkü at | kas katmanlı at (efor 0,25, dinlenme hedefi) | kas katmanlı at (efor 1, heykel hedefi). Dörtnaldan bir kare
  aynı düzende. Eğik ışık kullan ki kabarıklık okunsun. Grup grup en büyük yükseklik farkı mm olarak yazılır. Testler ≤ 60 sn, en çok iki deneme, sonra DUR: **kullanıcı bakacak**.
- **Görünüş hedefi (kullanıcının gösterdiği gri at heykeli, Gareth Cook'a atfediliyor: https://tr.pinterest.com/pin/1548181161704183/).** Yalnız bakılır; görsel depoya girmez, biçim kopyalanmaz. Sayfa giriş
  isteyebilir, o yüzden okunması gerekenler sözle:
  1. **Kaburga izi:** gövdenin ortasında eğik ve düzenli kaburga sırtları açıkça okunur; bunlar kas değil **kemiktir**. Latissimus ile karın yanı burada incedir (birkaç mm), altındaki kaburga deriden okunur.
     Bugünkü tarifte eksikti: ince kasın altındaki kemik biçimi dış yüzeye geçer (kürek sırtı, kaburga, kalça çıkıntısı, oturak).
  2. **Omuz ayrı bir kütledir:** kürek ve triceps gövdeden belirgin bir olukla ayrılır; kürek sırtı ince bir çizgi olarak görünür. En güçlü oluk triceps'in arkasıdır.
  3. **Sağrı ve uyluk tek büyük yuvarlak kütle;** biceps ile semitendinosus arasında yukarıdan aşağı uzun, yumuşak bir oluk vardır. Üstten bakınca sağrı ortasında omurga oluğu görülür.
  4. **Diz–karın geçişi:** diz kapağından karna çıkan gergin deri kıvrımı.
  5. **Boyun:** çene arkasından omza inen şerit ve altındaki şah damarı oluğu; üst boyunda sık kas demetleri değil geniş yüzey.
  6. **Alt bacak kassızdır:** biçimi eklem kemikleri, kirişler ve aralarındaki oluk verir.
  Heykel kaslılığı abartır; o `efor` 1 hedefidir.
- **Dinlenme hedefi (kullanıcının beyaz at görseli; "en iyi dış görünüş"): `efor` 0,2–0,3 böyle durmalı.** Yer ve sınır için otorite renkli kas modeli ve kemik verisidir, bu görsel yalnız **ne kadar** görüneceğini söyler:
  - Büyük kütleler (omuz, triceps, sağrı, uyluk, yanak) yumuşak ışıkta okunur, tek tek demet çizgisi **görünmez**. Kaburgalar yalnız hafif gölge dalgası. Gövde büyük ölçüde düz ve gergindir.
  - Net kalan yerler: triceps'in arka oluğu, omuz ucu, kasık–diz kıvrımı, yanak kenarı ve yüz kemiği.
  - En keskin biçim alt bacaktadır: ön bilek ve topuk kemikleri, kiriş ile kemik arasındaki uzun oluk, topuk eklemi. Bugünkü atta burası boru gibi düzdür; kemik izi katmanı orada da uygulanır.
  - Damar (G-3'ün yeri ve şiddeti): omuz önünde ve ön kol iç-ön yüzünde dallanan ince kabarık çizgiler, dirsek arkasından karın yanına giden uzun damar, arka bacak iç yüzü. Dinlenmede ince ve seyrek.
- **Sinsi:** kabarıklık 1–2 mm kalıp "PASS" olabilir; efor 1'de büyük kaslar en az 6 mm okunmalı, 20 mm'yi geçmemeli.

### İSK-1 · Atın tam iskeleti ve kas tablosu (KABUL, devamı İSK-1B)

Codex'le aynı anda yürür; onun dosyalarına (`anatomy/horse.json`, `anatomy_mesh.py`, `anatomy_muscle.py`, `check_muscle_structure.py`) **dokunma**, yalnız oku.

1. **NEON · iskelet:** yeni `anatomy/horse_body.json`, `axial_bones` ile aynı `forms` biçimi. Kürek, pazı, ön kol, ön bilek ve altı; boyun, sırt ve bel omurları; kaburga kafesi ve göğüs
   kemiği; kafatası ve alt çene. Omur ve kaburga tek tek değil bölge bölge olabilir, ama kas tutunan çıkıntılar (kürek sırtı, cidago dikenleri, atlas kanadı, dirsek çıkıntısı) belirgin olmalı.
   Her kemik doğru rig eklemine bağlanır; dinlenmede komşular iç içe geçmez, deriden taşmaz.
2. **HELYUM · kas tablosu:** aynı dosyada `muscles`, yukarıdaki ortak biçimde. Yer için `horse_surface.json` başlangıçtır. Yalnız "Hız kararı"ndaki ~12 dış grup ve 4 dolgu; tek tek derin kas yazılmaz.
   Hacim yayımlanmış ölçümden gelir (Payne ve arkadaşlarının at ön bacak kas çalışması gibi; önce varlığını doğrula). Bulunmayan hacim uydurulmaz: `confidence: "yaklaşık"`, kaynak boş.
3. **HELYUM · test:** yeni `scripts/test/check_body_skeleton.py`: her çizginin noktası adı geçen kemiğin yüzeyine ≤ 8 mm, eksik kemik/eklem adı 0, kemik deriden taşmaz, sol–sağ ayna, yatma ve
   dörtnalda kemikler iç içe ≤ 5 mm, `--self-test`. ≤ 60 sn.
4. **Bakış sayfası:** kemik + dış grupların tutunma çizgileri (renkli), bütün at, `docs/dev/.captures/isk1_review/`. Kas hacmi çizilmez, onu Codex'in çözücüsü üretecek.

En çok iki deneme, commit yok, C++ yok. **Sinsi:** çizgi kemiğe değer ama yanlış çıkıntıdadır; test bunu göremez. Her kasın tutunduğu çıkıntının adı `note` alanına yazılır.

İSK-1'den sonra Antigravity **H-4**'e geçer (yatma, yuvarlanma, sendeleme; bütün dört ayaklılar yararlanır).

> **İSK-1 koşullu KABUL (Claude, 2026-12-30).** Göğüs, omurga, ön bacak ve tutunma çizgileri kullanılabilir. Kalan dört kusur İSK-1B'de.

### İSK-1B · İskelet düzeltmesi ve hacimler (KABUL, 2026-12-30)

1. Boyun üç kopuk çubuktur: C1–C7 cidagodan kafatasına kesintisiz sürer, atlas kafatasına değer (aralık ≤ 5 mm), atlas kanadı belirgindir.
2. Alt çene kafatasına eklemden bağlanır. Çene ucunun deriden 7,7 mm taşması beklenir: kafa oranı Y-1'de değişecek; testte adıyla yazılı bilinen istisna olur (≤ 8 mm), genel sınır gevşemez.
3. Kürek bugün tel çerçeve gibidir: dolu ve ince bir levha, üstünde sırt çıkıntısı.
4. **31 kasın hiçbirinde hacim yok; çözücü hacimsiz çalışmaz.** Doğrulanan at ön bacak yayınındaki kaslara sayı kaynağıyla girilir (× 0,93). Yayında olmayan boyun, sırt ve karın kasına kemik–deri
   arasındaki boşluktan hesaplanan tahmin yazılır: `confidence: "tahmin"`, `source` boş, hesabı `note`'ta. Bölgenin kas toplamı o boşluğun %100'ünü geçmez.

### AĞ-1 · Deri ağının akışı ve katlanması

> Kullanıcı uyarısı: ağ anatomiye uymazsa deri yanlış yerden katlanır ve kırılır. İyi kas bunu düzeltmez. KAS-1'i beklemez, dosyaları ayrıdır.

1. **Önce ölç:** yeni `scripts/test/check_skin_topology.py`. Atın yürüyüş, dörtnal, tekme, yatma ve eklem sınır pozlarında, bölge bölge (kasık kıvrımı, kalça, diz, topuk,
   dirsek, omuz, boyun dibi, çene altı): ters dönen dörtgen, en küçük köşe açısı, en/boy oranı, komşu yüz açısı, kenar uzama/kısalma oranı, eklem çevresindeki tam halka sayısı,
   5'ten çok kenarlı ya da 3 kenarlı köşelerin yeri. Bugünkü ağın sonucu temel olarak yazılır.
2. **Sonra düzelt (yalnız at):** her eklemi en az 3 tam halka sarar; halkalar bükülme eksenine diktir, iç yanda sık, dış yanda açık. Kasık kıvrımı ve dirsek arkasında
   kıvrım boyunca akan kenar vardır. Kenarlar büyük kas sınırlarını izler (şimdilik `horse_surface.json` yalnız yön için). Özel köşeler (3 ya da 5+ kenar) eklem ve kıvrım dışına alınır.
3. **Nerede:** yeni düzen `bodies/horse_topology.json` + `scripts/character/body_topology.py`. `body_cage.py`, `bodies/horse.json` ve C++ kabul edilene kadar değişmez, öteki türler aynı kalır.
   Oyun ağı köşe sayısı artık sabit değil: 23.002 ± %10. Sık ağ bunun Catmull–Clark bölünmesidir.
4. **Kabul:** ters dörtgen 0; dört köşe dışı yüz 0; T-kavşağı 0; en küçük köşe açısı ≥ 20° (dinlenme) ve ≥ 8° (en uç poz); dinlenme silueti bugünkünden ≤ 4 mm; sol–sağ aynı.
   Sınır tutmazsa sınırı gevşetme, hangi bölge ve pozda kaldığını yaz. Test ≤ 60 sn, `--self-test` var. En çok iki deneme, commit yok.

**Sinsi:** ağırlık yumuşatma kötü akışı gizleyebilir: yüz ters dönmez ama eklem hortum gibi incelir. Bu yüzden eklem kesit alanı da ölçülür (dinlenmeye göre kayıp ≤ %15).

> **AĞ-1 KABUL, koşullu (Claude, 2026-12-30).** Aday ağ KAS-2'nin tabanıdır: dörtgen, T-kavşağı 0, omuz 3 halka, siluet 3,26 mm. Ters yüz = 0 koşulu bu pakete **yanlış konmuştu**:
> ters yüz sayısı dörtnalda 256; yalnız ağırlık yumuşatılınca 122, yalnız yeni ağla 134. İkisi de sıfırlamaz; kalan, derinin yalnız kemiğe bağlı taşınmasındandır.
> Ters yüz, uç poz açısı ve kesit kaybı sınırları KAS-2 çözümünden **sonra** aranır. KAS-2'nin ilk işi: orta hat ağırlık aynası 0,24 → 0; ağırlık aktarımı ölçülür, yarar yoksa sökülür.

### KAS-2 · Yağ, bağ ve deri katmanı (CODEX, sıra 1, ŞİMDİ)

**Önce: kabarma formülü DONDU (KAT-2C, Claude, 2026-12-30).** KAT-2B'de efor 0,25 eski, efor 1 yeni yöntemdendi; bu yüzden kasılan at dinlenenden zayıf görünüyordu. Hata tarifteydi. Tek formül:
`deri(e) = taban + yumuşat(R, 10) · (0,75 + 0,75·e) + yumuşat(K, 6) · e` — `R` = KAT-2B efor 0,25 yer değiştirmesi (yalnız kabartma), `K` = KAT-2B efor 1 kubbe alanı, yumuşatma yarım adımlı komşu ortalaması. Alt bacakta (y 0,62–0,74 geçişi) yalnız `R` ve efordan bağımsız.
Çalışan örnek: `docs/dev/.captures/kat2c_mix/mix_try.py`, görüntüler yanında (görünüş hedefi budur). Yapılacak:
a. Formülü `muscle_layer.py`'ye tek fonksiyon olarak al; `e` kas başına verilebilir; 0–1 arasında sürekli ve artan. Eski iki yol ve ara denemeler (`make_kat2b_skin.py` vb.) sökülür, kas başına dosya çoğaltılmaz.
b. Kalan kusur: örnekte 78 yeni >25° kenar ve 18 ters üçgen (efor 1), en büyük itme 26 mm. İtme 20 mm'ye yumuşak doyar; kusurun toplandığı yer bulunup yerel düzeltilir. Uyluk yanındaki yatay bacak dikişi izi (y ≈ 0,96) hâlâ hafif okunuyor.
c. Ters yüz 0 ve > 25° şartı aşağıdaki KAS-2 çözümünden **sonra** aranır; ayrı tur yapılmaz, KAS-2'ye geçilir.

Amaç az sayıda, anlamı olan ve hesaplanabilir değer. Her deri köşesi dört harita değeri taşır; değerler bölge bölge JSON'da verilir, sınırda yumuşak geçer:

| Değer | Anlamı | Davranış |
|---|---|---|
| `skin_mm` | deri kalınlığı | sabit |
| `fat_mm` | yağ kalınlığı | hacmini korur: kas şişince ince kalmaz, yana akar; olukları doldurup yumuşatır |
| `bind` 0–1 | kas zarı/kemik ile deri arasındaki bağın sıkılığı | 1: kemikle gider (kalça çıkıntısı, diz kapağı, kaval, topuk); 0: serbest kayar (kasık kıvrımı, uyluk yanı) |
| `slide_mm` | derinin en çok kayma yolu | aşılınca bağ gerilir, deri çekilir ve kırışır |

0. **Kimin etkisi ne (kullanıcının tarifi):**
   - **Kemik:** derinin ana taşıyıcısı; bütün büyük hareket ondan gelir. Kemiğin deri altında olduğu yerde (diz kapağı, kaval, topuk, kalça çıkıntısı, kürek sırtı) deri kemiğe sıkı bağlıdır.
   - **Kas:** kemiğin verdiği hareketin üstüne yumuşak itme ekler. Kasılınca kısalır, hacmi aynı kaldığı için kalınlaşır ve deriyi iter. İki sayı sürer: eklem açısından gelen boy ve `efor` 0–1
     (duran at yük taşırken de kası belirginleşir). Yalnız `depth` 0 kaslar deriye dokunur.
   - **Yağ:** kasın biçimini yumuşatır ve gecikerek salınır. Kalın yağda kas az okunur, salınım çoktur; ince yağda tersi. Salınım ikincil harekettir, kapatılınca poz sonucu değişmez.
1. **Dinlenme biçimi:** dış kasların ve dolgunun ortak dış yüzeyi + `fat_mm` + `skin_mm`. Gövde buna uyar. Dar oluk yağla köprülenir, deri oluğun dibine yapışmaz.
2. **Pozda:** deri köşesi üç şeyi dengeler: altındaki yüzeyin dışında kalmak, komşularıyla uzunluğunu korumak, bağ noktasına `bind` kadar bağlı kalmak. Sabit adım sayılı,
   belirli sonuçlu konum çözümü; rastgelelik ve önceki kareye bağımlılık yok, aynı poz hep aynı sonucu verir. Yağ salınımı bundan ayrı, üstüne eklenen küçük bir ikincil harekettir.
3. **Çevrimdışı:** sonuç sık ağa, oradan oyun ağına poz düzeltmesi + normal olarak pişer. Oyunda kas, yağ ya da bağ hesabı yok.
4. **Kontrol:** deri kasa girmez (0 köşe), kemik üstünde kayma ≤ 3 mm, gerilme P95 ≤ %20, yağ hacmi ± %3, AĞ-1 testi aynı sınırlarla yine PASS.
   Bağlar kapalı/açık karşılaştırması: fark yoksa bağ çalışmıyor demektir.
5. **Teslim (bütün at, tek seferde):** duran, yürüyüş, dörtnal ve otlayan (boyun aşağıda) poz; her birinde bağlar kapalı | açık; sonra DUR. Süre hedefi: poz başına ≤ 10 sn. `muscle_map.py` artık senin. Yağ ve deri kalınlığına ölçülmüş kaynak bulunmazsa `confidence: yaklaşık` yazılır, kaynak uydurulmaz.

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

### H-4 · Yatma, yuvarlanma, sendeleme (ANTIGRAVITY, NEON, ŞİMDİ)

En kötüler: at ve geyik `roll` bacak zemine 110 / 91 mm giriyor; köpek `lie` ve `roll` ön pati hedefinden 81 / 58 mm sapıyor; kurt `recoil` ön pati
karede 15 mm kayıyor. Veriyle düzelmiyor: bacak çözücüsü eklem sınırına dayanıp patiyi kaçırıyor. Çözüm Python ve C++ çözücüde birlikte
yapılır. Ayrıca `cat.json` ve `wild_feline.json` 85 KB'lık kopyalardır, çünkü C++ yükleyicisi iç içe `base` okumuyor; aynı pakette
yükleyiciye `base` zinciri eklenip kopyalar küçültülür.

### AN-6 · (ASKIDA) İnceleme kipi (küçültüldü, kullanıcı kararı 2026-12-29)

Dosya: `anatomy_viewer.html`. Yalnız dıştan içe katman kaldırma, yapı kartı (ad, bağlantılar, kaynak, durum)
ve kaydedilebilir görünüm. Müfredat, sınav, soru bankası ve öğrenci takibi YAPILMAZ; ders içeriğini
isteyen veteriner hoca veri olarak hazırlar. Kabul: boş alan "kaynak yok" yazar; 1024 ve 1920'de taşma yok.

> **H-4 KISMİ (Claude, 2026-12-30).** Zemin ve kayma düzeldi (134 → 81 FAIL), `base` zinciri ve küçülen JSON'lar kabul. **Ama bacak karede zıplıyor**; mevcut testler bunu ölçmüyordu.
> En büyük kare sıçraması (ikinci fark, mm), eski → yeni: at `roll` 231 → 648, geyik `roll` 296 → 449, puma `roll` 20 → 338, kedi `roll` 15 → 141, tilki `roll` 14 → 47, at `graze` 10 → 25. 84 eylemin 11'i >10 mm kötüleşti.

### H-4B · Zıplamayan yatma ve yuvarlanma (ANTIGRAVITY, NEON; test HELYUM)

1. **Anahtar değil geçiş:** `hold > 0.999` ile bir anda açılan metapod dönüşü ve gövde indirme, `hold` ile yumuşak (smoothstep) girer ve çıkar.
2. **Yön dönmesi:** bacak düşeye yakınken yatay yön `hx/hlen` ile küçük sayıya bölünüp yön değiştiriyor. Yatay yön gövdenin sabit yan/ön ekseninden alınır, `hlen` küçükken ona yumuşak geçer.
   `soften` içindeki zemin itmesi aynı kuralı izler. Diz/dirsek bükülme yönü (`pole`) kareler arası işaret değiştirmez.
3. **HELYUM · test:** `scripts/character/action_jump.py` (Claude'un ölçümü: `python action_jump.py <depo kökü> <çıktı.json> <tür…>`) kalıcı teste çevrilir: bacak eklemlerinde ikinci fark bacak boyunun %4'ünü
   geçmez, çarpma karelerinde (`hit`, `recoil`, `kick`) %6. **Eski at ve geyik `roll` da bu sınırı geçiyordu; onlar da düzelir.** 11 dört ayaklı, `--self-test`, paralel, ≤ 60 sn.
4. H-4'te kazanılan zemin ve kayma sayıları gerilemez. Gerçekten erişilemeyen poz (köpek `lie`: kalça 450 mm, bacak 386 mm) çözücüde zorlanmaz; o türün poz verisinde kalça alçalır ya da pati yaklaşır.
5. C++ aynı değişikliği taşır. **Derleme H-4B kabulünden sonra bir kez alınır.**

> **H-4B KISMİ (Claude, 2026-12-30).** En büyük sıçrama: at `roll` 648 → 379, geyik 449 → 134, tilki 47 → 25, köpek `lie` 28 → 8,5 mm; puma `roll` hâlâ 370 mm. İki turda bitmedi, yöntem değişir.

### H-4C · Yuvarlanmada ayak hedefi yok (ANTIGRAVITY, NEON)

Sıçramanın kökü: gövde tam tur dönerken bacak dünyadaki bir **ayak hedefine** çözülüyor; hedef kalçanın öbür yanına geçince diz ters bükülüyor. Yuvarlanan hayvan ayağını bir yere koymaz.
1. `roll` ve `lie`'nin yerde geçen bölümünde bacak **gövdeye bağlı eklem açılarıyla** oynar (toplanmış, yarı açık, havada gevşek pozlar arası yumuşak geçiş); ayak hedefi çözücüsü yalnız ayakta
   durulan başlangıç ve bitişte çalışır. İki kip arasında ağırlık en az 0,2 sn'de değişir, geçiş eklem açısında yapılır, konumda değil.
2. Zemin: açılar sabitken uzuv yere değiyorsa önce o eklemin bükülmesi artar (sınır içinde), yetmezse gövde yükselir. Dünya konumunda itme (`soften` zemini) bu kipte kullanılmaz.
3. Python ve C++ birlikte; öteki eylemler ve 55 yürüyüş bit bit aynı. **Kabul:** `check_action_jumps` `roll`/`lie` için 11 türde 0 FAIL, zemin ≤ 15 mm. Kalan eylemler ayrı satırda raporlanır.
Derleme H-4C kabulünden sonra bir kez.

### GÖZ-1 · Göz çevresindeki katlanma (ANTIGRAVITY, HELYUM; H-4B testinden sonra)

Atın göz altından arkasına uzanan yırtık gibi iz **ağ katlanmasıdır**, doku ya da gölge değil: göz merkezinin 7 cm çevresinde 102 kenar 25°'yi aşıyor, en büyüğü 179°. Bir seviye bölünmüş ağda ve kas
kabartması kapalıyken de var; yani temel kafeste, göz halkalarının oturduğu yüzde doğuyor. Olası neden: halkaların ölçüsü (`eye.radius/width/height`) oturduğu kafes yüzünden büyük, komşu yüzün üstüne taşıyor.
1. Önce nedeni doğrula: göz ölçüsü küçülünce katlanma bitiyor mu, tek sayı yaz.
2. Çözüm **önce veride** (`bodies/horse.json`: baş halkalarının ya da gözün yeri), çünkü C++ aynı veriyi okur. Kod değişmesi şartsa `body_cage.py` + `BodyCage.cpp` birlikte ve ayrıca bildirilir.
3. Göz büyüklüğü ve yeri gözle fark edilecek kadar değişmez (≤ 3 mm). Göz kapağı, iris ve yüz ifadesi çalışır kalır.
4. Aynı ölçüm bütün 11 dört ayaklıda koşar; başka türde de varsa aynı kural uygulanır.
**Kabul:** göz kapağı kenarı dışında 25°'yi aşan kenar 0, ters yüz 0; atın yakın göz görüntüsü, önce/sonra, yumuşak gölge. Boyun, gövde ve bacak köşeleri bit bit aynı kalır (Codex o bölgede çalışıyor).

> **GÖZ-1 teşhisi KABUL, kod değişikliği ONAYLI (Claude, 2026-12-30).** Benim "göz büyük" tahminim yanlıştı. Neden: dış göz halkası (ring 0) derinliği 10,3 mm'ye kırpılıp yanağın içine dalıyor.
> Ölçüm: `docs/dev/GOZ_1_DIAGNOSIS.md`. **Uygula (`body_cage.py` + `BodyCage.cpp`, aynı formül):** ring 0'ın derinliği küreden değil, oturduğu `base` çevresinden gelir: halka noktası, `base` halkasının
> o yöndeki noktasının `out` derinliğinin biraz önünde/üstünde durur, asla arkasında değil. Ring 1 bu değer ile göz kapağı derinliği arasında yumuşak geçer; ring 2–3 (kapak, iris) değişmez.
> Baş genişliği verisine (`head × 0,80`) dokunulmaz; o atın yüzünü daraltır.
> **Kabul değişti:** 11 türde ters yüz 0, >45° kenar 0 (kapak kenarı hariç); 25° sınırı yalnız raporlanır, çünkü göz çukurunun kendi eğriliği vardır. Göz dışındaki köşeler bit bit aynı, C++ = Python
> (`check_body_port.py`, derlemeden sonra). H-4C ile **aynı tek derlemeye** girer.

> **H-4C KABUL (Claude, 2026-12-30).** `roll`/`lie` 11 türde 0/352 FAIL (en kötü tavşan `lie` %3,95; sınır %4), Claude ayrıca koşturdu. C++ aynı derlemede sınanacak. Kalan 276 FAIL öteki eylemlerde → H-4D.
> **KAT-2 KISMİ, yön KABUL (Claude, 2026-12-30).** Efor 0,25 görünüşü doğru yolda, kalça yarığı kapandı (121° → 36°). Efor 1 kabul değil → KAT-2B.
> **GÖZ-1: (A) ONAYLI** → aşağıda.

### KAT-2B · Kasın kabarma biçimi (CODEX) — tek tur, sonra KAS-2

Yeni hacim çözümü ve yeni harita YOK. Efor 1'de kasların hepsi aynı ~17 mm yükselen, kenarı dik **düz levhalar** gibi duruyor; bu yüzden sırtta kutu, böğürde köşeli çizgi, omuzda tırtık var. Düzelt:
1. **Kubbe kesit:** yükseklik kenarda 0 ve teğet, en yüksek yer kasın karnında, iki tutunma ucuna doğru söner. Kenar yalnız iki kabaran kas yan yana gelince oluk olur; tek başına kalan kenar (sırt boyu, latissimus, karın yanı) deride **çizgi bırakmaz**.
2. **Her kasın kendi tepesi** (efor 1, mm; tahmin, veride durur): triceps, biceps, gluteus medius 16–20; semitendinosus, göğüs, quadriceps, masseter 10–14; ön kol, baldır 8–10; brachiocephalicus 8; trapezius, latissimus 4–6; sırt boyu, karın yanı 2–4. Efor 0,25 bugünkü görünüşünü korur.
3. **Tırtık:** yer değiştirme alanı köşede örneklenmeden önce yüzey boyunca ~2–3 cm ölçekte yumuşatılır; oluklar 1 cm'den dar değil. Kaburga izi omuza ve triceps'e taşmaz, yalnız latissimus'un arkasında görünür.
4. **Alt bacak hâlâ boru:** ön bilek ve topuk kemikleri, aşık kemiği (topuk) çıkıntısı, kiriş ile kemik arasındaki uzun oluk aynı kemik izi yoluyla verilir (tepe 4–6 mm).
5. Gözün altındaki çatlak bu paketin değil (GÖZ-1).
**Kapılar sadeleşti:** deriyi etkilemeyen FAIL'ler artık yalnız raporlanır: iç taraftaki gri aralık (triceps/göğüs 184 mm gibi, araya görünmeyen bölge giriyor), quadriceps'in iki parça olması, iç yüzdeki ayna farkı. Kalan şartlar: **dış deride** ayna ≤ 1 mm,
kemik girişimi ≤ 1 mm (dış yüzey kemiğin içine girmez; iç duvar girerse kırpılır), ters yüz 0, efor 1'de deride > 25° yeni kenar 0. **Teslim:** aynı üç bakış, dinlenme + dörtnal; sonra DUR, kullanıcı bakar.

### GÖZ-1 cevabı: (A), şu sınırlarla (ANTIGRAVITY, HELYUM)

Halka tabandan büyük olduğu için taban genişler. `base`'in 8 çerçeve köşesi, göz eksenine dik düzlemde merkezden dışa itilir; her köşe kendi yönünde ring 0'ın en az 1,15 katında durur. Ring 0 artık sabit çarpan değil, ring 1 ile çerçeve arasının ortasıdır.
Köşe yüzeyden kopmaz: itildikten sonra eski kafes yüzeyine izdüşürülür. Yalnız bu 8 köşe (ve aynası) oynar, geri kalan bit bit aynı. Göz merkezi pencerenin dışında kalan tür (geyik) için ayrıca `eye.face` ya da merkez verisi düzeltilir; hangi türde neyin
değiştiği yazılır. **Kabul:** 11 türde ters yüz 0, > 90° kenar 0, > 45° kenar yalnız kapak kenarında; en kötü üç türün yakın görüntüsü. İki turda çıkmazsa DUR, sor.

### H-4D · Kalan eylem sıçramaları (ANTIGRAVITY, NEON)

276 FAIL; en kötüleri kedi `leap` %17 ve `pounce` %15, tavşan `leap` %14 ve `lunge_bite` %13. Havalanma ve iniş anında ayak yer hedefinden havaya **tek karede** geçiyor. H-4C'deki yerel dönüş karışımı burada da kullanılır: ayak yerden, hızı süreklilikle ayrılır
ve iner (hem konum hem hız eşit). Çarpma eylemlerinde iniş sert kalabilir (sınır %6). Test sınırı değişmez. **Kabul:** `check_action_jumps` 0 FAIL ya da kalanların tek tek nedeni; yürüyüşler bit bit aynı; Python = C++.

> **KAT-2B KISMİ → KAT-2C ile kapandı (KAS-2'nin başı). GÖZ-1: at ve 6 büyük tür KABUL** (at 179° → 32°, göz dışı 0 mm değişti), dört küçük tür → GÖZ-1B. **H-4D KABUL:** 276 → 48, en kötü %6,35.
> `leap` ve `pounce` kalkış/iniş karesi gerçek bir itmedir; bu iki eylemin sınırı %6,5 olur (H-5 paketinde testte değiştirilir, gerekçesi budur). Kalan `recoil` dirsekleri görünür kusur değil, raporda kalır.

### GÖZ-1B · Küçük türlerin gözü (CODEX, sıra 3)

Kedi (143°, burun yanı), tavşan (155°, arka), tilki ve çakal (~100°, kapak). Bu türlerde göz başa göre büyük ve öne dönük; çerçeve burun sırtına ya da başın arkasına taşıyor. **Yalnız veri:** `eye.face`, gerekirse o başın halka sıklığı/konumu. `body_cage.py` ve
`BodyCage.cpp` değişmez. Göz ölçüsü ve yeri 1 mm'den çok oynamaz. Ayrıca `rt_rig_body_ipc.py` eskidi: doku irisli türde `Pupils` ağı üretilmez, 8 yerine 7 ağ beklenir (8 yanlış FAIL). **Kabul:** `check_eye_crease` 11 türde ters yüz 0, > 90° 0; dört türün yandan ve önden yumuşak gölgeli yakın görüntüsü.

### KURT-1 · Kurdun iskelet ve kas haritası (CODEX, sıra 4) — yalnız veri

At yöntemi oturdu, ikinci tür başlıyor. Kod kopyalanmaz: `muscle_map.py` türe bağlı sabit taşıyorsa parametre olur, at çıktısı bit bit aynı kalır. `muscle_layer.py` bu pakette değişmez.
1. `anatomy/wolf_body.json`: kemik grupları at şemasıyla aynı adlarda; ölçüler köpek/kurt kaynağından, bulunamayan atın orantılanmışı ve `tahmin` etiketli.
2. `anatomy/wolf_muscle_map.json`: aynı kas grupları, kapalı eğriler, zar alanları, kas başına tepe. Atta olmayan farklar: serbest kürek ve geniş omuz hareketi, parmak ucunda basış (topuk yüksek, uzun ön kol kasları), büyük şakak kası, uzun esnek bel,
   uyluğun arkasında ince ve belirgin kaslar. Kurt tüylüdür: tepeler atın yarısı.
3. Teslim: kurdun boyalı kas haritası (yan, ön, arka, alt) + `check_muscle_map` ve `check_body_skeleton` sonuçları. Sonra DUR.

### H-5 · Pençelilerde kaldırılan ön ayak (CODEX, sıra 2)

Studio'da görüldü (30 Aralık, kurt `walk`): kalkan ön pati hortum gibi kıvrılıyor. Eski kusur, bugünkü değişiklikle gelmedi. Duruşa göre en büyük açılar, yürüyüş:
| Tür | Dirsek | Bilek | Parmak |
|---|---:|---:|---:|
| kurt | 26° | 116° | 49° ters yöne |
| tilki | 30° | 121° | 51° ters yöne |
| ayı | 31° | 130° | 58° ters yöne |
| kedi | 62° | 114° | 24° ters yöne |
Dirsek az büküldüğü için bütün kaldırmayı bilek yapıyor; parmak da avuç yönünde toplanacağına öne açılıyor. Doğrusu: dirsek kaldırmayı bilekle paylaşır, bilek daha az katlanır, parmak salınımda **avuç yönünde** gevşek toplanır, basmadan hemen önce açılır.
1. Hedef açılar yayımlanmış köpek yürüyüşü/tırısı ölçümünden (dirsek, bilek, parmak; salınım tepesi). Kaynak yazılır; bulunamayan tür orantılanır, `tahmin` etiketi alır.
2. Dörtnalda bilek 145–155°: aynı kaynak/oranla sınırlanır. Atın değerleri değişmez, basılı ayak ve adım zamanı bit bit aynı.
3. Python + C++ birlikte. `check_motion_quality`'ye salınımda "parmak ters yöne > 10°" ve "bilek > kaynak + 15°" kontrolü eklenir (hata enjeksiyonlu).
4. **Eşlik kalanı (aynı pakette):** canlı testte 360/362; ayı `hit` 14. kare sağ ön parmak 5,97 mm, tavşan `death` 30. kare sol arka bilek 1,08 mm (sınır 0,1). Yumuşatma/zemin dalında iki dilin eşikte ayrı karar verdiği yer bulunup kapatılır.
5. C++ teslim edilmeden önce sözdizimi denetimi (`cl /Zs`) koşturulur; H-4D'de olmayan `rig.count` alanı kullanıcının derlemesini durdurdu.
**Teslim:** kurt, kedi, ayı ön ayak salınımının yandan 6 kareli gövdeli şeridi + test satırları.

### AT-1 · Tam at: günlük davranışlar (CODEX, ÖNCE BU) — kullanıcı isteği, 2026-12-30

Kullanıcı bütün atı hareket ederken görmek istiyor. Bugün 5 yürüyüş ve 12 eylem var; `graze` ve `kick` var, atı at yapan günlük davranışlar yok. Yeni eylemler `motions/ungulate.json` verisiyle eklenir; çözücüde eksik kanal varsa Python + C++ birlikte ve en az değişiklikle.
| Eylem | İçerik | Süre (tahmin) |
|---|---|---|
| `idle` | nefes, ağırlığı bir yana verme, arka ayağı uçta dinlendirme, kulakların bağımsız dönmesi, göz kırpma; dikişsiz döngü | 8–10 sn |
| `tail_swish` | sinek savma: kuyruk kökten uca gecikmeli savrulur, sağ/sol değişken; omuzda ve karın yanında kısa deri titremesi; arada bir ayağı yere vurma | 3 sn |
| `rear` | şahlanma: art ayaklara çökme, itiş, gövde 50–60° dikelir, ön ayaklar toplanıp havada oynar, iki art ayak yerde kalır, denge, yumuşak iniş | 3–4 sn |
| `buck` | ön ayaklar yerde, sırt kamburlaşır, iki art ayak geriye atılır, baş aşağıda | 1,5 sn |
| `paw` | tek ön ayakla yeri eşeleme, 3 vuruş | 2,5 sn |
| `head_shake` | baş ve boyun silkeleme, yele gecikir | 1,5 sn |
| `neigh` | baş yükselir, ağız ve burun delikleri açılır, karın kasılır | 2 sn |
| `drink` | `graze`'den ayrı: dudak suda, yutkunmada boyun dalgası | 5 sn |
1. `graze` düzelir: ağız gerçekten yere değer (dudak–zemin ≤ 3 cm), bir ön ayak önde durur, otu koparırken baş kısa çekilir, çiğnerken çene yandan döner; arada bir adım ve kuyruk savurma.
2. `rear` fiziği: ağırlık merkezi basılı iki ayağın üstünde, art ayak kayması ≤ 5 mm, kalça/diz/topuk sınır içinde. Kaynak bulunan zaman ve açı yazılır, bulunamayan `tahmin`.
3. **Teslim bakışı:** `python scripts/character/horse_live_viewer.py docs/dev/.captures/horse_live/index.html` (Claude yazdı: deri, kas, iskelet, saydam; bütün hareketler). Yeni eylemler orada kendiliğinden görünür; adı `horse_live_viewer.html` içindeki `TR` tablosuna eklenir. Kaslar bu sayfada deri ağırlığıyla
   taşınır, `efor` ayak basışından gelir; KAS-2 bitince sayfa onun çözümünü gösterir (paket KAS-2'nin parçası).
4. **Kabul:** `check_action_jumps` yeni eylemlerde 0 FAIL, zemin ≤ 15 mm, eski hareketler bit bit aynı, `cl /Zs` temiz; sonra kullanıcı sayfaya bakar.

### KAVAL-1 · Düz kaval ve darbe salınımı motora (CODEX, AT-1'den sonra)

Kullanıcı gördü: ön kaval yay gibi eğiliyor. Kemik düz, **deri** eğiliyordu: bilekte derinin %85'i hâlâ ön kola bağlı, geçiş kavalın üst %40'ına yayılıyor (`chain.at(mid, .12, 1.2)` + seyrek halka + iki bölme). Ayrıca ayak basınca kas ve yağın darbeyle salınmasını istedi.
Çalışan örnek Claude'dan: `scripts/character/soft_swing.py` (self-test PASS), canlı sayfaya bağlı. **Bu iki bağlantıyı sayfadan sökme.**
1. **`tight_joints` gövdeye girer:** `body_cage.make` ve `BodyCage.cpp` (bölmeden sonra, 4 etki sınırından önce); eklem bandı veri olur (`joint_band`), bütün dört ayaklılarda ölçülür. Atta deri kavalın %20–80'inde tek kemiğe bağlı. Bilek 100° bükülünce iç yüz kendi içine geçmez:
   hacim kaybı ≤ %15, ters yüz 0; gerekirse eklemin iki yanına birer halka eklenir, ağırlık yeniden yayılmaz. Topuk çıkıntısı (calcaneus) kavalla birlikte döner.
2. **`swing` motora girer:** bölge başına tek sönümlü kütle (4 bacak + karın), kemik ivmesi + toynak çarpma hızı sürer; etki payı deri–kemik uzaklığından. Karede 5 küçük hesap, GPU'da tek vektör toplamı; oyunda da çalışır. IPC + Python: açık/kapalı, miktar, bölge frekansı/sönümü.
   Kapalıyken sonuç bit bit bugünkü. Frekans, sönüm ve paylar **tahmindir**; ölçülmüş kaynak bulunursa değişir. `D-2` bu maddeyle kapanır.
3. **AT-1'den görülen:** `rear`'de kuyruk bacak arasından öne kıvrılıyor; gövde dikilince kuyruk yer çekimiyle aşağı/geriye sarkar.
4. **KAS-2 tabanında göz:** canlı sayfadaki at eski `base_fixed.npz` tabanından, bu yüzden göz altındaki katlanma geri gelmiş. Taban GÖZ-1'li gövdeden yeniden kurulur.

> **KAS-2 KISMİ (Claude, 2026-12-30).** Görünüş kabul edilebilir, canlı sayfada kalır. Sonraki tur tek konuya bakar: deri kasa giriyor (1077–1747 köşe) ve kemik 22 mm. Yeni sınırlar: giriş derinliği P99 ≤ 2 mm, kemik üstü ≤ 3 mm; gerilme P95 ≤ %30 yeterli sayılır. Sırası KAVAL-1'den sonra.

### ÖNB-1 · Ön bacak–gövde bağlantısı ve karnın kendi davranışı (CODEX, KAVAL-1'den sonra)

Kullanıcı gördü: ön bacağın karına bağlandığı yer kalın; karnın kendi davranışı yok. Saydam görünümde doğrulandı (`walk`, 0,3. sn, yandan): dirseğin arkasında karın alt çizgisinden ön kolun ortasına inen, **içi boş** (kemiksiz, kassız) kalın deri perdesi var.
Duruşta ölçüm (bacak ağırlıklı deri, ön-arka × yan): y 0,90'da 371 × 129 mm, y 0,85'te 269 × 138, y 0,80'de 204 × 129, y 0,75'te 183 × 121. Dirsek eklemi y 0,93, z 0,36; göğüs altı orta çizgisi z 0,3'te y 0,80. Bacak gövdeye z 0,25–0,65 boyunca, 40 cm'lik tek halkayla dikili.
**Anatomi:** ön bacağın gövdeyle kemik eklemi yoktur; kürek ve üst kol göğüs duvarının **yanında** kaslarla asılıdır. Dirsek ucu göğüs altı hizasında, kaburganın hemen yanında ve **dışarıdan görünür**; ön kol onun hemen altında serbest başlar. Bacakla göğüs arasında dar koltuk altı boşluğu,
dirseğin arkasında yalnız ince, gevşek bir deri kıvrımı vardır.
1. **Biçim:** arka dikiş sınırı dirsek ucunun 2–3 cm arkasına gelir; dirsek ucu (olecranon) deride küçük çıkıntı olarak okunur. Ön kol dirseğin altında kendi kasının kalınlığındadır: deri, altındaki kas/kemikten en çok 12 mm uzakta (y 0,60–0,88). İki ön bacak arasında göğüs dolu, bacağın iç yüzü göğüsten ayrı.
2. **Kıvrım:** dirsek arkası derisi `bind` ≈ 0, ince (deri + ≤ 5 mm yağ), `slide_mm` büyük: bacak öne gidince açılır ve gerilir, geri gelince katlanır. Kalın dolgu taşımaz. Kasık–diz kıvrımı (arka bacak) aynı kuralla.
3. **Askı:** gövde ön bacakların arasında asılıdır: basışta göğüs kürekler arasında 1–3 cm alçalır, uçuşta geri çıkar; kürek göğüs duvarında kayar (sırt çizgisinden kürek tepesi oynar). Değerler kaynaktan, yoksa `tahmin`. Ayak teması ve adım bit bit aynı kalır.
4. **Karın ayrı kütle:** bugün karın yalnız omurgayı izliyor, üstüne `soft_swing`'in tek kütlesi biniyor. Yeni: karın torbası omurga ve kaburga kavsine asılı, **hacmi korunan** tek kütle; ileri-geri ve aşağı-yukarı salınır, öne kayınca önü dolar arkası boşalır. Bacak ona dokununca karın içeri itilir, bacağın içine girmez.
   Nefes: karın yanı ve son kaburgalar genişler; dörtnalda ve hızlı koşuda **adım başına bir nefes**, yürüyüş ve duruşta bağımsız ritim. Efor artınca karın yanı kası gerilir, salınım azalır.
   **Karın doludur ve deriyi o sürer (kullanıcı):** içi bağırsakla dolu, ağır ve yumuşak kütle; boş kabuk ya da yalnız deri titreşimi değil. Sıra: gövde hareketi → iç kütle geç kalır → karın duvarını iter → deri onu küçük bir gecikmeyle izler ve üstünde hafif kayar.
   Hareket **hafif** kalır: en çok alt orta çizgide, kaburga ve sırta doğru sıfıra iner; duruşta yalnız nefes görünür, ani duruşta bir iki salınımda söner. Genlik, frekans ve sönüm veridir (`tahmin`).
   `soft_swing.py`'nin karın bölgesi bununla değişir; aynı anda iki salınım çalışmaz.
5. **Ölçü:** içi boş deri (en yakın kas/kemiğe > 25 mm) y 0,60–0,95 bandında ≤ %3; karın hacmi ± %2; `walk`/`gallop`/`rear`'de karın–bacak girişimi 0 köşe; ters yüz 0; gövde siluetinin geri kalanı ≤ 3 mm değişir. Python + C++ aynı.
**Teslim:** canlı sayfa yenilenir; yandan ve önden-alttan, duruş/`walk`/`gallop`, eski | yeni.

### ÖNB-1B · Pürüzsüz ön bacak bağlantısı ve baş derisi (CODEX, sıra 1)

Claude kabul turu (2026-12-30, canlı sayfa): KAVAL-1 KABUL (canlı GPU M-1 derlemesinde). ÖNB-1 yandan iyi, **önden-alttan RED**: iki ön kolun iç yüzü ve dirsek arkası buruşuk. Bu alanda 30° üstü kırık kenar KAVAL tabanında 35, ÖNB'de 147, KAS-2 sonunda 174; kenar açısı P95 6,6° → 20,4°.
Neden: `front_attachment_shape` bölünmüş ağın noktalarını tek tek içeri çekiyor, `attachment_normal_guard` bazısını durduruyor; komşular ayrı yere gidiyor.
1. **Yöntem değişir:** biçim **kaba kafeste** verilir (`legs.front.rings`, `faces` dikiş sınırı, gerekirse 1–2 yeni halka); pürüzsüzlük bölmeden gelir. `front_attachment_shape` ve `attachment_normal_guard` sökülür (Python + C++ + veri). Göğüs askısı ve karın kütlesi kalır.
2. **Ölçü değişir (Claude'un eski sınırları kas haritası olmayan iç yüzde gerçekçi değildi):** ön kol çevresi, altındaki kas+kemik dış hattından en çok 20 mm uzak (yatay kesit, y 0,60–0,85, yana ve arkaya; iç yüz ≤ 35 mm). Dirsek ucu görünür. Aynı alanda kırık kenar ≤ 35, P95 ≤ 7°; bölge dışı ≤ 3 mm. Ağ sayısı değişirse kas/deri eşlemesi yeniden kurulur, eski dosyaya uydurulmaz.
3. **Baş derisi:** baş ekleminden 5–15 cm ileride deride `head`+`jaw` payı medyan 0,02–0,49; yanak ve çene arkası boyunla gidiyor, `graze`'de çene altı şişiyor ve kafatası deriden 58 mm çıkıyor. KAVAL-1'deki dar eklem bandı buraya da: geçiş yalnız ense ve gırtlakta,
   yanak ve çene kemiği üstü tamamen `head`/`jaw`. `graze`, `drink`, `neigh`, `head_shake`'te kafatası–deri ≤ 5 mm taşma, ters yüz artışı 0. Dört ayaklıların hepsinde ölç, bozuk olanı aynı veriyle düzelt.
4. **KAS-2 üçüncü tur YOK.** Kas girişi P99 7 mm bilinen kusur olarak kalır: opak deride görünmez, yalnız Saydam görünümde. Yeni taban üstünde bir kez koşulur, pürüz artmıyorsa kabul.
**Teslim:** canlı sayfa; önden-alttan duruş ve `graze` yandan, eski | yeni. Kendi görüntünde kırışık görüyorsan teslim etme.

> **ÖNB-1B KABUL (Claude, 2026-12-30, canlı sayfa).** İç yüz pürüzsüz (kırık kenar 0), çene şişmiyor. P95 7,465° (sınır 7°) ve ön kol uzaklığı görünüşü bozmuyor, bırakıldı. Bilinen: `graze`'de omuz önünde keskin kıvrım. **M-1 kaynak KABUL**, canlı test derlemeden sonra.

### M-1 · Sinematik atın motora geçişi (CODEX, sıra 2, ÖNB-1B'den hemen sonra)

Bugün Studio'da yalnız seyrek gövde, hareketler ve kontrol iskeleti var. Anatomik kemik ağı, kas ağı ve KAS-2 derisi yalnız Python'da ve canlı sayfada; `MusclePose.cpp` derleniyor ama onu çağıran yok.
1. **Veri:** Python bir kez pişirir, motor okur: sık deri (efor 0 ve 1 uçları), kas ağı, kemik ağı, ağırlıklar, et payı. Tür başına tek sürümlü ikili dosya; motorda kas çözücüsü yeniden yazılmaz. Dosya yoksa ya da rig uyuşmuyorsa açık hata.
2. **Sahne:** hepsi flat SoA, mevcut GPU skinning'den geçer; deri, kas, kemik ayrı mesh, aynı iskelete bağlı. Görünüm **Deri / Kaslar / İskelet / Saydam** karakter başına çekirdek değeridir, panel onu yalnız gösterir.
3. **Hareket:** efor (basış yükünden + elle çarpan), `soft_swing`, karın kütlesi ve nefes karede sayı olarak hesaplanır; poz ve adım bit bit aynı kalır. Vulkan RT, RayFusion ve Material görünümü aynı deriyi gösterir.
4. **IPC + Python + yetki + tarif:** kalite (`game` / `cinematic`), görünüm, efor, salınım; kaydet-aç korunur. Panel aynı değerleri düzenler. Varsayılan `game`: bugünkü sahneler değişmez.
5. **Ölçü:** aynı pozda Python ile fark ≤ 0,5 mm; tek test betiği, boş sahne; ek GPU süresi ve bellek raporlanır.

> **M-1 KABUL, iki kusurla (Claude, 2026-12-30, 14:44 derlemesi, canlı).** Yükleme ~0,8 sn; deri, kas ve iskelet Material, RayFusion ve Vulkan RT'de doğru; maske 12/12; görünen parçaların dinlenme ve yürüyüş farkı 0,000 mm (CPU geometrisi, GPU geri okuması değil); Python, kaydet-aç ve oyuna dönüş geçti. Kusurlar M-1B'de.

### M-1B · Sinematik atın iki kusuru (CODEX, sıra 1)

1. **Seçili klip oynarken et, karın ve efor donuk.** `applyAuthoringPose` (RigPoseAuthoring.cpp:128) `true` dönünce `Renderer::updateAnimationWithGraph` `continue` ile çıkar, `PhysicalAnimation::applySecondary` hiç çağrılmaz. Studio'da `rig.create_motion_clip` klibi kendiliğinden seçer ve boş adla bırakılamaz, yani kullanıcının ilk gördüğü yol budur. Ölçüm: `authored_clip` yolunda ayak yükü hep 1, salınım 0; kaydet-aç + `anim.play` (`ozz`) yolunda et 4–12 mm, karın ±5–10 mm. Düzeltme oyun gövdesinin `FleshSwing`'ini, yüzü ve ikincil hareketi de kapsasın (aynı erken çıkış; ayrıca doğrula). Şekil ağırlığı deri hesabından ÖNCE yazılsın, bir kare geriden gelmesin. Poz düzenlerken ve dururken salınım ilerlemez, birikim sıfırlanmaz.
2. **Saydam görünüm.** `CinematicAnatomyRuntime.h` `view()` `opacityAlpha` yazıyor, okunan alan `opacityProperty.alpha`. Canlı denemede deri 0,12 / kas 0,40 opaklık ve **geçirgenlik 0**, Vulkan RT'de tertemiz (iskelet, kas ve deri birlikte). Aynı değer Material'da düşük opaklığı kesip deriyi yok ediyor; geçirgenlikle de kas yalnız dışarı taşan lekeler olarak kalıyor. RT'de bu değerler; Material/RayFusion'da deri saydam, iskelet görünür, kas lekesi yok. Görünümden çıkınca malzeme eski değerine döner.
3. Küçük: `head` ekleminin adı değiştirilmiş gövdesiz at `cinematic_anatomy_body_missing` ile reddediliyor, beklenen rig uyuşmazlığıydı. Rol eşlemesi adı doğru taşıyorsa testi, taşımıyorsa doğrulamayı düzelt.

**Kabul:** `rt_cinematic_character_ipc.py` seçili klip yolunda salınımı sıfırdan büyük ölçer (test 12 adımlık klip üretir; tek adım 1 sn'den kısa, sonra donar). Testin RayFusion sayacı, görünür parça ölçüsü ve poz kipi sırası Claude tarafından düzeltildi, geri alma.

### K-1A · Kürk sinematiğe hazır (CODEX, M-1B'den sonra, SİN-1'den önce)

Claude kod incelemesi (2026-12-30; canlı ölçüm yok). **Sağlam olan:** gerçek B-spline tel, segment başına yuvarlatılmış koni ve AABB, GPU'da çoğaltma + yerinde refit, dört loblu tel ışığı (R, TT, TRT, MS), derin öz gölge, kürk haritası (boy, yön, renk). Bunlar değişmez. Eksikler, önem sırasıyla:
1. **Dolaylı ışık (en büyük görünüş açığı):** `hair_closesthit.rchit` yolu bitiriyor (`scattered = false`); gök yalnız sabit 0,15 / 0,25 çarpanı, ayrıca sahne ışığından bağımsız `0.01 * hairColor` parlaması var, telden tele saçılma `diffuseSoftness` ile taklit.
   İş: tel ışığından yön örnekleyip yolu sürdür (sinematik kip, sıçrama sayısı veri); gök ve çevre ışığı görünürlükle gelsin; sabit parlama ve elle ambient bu kipte **kalksın**. `emission` ışık döngüsünün içinde: ışık sayısıyla çarpılıyor, dışarı alınır. Test: beyaz fırında enerji ≤ 1, karanlık sahnede tel siyah.
2. **Çarpışma:** tel yalnız kökündeki düzlemden 2 mm itiliyor; boyun, omuz, bacak tanınmıyor. Uzun yele ve kuyruk için kemiğe bağlı kapsüller (gövde verisinden) + sürtünme. Kuyruk bacağa, yele boyuna girmez. Kısa gövde tüyünde fizik kapalı kalır, deriyi izler.
3. **Zaman:** her `restyleGroom` çağrısı sabit 1/60 sn'lik bir adım; hız kare sayısına ve ayar değişikliğine bağlı. Sabit adımlı biriktirici, simülasyon saatinden; aynı 2 saniye 30 ve 120 karede aynı sonucu verir. Dönen/hızlı gövdede ataleti dene.
4. **Tel–tel:** yele ve kuyrukta yalnız hacim koruma (komşu kılavuz itmesi); tam tel çarpışması yapılmaz.
5. **Yoğunluk ve bellek ölçümü:** segment 80 B + AABB 24 B + BVH; ayrılan yer en kötü duruma göre. 2–8 mm tüyde 4 nokta ve bölmesiz yeterli mi, ölç. 0,5 / 1 / 2 / 4 milyon telde bellek, kurulum ve refit süresi tablo olur; görünüş ona göre seçilir.
6. **Kök (ÖNCE BU, kesin kusur):** `generateChildStrand` çocuk telleri kılavuzun çevresine **dünya XZ düzleminde**, hepsi tam `childRadius` uzaklıkta bir halkaya koyuyor. Yatay kafa derisinde olur; atın dik böğründe köklerin yarısı derinin içine, yarısı havaya düşer, at yuvarlanınca halka deriyle dönmez. Çocuk kökü deri üçgenine bağlansın (yön, boy, renk oradan; şekil en yakın 3 kılavuzdan karışsın), dağılım alana göre eşit olsun. C++ ve `hair_expand.comp` birlikte. Kök–deri uzaklığı ≤ 0,3 mm, `roll` klibinde de.
Studio raster görünümü düz çizgi ve sahte ışıktır (`hair_viewport_frag.frag`); bu paketin işi değildir, oyun yolu `hair.bake_game_fur`.

> **M-1B ve K-1A KABUL (Claude, 2026-12-30, 16:08 derlemesi, canlı).** Seçili klip oynarken et 12,5 mm, karın 20 mm, durunca sabit; saydam görünüm Vulkan RT ve Material'da doğru; oynarken görünen parça farkı 0,000 mm. 1 milyon telli kürk dinlenmede ve yürüyüşte deriye yapışık, ışık testi (0/1/4/16) PASS. Sürücü belleği 0,5M tel 682 MB, 1M tel 1.340 MB; 2M ve 4M denenmedi. Yuvarlanma canlı denenmedi. Kalan kusur hız: HIZ-1.

### HIZ-1 · Sinematik at akıcı oynasın (CODEX, sıra 1)

Ölçüm (boş sahne, Material, 24 fps çizelge, `viewport.capture` açık): oyun atı 19,5, sinematik at 5,7, efor ve salınım kapalı sinematik 12 kare/sn. Kare ~130 ms: animasyon 22, `accel.vulkan_rt.update_geometry` 17, çizim 9, kalanı sayaçsız. Ana iş parçacığından 10 yığın örneği: 4 `updateShapeBase`, 3 `TriangleMesh::applySkinning`, 2 `resetCPUAccumulation`, 1 diğer.

1. `VulkanShapePass.cpp:115 updateShapeBase`: her kare bütün delta listesi işlemcide yeniden kurulup yüklenir ve çit beklenir. Delta ve taban bir kez cihaz belleğine; karede yalnız ağırlıklar gider, bekleme yok, iş aynı komut akışında.
2. `applyAuthoringPose` her kare işlemcide şekil + deri hesaplıyor. Oynatma sırasında GPU yolu yeterliyse CPU kopyası yalnız istendiğinde (duraklatma, seçim, `samples`) yenilensin. Gizli parçalar için iş yok.
3. `Renderer.cpp:6083 resetCPUAccumulation`: CPU çizimi kullanılmıyorken her kare bütün görüntü tamponlarını doldurmasın; yalnız geçersiz işaretlesin, CPU çizimi başlarken temizlesin.
4. Sayaçsız süreye `RTPERF_SCOPE` ekle. Test: `rt_cinematic_character_ipc.py` kuyruk denetimi yürüyüşte ölçüyor (0,01°), dörtnalda 1,25°; denetimi dörtnal klibine taşı.

**Kabul:** aynı ölçümde sinematik at ≥ 20 kare/sn, görüntü ve konum testi değişmez, kürk kökleri deride kalır.

### SİN-1 · İlk sinematik at render'ı (CODEX, HIZ-1'den sonra)

Kullanıcı isteği: gerçekçi at dokusu + motorun kürkü + normal ve roughness haritalarıyla sinematik render. Yeni kürk ya da render sistemi yazılmaz.
1. **Doku:** kendi üretimimiz; başka modelin ya da fotoğrafın dokusu kopyalanmaz, dışarıdan yalnız CC0 alınır ve kaynağı yazılır. 4K takım: renk (doru; koyu bacak, burun ve göz çevresi), roughness (burun ve dudak nemli, toynak yarı parlak, göz ıslak), normal (yalnız gözenek, kırışık, toynak halkası).
   **Kas ve damar normal haritaya boyanmaz**, sık ağın gerçek biçiminden gelir. UV mevcut `UvService` ile.
2. **Kürk:** `hair.*`, `use_mesh_map`; vücutta kısa yatık tüy (yaklaşık 2–8 mm, `tahmin`), yön anatomiye göre; yüzde ve bacakta daha kısa; burun, göz kenarı ve toynak çıplak. Yele, perçem, kuyruk ayrı uzun tel grubu. Kısa tüy kas biçimini örtmez, ışık kas üstünde kayar.
   Deri görünmeden önce tel sayısı ve bellek **ölçülür**; tavan koda yazılmaz.
3. **Render:** Vulkan RT, alçak yan güneş + gök, sade zemin, uzun odak ve hafif alan derinliği. Üç kare: duruş yandan, dörtnal yandan, baş yakın. Sonra 3 saniyelik dörtnal. 1920×1080; süre, örnek sayısı ve bellek raporlanır.
4. Sahne ve görüntüler yereldir, depoya girmez. Karar kullanıcının; ajan "bitti" demez.
Damar (G-3) ve yüz kırışığı (Y-1) bu render'ı beklemez ve onu bekletmez; aynı sahne onlar gelince yeniden çizilir.

> **HIZ-1 KABUL (Claude, 2026-12-30, 18:13 derlemesi, canlı).** Dörtnal, Material: sinematik 28 kare/sn (capture açık; testte 21), capture kapalı 136; eskisi 5,7. Zaman çizelgesi 24 kare/sn tutuyor, CPU konumu Python ile ≤0,001 mm, yuvarlanmada 128 kürk kökü 0,000 mm. İki kalan kusuru Claude düzeltti, DERLEME BEKLER: (1) `uploadTriangleMeshIndexed` önbellekteki BLAS'ta şekil bağını her karede yeniden kuruyor, görünen her parçanın sabit verisi yeniden yükleniyordu (~10,6 ms); (2) sinematikten oyuna dönünce silinmiş ağın bağı bütün toplu deri yolunu başarısız sayıp yavaş yola düşürüyordu. Test sayacı `display_frames` → `frames_submitted` (ilki yalnız Rendered yolunda artar).
>
> **SİN-1 KISMİ, görüntü KABUL DEĞİL (Claude).** Boru hattı çalışıyor (UV, 4K doku, 500 bin tel, 72 kare dizi). At plastik duruyor; eksikler SİN-1B.

### SİN-1B · At canlı dursun (CODEX, sıra 1)

Hedef: `01_rest_side`, `02_gallop_side`, `03_head_close` yeniden, aynı açılarla, 1680×945, 64+ spp. Kas ve damar boyanmaz, taklit kabarma yok.
1. **Gövde tüyü:** şimdi parlak deri üstünde seyrek açık benekler görünüyor. Deri mat olsun (kürk altında roughness ≥0,8, düşük specular), tel rengi haritadan deriyle aynı ton, gövdede örtücülük tam (1M ile başla, bellek ölç). Parlama deriden değil telden gelsin. Karında ve sırtta açık benek kalmasın.
2. **Yele:** boyuna yapışık, gri, altı makasla kesilmiş bir levha. Kök tepe çizgisinde olsun (şimdi tepe açıkta, yele yandan başlıyor), koyu kahve-siyah, tutamlı, boyu %30–40 değişken, uçları incelen; perçem ve kuyruk ucu da aynı. Yanakta başıboş teller kalkacak.
3. **Göz ve burun:** göz çevresindeki ve burun deliğindeki parlak halka kalksın (ıslaklık maskesi fazla geniş). Göz koyu kahve, yatay göz bebeği, tek net yansıma. Dudak çizgisinde beyaz tırtık kalmasın.
4. **Işık:** sıcak alçak güneş + gök dolgusu + zayıf arka ışık; at orta tonda, zemin sade ve attan ayrı. Ateşböceklerini örnek sayısı ya da kırpma ile gider, boyama yok.
5. **Tek varlık:** UV'li `horse.rtanat` kanonik dosya olsun (kaynak + `x64/Release`), deri/kas/kemik konum ve ağırlıkları bit eşit kalsın. Sahneler yeni derlemeyle açılsın; doğrulanınca kendi `runtime_1608` kopyanı sil.
6. **Küçük C++:** `rest_view` iken `rig.anatomy.get samples=true` son animasyon paletini veriyor, `cpu_samples_fresh=true` diyor ve CPU köşelerine eski pozu yazıyor (`CinematicAnatomyRuntime.h`: `s.palette` yalnız `evaluate`'te tazeleniyor). Dinlenme paleti de aynı duruma yazılsın. Kürk doğru, `hiz1_hair_roots.rest` testi bu yüzden 199 mm FAIL veriyor.
Kabul: görüntüler Claude + kullanıcı; `/Zs` PASS. Yeni canlı at videosu yapma, önce durağan görüntüler.

> **SİN-1B KISMİ (Claude, 2026-12-30).** KABUL: tutamlı koyu yele, yatay göz bebeği, mat deri haritaları, kanonik UV'li `horse.rtanat`, dinlenme paleti kodu (`/Zs` 6/6; canlı derleme bekler). KABUL DEĞİL: ışık ve tüy tonu (pembe kil gibi), gürültü giderici tüyü siliyor.
> Claude aynı sahnelerde ışığı denedi (`sin1b/isik_denemesi_bas.png`, `isik_denemesi_dortnal.png`): karşı nokta ışığı kapalı, güneş yükseklik 35° / azimut 130° / şiddet 10 / boyut 0,6, atmosfer 1,0, gürültü giderici kapalı → at doru ve hacimli okunuyor. Son görüntüde kamera EV'si etkisiz (+1,5 ile +2,5 aynı piksel); çalışan ayar `post.set_exposure`.

### SİN-1C · Poz sızıntısı + son görünüm (KABUL, 2026-12-30, 20:09 derlemesi canlı)

1. **Kusur, önce bu:** aynı oturumda `horse_sin1b_gallop.rtp` aç → `Sin1Gallop`, Animated, kare 15 → render; sonra `horse_sin1b_head.rtp` aç → render. Deri ÖNCEKİ projenin dörtnal pozunda, kürk dinlenmede: kafada kürk deriden kopuk. Tek başına açınca doğru. Proje değişince önceki projenin palet, ertelenmiş deri, BLAS/önbellek durumu temizlenmeli; yeni sahnenin ilk karesi kendi pozuyla derilenmeli. Aynı adlı karakterle ve `project.new` sonrası da dene. Kök nedeni yaz, belirtiyi gizleyen ek çağrı koyma.
2. **EV:** `camera.set_ev_compensation` tarifi "her kipte uygulanır" diyor ama `render.start` çıktısı değişmiyor. Ya uygula ya tarifi ve paneli düzelt; hangisi olduğunu post pozlama kipinin sözleşmesine göre seç.
3. **Işık:** yukarıdaki değerlerden başla; zemin rengi ~0,12 nötr sıcak, pozlama `post.set_exposure` ile (at orta tonda, gökyüzü patlamasın). Dörtnalda gölge atın önüne düşmesin diye azimut ayarlanabilir.
4. **Tüy tonu:** gövde teli derinin kendisinden daha gri-pembe duruyor (kürksüz yanak daha doğru doru). Beyaz yansımayı azalt, pigmenti kahveye çek; parlama yalnız güneşe bakan sırtta ince kalsın. Kırmızı lekeler bitsin.
5. **Tüy okunsun:** gürültü giderici tel ayrıntısını siliyor. Baş planı gidericisiz 256+ spp, ateşböceği varsa kırpma. Baş görüntüsünde tek tek kıl yönü seçilmeli.
6. **Karın:** dörtnalda ön dizin üstündeki karın derisinde enine kırışıklar var (`isik_denemesi_dortnal.png`). Boyama yok; ağırlık/et payından mı normalden mi, nedenini ölç ve düzelt.
7. **Göz (kullanıcı gördü):** göz bebeği keskin köşeli dikdörtgen duruyor. Yatay kalsın ama yumuşak kenarlı uzun oval olsun; iris daha koyu kahve, bebekle geçişi yumuşak.
8. **Ekran kartı belleği (kullanıcı 11,2 GB gördü):** ölçüm (18:13, taze oturum, süreç MB): boş 691, rest 6.906, gallop 9.182, rest 8.719, head 9.121, sonra `project.new` 4.502. Yani sahne kapanınca ~3,8 GB geri verilmiyor (`other` 2.252 MB: kürk tamponları olası; `scratch` 1,5 GB da kurulumdan sonra tutuluyor). Proje değişince eski kürk/scratch bırakılsın; `project.new` sonrası süreç boş hâlinin +500 MB'ı içinde. Gövde kürkü için hedef: bütün sahne ≤6 GB; 1M/2M/4M teli aynı ışıkta karşılaştır, gözle fark yoksa az olanı seç (teli kalınlaştırıp sayıyı düşürmek serbest). Tavan koda yazılmaz, sahne ayarıdır.
Teslim: aynı üç açı + `/Zs` + tek derleme listesi. Kullanıcı 1, 2, 8 ve bekleyen HIZ-1 ek düzeltmelerini TEK derlemede alacak; görüntüleri 18:13 motoruyla, her sahne için taze oturumda üret.

> **SİN-1C canlı sonuç:** poz sızıntısı bitti (3 geçiş, deri 0,000 mm, görüntü farkı gürültü kadar). Sinematik dörtnal/yürüyüş 28 → 42 kare/sn, `static_upload` 0; kürk kökü dinlenme ve yuvarlanma ≤0,001 mm. At sahnesi render'da ~4,2 GB. Kapanınca kalan 1,10 GB; atsız boş render da 1,23 GB bırakıyor, yani attan kalan yok. Kas verisi GPU'da canlı (efor 0/2 görüntüyü değiştiriyor). Karın bantları gitti. Kalan iki görünüm kusuru G-3 madde 6'da.

> **Sıra (2026-12-30, gece):** SİN-1C ✔ → **SAÇ-1 yele/parlama (Codex'te)** → BÖL-1 → FIRÇA-1 → BÖL-2 → G-3 damar → Y-1/Y-2 yüz → kurt.

### SAÇ-1 · Parlayan, hacimli yele ve kuyruk (CODEX, sıra 1; G-3'ten önce)

Kullanıcı: saçta yansıma lobları görünmüyor, yele ve kuyruk düz levha. Claude ölçtü (20:09 derlemesi, `sin1c/sac_parlama_denemesi.png`, aynı kamera, 32 spp):
**shader sağlam** (`hair_transport.glsl`: R, TT, TRT, MS, kaplama); **neden malzeme**. Yelede `roughness` 0,39 / `radialRoughness` 0,43 / `specularTint` 0,57 parlamayı ~30°'ye yayıp koyultuyor.
Yalnız ışığı değiştirmek etkisiz; 0,16 / 0,22 / 0,1 ve `tint` 0 ile ışıkla yer değiştiren gerçek parlama bandı çıktı.

1. **Malzeme:** yele, perçem, kuyruk için yukarıdaki değerlerden başla; pigmenti TRT'nin sıcak ikinci parlaması görünecek kadar aç (bugün `absorption` 1,75/2,5/3,5, neredeyse siyah), tel başına küçük renk/değer farkı ver. Kısa tüyde 0,22 / 0,28 / 0,4 gri kırağı yaptı: ara değer bul, parlama ipeksi ve yalnız ışığa dönük yerde olsun.
2. **Eksik yetenek:** saç malzemesi script'ten yazılamıyor (`hair.update` malzeme alanı taşımıyor; deneme `.rtp` düzenlenerek yapıldı). `hair.get/update` içine malzeme alanları: çekirdek, IPC, Python, tarif, geri alma. Tel yeniden üretilmez.
3. **Gerçek hacim:** bugün 864 kılavuz, 22 tutam, uçta %80 birleşme ve deriden birkaç mm açıklık = tek katlı levha. Motorun saç geometrisiyle (kılavuz + çocuk tel, `BodyMane.cpp` ve `HairSystem`) çok katlı kur: ensede kök şeridi 2–4 cm enli ve iki yana dökülen, üst üste binen katmanlar, tutam içinde ve tutamlar arasında derinlik, değişken boy ve uç incelmesi, serbest tek teller. Kuyruk kökten her yöne çıkıp aşağıda toplanan dolu hacim. Dişli testere kenarı ve düz kesim yok.
   Kalıcı yol motorda olsun: yeni at kurulunca da aynı yele çıksın, yalnız yerel sahneye betikle yazılmasın.
4. **Hareket:** mevcut dinamik korunur; dörtnalda tutamlar ayrı ayrı gecikir, boynun içine girmez.
5. **Sınır:** uzun tel toplamı ≤150 bin, render belleği ≤6 GB, kök ≤0,3 mm, oynatma ≥30 kare/sn.

Kabul görüntüsü: baş yakın plan, önden/üstten yele (kalınlık görünsün), arkadan kuyruk, dörtnal. Her birinde iki güneş açısı: parlama bandı ışıkla yer değiştirmeli. `/Zs` + derleme listesi, commit yok.

### HIZ-2 · Tam kürkle canlı hız + `hair.update` taramayı silmesin (Codex, BÖL-1'den ÖNCE)

**20:58 derlemesinde canlı ölçüm (Material + fast_raster, 1M kısa + 111.872 uzun tel, dörtnal):** 0,63 kare/s
(eski 0,31). Kare 1.614 ms: `render.hair.upload` ~1.300, `sim.hair.step` toplam ~230/kare (4 grup), `raster_lines` ~430,
`raster_transfer` ~91. Yani yüklemenin **~780 ms'si sayaçsız** ve raster bloğunun DIŞINDA. Yalnız uzun 1,49;
yalnız kısa 0,82 kare/s.

1. **Sayaçsız 780 ms:** `uploadHairToGPU` Material görünümünde de Vulkan RT yolunu her kare koşuyor (grup başına ikinci
   `ChildSurface::Surface` kurulumu + `append` + `uploadHairGuidesGPU`). Önce alt sayaç koy, sonra kaldır: ekranda RT saç
   çizilmiyorsa RT yüklemesi ERTELENİR; Rendered'a geçişte ve `render.start`'ta güncel pozla BİR kez yapılır.
   Sinsi arıza: ilk render eski pozun saçını gösterir. Kabul testi: oynat → dur → render ile taze açılış → aynı kare farksız.
2. **Aynı yüzey karede bir kez:** sim, raster ve RT aynı pozlanmış yüzeyi ayrı ayrı kuruyor. Kare başına tek kurulum;
   dinlenme verisi, CDF ve en yakın üç kılavuz poz değişince yeniden hesaplanmaz.
3. **Telleri ekran kartında üret:** raster yolu kareye ~292 MB CPU çizgisi yazmasın. RT'nin `hair_expand` kuralı raster
   aygıtında da çalışsın; CPU yalnız kılavuz + pozlanmış yüzeyi yollasın. RT ile raster aynı telleri göstermeli (tek ortak
   GLSL, kopya değil). Yeni iş yeni dar modülde; `Renderer.cpp`, `VulkanBackend.cpp` yalnız çağrı satırı.
4. **`hair.update` hatası:** `updateHairGroom` her çağrıda `regenerateGroom` koşuyor; yalnız `visible` değişince bile
   kılavuzlar normal boyunca DİK üretiliyor, taranmış yele kirpi oluyor (canlı görüldü). Düzelt: `visible` geometriye
   dokunmaz; stil alanları (clumpiness, curl, wave, frizz, çocuk sayısı/yarıçapı, kalınlık, fizik) mevcut kılavuzla
   restyle/çocuk üretimi yapar; yalnız kılavuz sayısı, nokta sayısı, tohum/maske değişimi yeniden üretir. `apply_preset`
   aynı yoldan geçer. Test: gizle/göster ve clumpiness sonrası `hair.get include_strands` taranmış noktaları bit eşit.
5. **Görünüm (küçük, yalnız varsayılan malzeme/üretici):** yele parlaması gri-gümüş ve geniş; koyu yelede dar ve daha
   sönük olmalı. Tutam uçları küt kesik; uçta kılavuz boyu dağılıp incelmeli. Shader'a dokunma.

6. **Kayıttan açılan atta yavaş şekil yolu:** aynı ölçümde `accel.vulkan_shape.fallback` 6 karede 12 kez, ~8 ms/çağrı;
   yeni kurulan atta (kürksüz canlı test) 0. Sahne açılışından sonra şekil bağı neden kurulmuyor, bul ve düzelt.

Kabul: tam kürk ≥30 kare/s, tel/görünürlük/LOD düşürmeden; tutmazsa kalan süreyi sayaçlarla göster, PASS yazma.
Kök ≤0,3 mm, yele boyna girmez, RT görüntüsü değişmez, bellek ≤6 GB. Bekçi + IPC audit PASS, `/Zs`. Shader `.spv` iki yere.
Commit yok, tek TESLIM, sonra DUR.

### HIZ-3 · Tam kürk: kalan işlemci yükü (CODEX, BÖL-1'den ÖNCE)

**21:33 derlemesinde canlı ölçüm (aynı dörtnal, tam kürk):** 3,1 kare/s (0,63'ten). HIZ-2'nin öteki kapıları geçti: RT erteleme,
şekil fallback 0, kök ≤0,0004 mm, tarama korunuyor, bellek 4,45 GB. **Tel sayısı darboğaz DEĞİL:** kısa tüy çocuğu 39 → 3
iken hız aynı (3,0 → 2,8); yoğunluk/LOD düşürmek YASAK ve işe yaramıyor. Her şey gizliyken bile 4,1 kare/s.

| Kalem (ms/kare, kare 327 ms) | Ölçülen | Sebep |
|---|---:|---|
| `sim.hair.constraints` | 127 | 60 Hz sabit adım; 0,33 s'lik karede ~19 adım, ~6,7 ms/adım |
| `render.hair.raster_gpu_pack` | 76 | dört grubun her biri bütün 95 bin deri köşesini + sabit verileri + `bindKey`'i her kare yeniden yazıyor (24 MB) |
| `render.hair.raster_gpu_dispatch` | 28 | aynı 24 MB'ın kopyası + üretim (düzenekte 7,4) |
| `loop.viewport_render` | 27–33 | kürk gizliyken de aynı: ayrı bak |
| `hair.surface.mesh_pose` | 10 | tek iş parçacıklı deri |

Adım yükü yüzünden kare süresi ≈ sabit yük / (1 − 60 × adım süresi); adım 6,7 ms iken payda 0,6. İki taraf da inmeli.

1. **Fizik adımı ≤2 ms:** her kılavuz için adım başına genişletilmiş kutu ile kapsül ön eleme (24 kapsül × 16 nokta × 5 tur yerine
   yalnız yakınlar), `std::function` ve karede tahsis yok, bütün gruplar paralel. Eleme muhafazakâr olsun: sonuç bit eşit.
   Görünmeyen grup simüle edilmesin; görünür olunca `rebase` ile hız sıçraması olmadan devam etsin.
2. **Paket ≤5 ms:** deri köşeleri gruplar arasında BİR kez; dinlenme, CDF, KD, köşe indeksi yalnız bind değişince yüklensin;
   kare başına yalnız poz/normal + kılavuz noktaları. `bindKey` her kare kurulup karşılaştırılmasın: `HairSurfaceFrame`'in bind
   değişim bilgisi sürüm numarası versin. RT ABI'si değişmesin.
3. **Kopya:** `HairRasterGpuVulkan.h`'de girdiler aygıt belleğinde kalır (Claude düzeltmesi, 101 → 7,4 ms); geri alma.
4. **`viewport_render`:** kürk gizli 33 ms, HIZ-1 kürksüz sahnede bütün kare 25 ms. Farkı sayaçla ayır, ucuzsa düzelt.
5. **`mesh_pose` paralel** ve bit eşit.
6. **Gök rengi (küçük, bak):** Material'den ilk render'da gök yeşilimsi-gri, aynı sahnenin taze açılışında mavi
   (at/zemin aynı). Atmosfer verisi ilk render'a eksik mi gidiyor?

Kabul: tam kürk dörtnal ≥30 kare/s hedef; tutmazsa sayaç tablosuyla yaz, PASS yazma. Görüntü, kök, yele teması aynı.
Bekçi + audit PASS, `/Zs`, tek TESLIM, commit yok, DUR.

### BÖL-1 · RtIpc ve RtPython alanlara ayrılır (CODEX, SAÇ-1 kabulünden sonra, FIRÇA-1'den ÖNCE)

Anatomi işi değil, ama bundan sonraki her paket bu iki dosyaya dokunuyor.

1. `RtIpc.cpp` (9.555 satır, 515 `method ==` dalı): `terrain` 48, `viewport` 40, `fluid` 33, `render` 31, `scene` 30, `world` 28, `camera` 21, `anim` 21, `hair` 15 dalları alan başına `RtIpc<Alan>.cpp`'ye. Kalıp hazır: `dispatchControlIpc`. Hedef ≤3.500 satır.
2. `RtPython.cpp` (8.669): aynı alanlar `RtPython<Alan>.cpp`'ye. Hedef ≤3.500 satır.
3. **Saf taşıma:** davranış, ad, hata metni, dal sırası değişmez; ortak yardımcı tek yerde, kopya yok. İki ön ek aynı dalı paylaşıyorsa önce onu yaz.
4. Kanıt: üretilen `RtIpcMethodDescriptors.cpp` önce/sonra bayt eşit; IPC metot kümesi ve Python ad kümesi eşit; `/Zs` Studio + Player; yeni .cpp'ler iki vcxproj'da doğru hedefte.
5. Bitince `check_file_growth.py --lower`. Tek derleme, tek commit; başka iş karıştırma.

### BÖL-2 · `scene_data.h` gövdeleri .cpp'ye iner (CODEX, BÖL-1 ve FIRÇA-1 kabulünden sonra)

Ölçüm (2026-12-30): 11.095 satır; `struct SceneData` içinde ~227 fonksiyon gövdesi ~8.900 satır tutuyor. 196 .cpp doğrudan içeriyor, 1 Ekim'den beri 33 commit'te değişti: her değişiklik hepsini yeniden derletiyor. En büyükleri: `syncSimulationRenderVolumes` 1.262, `updateSimulationTimeline` 445, `computeSimConfigSignature` 394, `ensureRigidBodySystem` 303 satır.

1. **Yalnız gövdeler taşınır.** Üye değişken adı, türü, sırası, varsayılanı ve iç struct'lar AYNEN kalır; `sizeof(SceneData)` önce/sonra eşit (tek dosyalık denetim). Başlıkta bildirim kalır.
2. Hedef `source/src/Scene/SceneData<Alan>.cpp`, her biri ≤2.000 satır: RenderVolumes (sis/yüzey/hacim), Timeline (zaman çizgisi, kare önbelleği, disk pişirme), RigidBodies (gövde, kırılma), Coupling (akışkan bağı, erime, SDF), Particles (bağ, ön ayar), Signatures (imza/hash), Lifecycle (`clear`, silme, sıkıştırma). Ad listesini ve hedefini önce nota yaz.
3. Şablonlar, 3 satırı geçmeyen okuyucular ve ölçülmüş sıcak iç döngü çağrıları başlıkta kalabilir. LTCG kapalı: parçacık ya da köşe başına çağrılan küçük fonksiyonu .cpp'ye alma.
4. **Tuzaklar:** gövdedeki `static` yerel değişken tek kopya kalmalı; varsayılan argüman yalnız bildirimde; `#ifdef RT_PLAYER` dalları iki hedefte aynı sonuç verir; başlıktan include silmek AYRI adım, bu pakette yalnız artık kullanılmadığı `/Zs` ile kanıtlanan silinir.
5. Hedef: başlık ≤2.500 satır. Yeni .cpp'ler Studio ve Player vcxproj'da. Studio + Player `/Zs`, içeren bütün TU'lar bir kez (paralel, parçalara bölünmüş). `check_file_growth.py --lower`.
6. Bir kez uzun TAM derleme ister; kullanıcıya baştan söyle, başka işle aynı partiye koyma. Derleme sonrası canlı: sıvı, gaz, rigid, kırılma ve disk önbelleği için mevcut kısa IPC testleri; önce/sonra kare süresi (gerileme ≤%3).
7. **Sinsi:** eski .obj. Link geçse de davranış tuhafsa `check_stale_objects.py` koş.

Sonraki adaylar (tarifsiz): `scene_ui.cpp` → `VulkanBackend.cpp` (parça parça, her parçada canlı test) → `Renderer.cpp`. `globals.h` acil değil.

### FIRÇA-1 · Saç fırçaları script'e açılır (CODEX, SAÇ-1 kabulünden sonra)

1. `HairPaintMode` 14 kip taşır (ADD, REMOVE, CUT, COMB, LENGTH, DENSITY, CLUMP, PUFF, WAVE, FRIZZ, SMOOTH, PINCH, SPREAD, BRAID), hepsi yalnız `HairUI`'de. Fırça mantığını panelden çekirdeğe taşı, tek yöntem aç: `hair.stroke` (groom, kip, dünya noktaları, yarıçap, şiddet, yumuşaklık, kip ayarları); panel aynı çekirdeği çağırır, ikinci kopya yok. Örnek: `sculpt.stroke`. Bir vuruş = bir geri alma.
2. `clumpiness/curl/wave/frizz/roughness` zaten `hair.update`'te açık; yelede yalnız clumpiness ve az frizz kullanılmış, dalga ve kıvrım 0. SAÇ-1 yelesini bunlarla ve fırçalarla son kez şekillendir, önce/sonra görüntüsü ver.
3. Test: boş sahnede her kip bir vuruş, ölçülen etki + geri alma; beş dokunuş (çekirdek, IPC, Python, yetki, tarif) tam.

### G-3 · Damar + iki render kusuru (CODEX, sıra 3)

Tanım §6 madde 2'dedir; bağlayıcıdır: **gerçek kabarıklık**, renk/çizgi/normal hilesi yok.

1. **Yollar:** yalnız deride görünen büyük damarlar: yüz damarı, şah damarı (boyun oluğu), ön kol iç-ön yüzü (sefalik), dirsek arkasından karın yanına giden dış göğüs damarı, arka bacak iç yüzü (safen). Dallanan, hafif kıvrımlı; en çok ~12 ana yol. Çap ve yükseklik kaynaktan; kaynak adı `anatomy/horse.json` kaydına.
2. **Ağ:** yol boyunca yerel sıklaştırma, T-kavşağı ve dikiş yok, UV ve deri ağırlığı kanonik üretimden. Sinematik deri ≤260 bin üçgen; `horse.rtanat` <95 MB (GitHub sınırı 100 MB).
3. **Davranış:** `vein` tek sayı 0–1: dinlenmede az, eforla artar; mevcut efor kanalına bağlı ek şekil. Yeni ayar `rtapi`, IPC, Python, tarif ve panelde birlikte (`rig.anatomy.*` içine alan; yeni metot değil). Damar kasla birlikte kayar.
4. **Oyun atı:** aynı kabarıklıktan pişmiş normal; oyun ağı değişmez.
5. **Kürk:** kökler yeni yüzeyde kalır (≤0,3 mm). Damar kısa tüyün ALTINDAN okunmalı; tüylü ve tüysüz aynı açıyı ver. Tüyle okunmuyorsa yüksekliği şişirme, yaz ve dur.
6. **Render kusurları:** (a) üç görüntüde ve boş zeminde tek pikselli beyaz noktalar var; kaynağını ölç (hangi sekme/ışık), kaynakta düzelt, görüntüye filtre yok. (b) gölge neredeyse siyah; dörtnalda ön bacakta sert siyah bant bırakıyor. Önce bunun öteki bacağın gölgesi olduğunu doğrula, sonra gökyüzü dolgusunu doğal düzeye getir.
7. Oynatma ≥30 kare/sn kalmalı (bugün 42). `rt_cinematic_character_ipc.py` ve `rt_sin1c_project_lifecycle.py` yeşil.

Teslim: yandan, dörtnal ve baş görüntüsü + ön kol ve arka bacak içi yakın planı, tüylü/tüysüz; `/Zs`; tek derleme listesi. Shader değişirse SPV iki yerde. Commit yok.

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

0. **Testleri teslim eden ajan koşturur (kullanıcı, 2026-12-30):** teslimde her testin tek satır sonucu + süresi + tek yan görüntü yolu bulunur. Claude testi yinelemez.
1. Antigravity `TESLIM: AN-x` yazar.
2. Sonnet farkı ve testleri okur, en çok 15 satır yazar: kapsam dışı dosya, gevşetilen eşik, kaynak alanı,
   test sayıları. Karar vermez.
3. Claude bu özete, iki görüntüye ve en şüpheli tek yere bakar; `KABUL` ya da en çok üç maddelik düzeltme yazar.
4. Aynı paket iki kez dönerse Antigravity durur, Claude tarifi değiştirir.
