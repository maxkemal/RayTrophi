# Fauna Creator Studio: ana plan

> **Durum:** AKTİF — 2026-12-26, sürüm 2. Kullanıcının taslağı mevcut koda göre güncellendi. Ürün hedefi ve iş sırası burada; paket ayrıntısı, bütçe ve sözleşme [CREATURE_STUDIO_PLAN.md](CREATURE_STUDIO_PLAN.md)'de. Çelişirse sıra için bu dosya, teknik sınır için o dosya geçerli. F1–F7 yazılmadı.

## 1. Hedef

Kullanıcı ya da ajan bir canlı tasarlar, hareketini dener, tür olarak kaydeder ve sahnede yaşatır. **İlk ölçüt gerçekçilik:** yakın planda inandırıcı tek bir kurt, on orta karar türden önce gelir.

**Kapsam genişledi (kullanıcı kararı, 2026-12-27):** kas ve yağ simülasyonu, derinin kayması ve sallanması, yüz mimikleri artık HEDEF. Aynı çekirdek sonra insan üreticisini (Human Creator) taşıyacak; bkz. §11.

Kapsam dışı: organ simülasyonu, evrimsel genetik, kasın hareketi üretmesi (kas kuvvetiyle yürüme denetimi), yavru ve üreme (C5 kararı bekliyor).

## 2. Taslaktan ne değişti

| Taslak | Karar | Neden |
|---|---|---|
| F0 envanter, onay kapısı | Yerine §3 tablosu | Sistem yazıldı ve büyük kısmı canlı; yeniden envanter iş üretmez |
| Altı yeni veri tipi | Yeni tip yok; §4 eşlemesi | Tarif ve tür JSON'u aynı bilgiyi tutuyor; ikinci sahip panelin yalan söylemesine yol açar |
| Önce GLB şablonu | Prosedürel ana yol | 26 Aralık kullanıcı kararı. Eldeki kurt ve geyik GLB'leri üçüncü taraf, dağıtılamaz; yalnız ölçüt olur |
| On sol sekme, beş laboratuvar | Tek pencere, üç çalışma kipi (§6) | Boş sekme yapılmaz; sekme, arkasındaki yetenekle birlikte gelir |
| Gerçekçilik F3–F4'e dağılmış | F1–F3'ün tamamı | Görünmeyen altyapı hedefi geciktirir |
| Geriye uyumlu geçiş | Kayıtlı proje açılır; eski kod yolu yaşatılmaz | CLAUDE.md §5 |
| 10.000 birey testi | Ölçek testi F7'de, tek tek ve nüfus olarak ayrı | Yakındaki çizim bütçesi çok daha küçük |
| Beş ek belge | Yok | Pano, kontrol listesi ve bu iki plan yeter |

## 3. Bugün ne var

| Alan | Durum | Eksik |
|---|---|---|
| Üretim | Altı aile: eklembacaklı, balık, dört ayaklı, kuş, kurbağa, sürüngen. Tarif + tohum → deri, UV, iskelet, klip, üç kademe | Gerçekçi anatomi |
| Panel | "Create creature": sürgü, altı tohum, karışım, geri al, projeye ekle, sahne karakteri, GLB | Büyük önizleme, bölgeye tıklama, hareket ölçümü |
| API | `fauna.author.*`, `fauna.species_set`, `fauna.reload` | Karar açıklama, uyaran deneyi |
| Yaşam | Dört çekirdek, uyarı, ses, habitat etiketi, kayıt | Bölge kuralının yüzü, sincap tırmanışı |
| Yüzey | Kabuk tüyü, saç kartı, sculpt ve boya araçları | Üretilen canlıya sculpt/boya bağı (S1, S2) |

**Gerçekçiliği tutan şey (kodda görüldü):** sekiz dört ayaklı ön ayarı **aynı iskeleti** ve 12 parametreyi paylaşıyor. Bacak yalnız üst, alt ve patiden oluşuyor: kürek kemiği yok, arka bacakta topuk (hock) ve ayak tarağı ayrı parça değil. Toynak, pati ve tavşan ayağı aynı kuruluyor. Yüzde göz kapağı, burun ve ağız biçimi parametresi yok. Doku ne kadar iyi olursa olsun bu gövde kurt gibi durmaz ve yürümez.

## 4. Veri eşlemesi

| Taslaktaki ad | Bizdeki yeri |
|---|---|
| BodyPlan | Aile (`Family`) ve iskelet şablonu |
| Species | Tür JSON'u: ölçü, davranış, habitat, ses, `model.recipe` |
| Phenotype | Tarif + tohum, sürüde birey varyasyonu |
| CreatureAsset | Pişmiş model ve disk önbelleği |
| RuntimeState | Dört dünya çekirdeğinin kaydı |
| Population | Tür yoğunluğu ve bölge kuralı |

**Elle düzeltme kaybolmaz:** sculpt ve boya, tarifin yanında düzeltme katmanıdır (CREATURE_STUDIO_PLAN §2.2). Eşleşmeyen bölge atılmaz, adıyla bildirilir. Kilitli parametreyi tohum ve ön ayar değiştirmez.

**Yeniden üretim:** renk değişince yalnız doku, oran değişince iskelet, deri, klip ve ölçüm yenilenir. Eski arka plan işi yeni sonucu ezmez.

## 5. Gerçekçilik ölçütü

Sayı tek başına yetmez, göz de tek başına yetmez. Her dört ayaklı şu dört kapıdan geçer:

1. **Ölçü:** omuz yüksekliği, gövde boyu, bacak bölüm oranları, baş boyu; kaynaklı tablodan (`creature_reference.json`) en çok %5 sapma. Kaynağı olmayan ölçü tahmin edilmez.
2. **Siluet:** yan, ön ve üstten tek renk görüntü. Etiketsiz bakınca tür tanınır; kullanıcı onaylar.
3. **Biçim bozulması:** eklem 90° bükülünce hacim kaybı ≤ %15, kendine geçme yok.
4. **Hareket:** basan ayak ≤ 5 mm kayar. Adım sırası ve basma oranı türün yürüyüş, tırıs ve koşu kaynağıyla uyuşur.

Referans fotoğraf ve üçüncü taraf model yalnız karşılaştırma içindir; repoya ve pakete girmez.

## 6. Ekran

Vegetation Studio'nun düzeni: solda aşamalar, ortada büyük önizleme, sağda seçili bölgenin sürgüleri. Ayrı pencere; Living World paneli yalnız sahnedeki yaşamı yönetir.

- **Biçim:** oran, baş, bacak ve ayak, kulak, boynuz, kuyruk. Gövdeye tıklayınca o bölge açılır. İskelet ve ölçü bindirmesi.
- **Yüzey:** kürk, desen, göz, burun; sculpt ve boyaya geçiş.
- **Hareket:** klip, hız sürgüsü, düz ve eğimli zemin, ayak kayması göstergesi.
- **Davranış (F6 ile gelir):** ses, tehdit, besin ver; seçilen eylemin nedenini gör.

Sürgüde hızlı taslak, bırakınca tam üretim. Her düğmenin karşılığı IPC'de de vardır; panel kendine ait durum tutmaz.

## 7. İş sırası

Bir faz kapanmadan sonrakinin çekirdek işine başlanmaz. Her faz tek derlemede toplanır.

| Faz | İş | Kabul |
|---|---|---|
| **F1 · Kurt anatomisi** (ilk iki taslak 26 Aralık'ta reddedildi, geri alındı; yeni yol §11) | Kürek kemiği; ön bacakta üst kol, ön kol, bilek, el tarağı, parmak; arka bacakta uyluk, baldır, topuk, ayak tarağı, parmak. Kas hacimleri omuz, but ve göğüste ayrı. Dört parmaklı pati, tırnak. Baş: alın kırığı, elmacık, çene, burun, göz kapağı, dudak çizgisi. Göğüs derinliği ve bel çekikliği ayrı parametre | §5.1–5.3, kurtta. Kullanıcı yan yana görüntüde onaylar |
| **F2 · Kurt hareketi** | Yeni bacakla yürüyüş, tırıs, koşu, dönüş, duruş; omurga ve kürek hareketi, baş dengesi, kuyruk gecikmesi. Hıza göre geçiş | §5.4. Düz ve 15° eğimde ölçülür |
| **F3 · Kurt yüzeyi** | Kürk yön haritası ve bölgesel boy, alt ve üst kürk rengi, ıslak burun ve göz. Kabuk tüyünün GPU ölçümü ve ucuzlatılması (C6), yele ve kuyrukta saç kartı | Yakın plan onayı. Yakındaki dört hayvanda tüy ≤ 1 ms |
| **F4 · Çalışma alanı** | §6'daki Biçim, Yüzey, Hareket. S1 düzenlenebilir mesh köprüsü, S2 düzeltme katmanı, parametre kilidi | Aynı tarif yeniden üretilince sculpt sapması ≤ 0,5 mm, boya piksel aynı. IPC ile panel aynı sonuç |
| **F5 · Vücut planları** | Aynı kalite kapısıyla kedigil, toynaklı (geyik, keçi), ayı, tavşan, domuz. Ayak tipi: pati, toynak, tabanına basan | Her plan §5'in dört kapısından geçer; kurt çıktısı değişmez |
| **F6 · Davranış denemesi** | `fauna` altında uyaran ver, adım at, kararı açıkla. Görüş engeli, ses, kısa hafıza. Mevcut karar kodu genişler, yenisi yazılmaz | Aynı tohum ve olaylar aynı kararı verir. Duvar arkasındaki tehdit görülmez |
| **F7 · Habitat ve nüfus** | X8'i tamamla: kural yaşayan bireye de uygulansın, kuşun yeni evi kurala baksın, API ve panel. Biyom dosyasındaki tür listeleri çalışsın. Gerçek ağaç gövdesiyle sincap tırmanışı | Bölge dışında birey 0. 10, 100, 1000 bireyde CPU, GPU ve bellek ölçülür |
| **F8 · Kuş ve diğerleri** | Kuş, sürüngen, balık ailelerini aynı kalite kapısından geçir. İnsan aynı çekirdekle, §11 | Aile başına bir tür kullanıcı onaylı |

**Paralel yürüyebilir:** F7'nin X8 ve biyom maddeleri F1–F3 ile dosya paylaşmaz. F3'ün tüy ölçümü F1'i beklemez.

**Vazgeçme noktası:** F1 iki turda siluet onayı alamazsa durulur ve şablon yolu yeniden konuşulur: yalnız kendimizin yaptığı ya da dağıtım hakkı açık bir temel mesh, aynı iskelet ve aynı tarif parametreleriyle. Bu ancak kullanıcı kararıyla açılır.

## 8. Sınırlar

- **Bütçe:** dört ayaklı ≤ 16.000 / 5.000 / 1.500 üçgen, poz ≤ 8.000.000 bayt/model. F1 eklem sayısını artırır; ilk iş yeni iskeletin poz boyutunu hesaplamaktır. Sığmazsa klip örnekleme sıklığı düşer, sınır sessizce büyütülmez.
- **Sürü ve sahne karakteri ayrı yoldur.** Sürü pişmiş poz oynatır, birey başına tam IK beklenmez; eğimde gövde yönü ve basit ayak düzeltmesi vardır. Tam IK sahne karakterindedir.
- **Tarif sürümü:** F1 aynı tarife farklı gövde verir. Aile sürümü artar, önbellek yenilenir, kayıtlı tür açılır; görünüş değişikliği notta yazılır.
- Yeni çizim yolu, yeni sculpt ya da boya sistemi, yeni saç sistemi yazılmaz. Vulkan birincildir.

## 9. Çalışma kuralı (bugünkü derslerden)

- **"Test geçti" yetmez.** Teslimde oyundaki çağrı yeri ve canlı ölçüm yazılır. Bugün ördek 280 m ışınlanıyordu ve testler yeşildi.
- Yeni hareket ya da davranış testinde adım başına en büyük yer değişimi ölçülür.
- Testteki "önce" süresi canlı ölçümle uyuşmuyorsa durulur; yanlış yer hızlandırılıyordur.
- Zemin testi düz ve eğimli arazide, gerçek arazi yüksekliğiyle yapılır.
- Görüntü her turda kullanıcıya gösterilir; ajan gerçekçiliği kendi onaylamaz.
- Yazıldı, derlendi, canlı denendi, kullanıcı onayladı: dört ayrı durumdur.

## 10. İlk görev (F1, tek ajan)

1. `creature_reference.json`'a kurdun bacak bölüm oranlarını, gövde boyunu ve baş ölçülerini kaynağıyla ekle. Bulunmayan ölçü `null` kalır.
2. Yeni iskeletin eklem sayısını ve poz baytını hesapla, panoya yaz.
3. `QuadrupedFamily.cpp`'de bacağı ve kürek kemiğini kur, sonra kas hacimleri, pati ve baş. Diğer yedi ön ayar bu turda eski görünüşünü korur.
4. `quality_sheet.py` ile önce/sonra: yan, ön, üst siluet, bükülmüş eklem ve yürüyüş kareleri. Görüntüler scratchpad'e.
5. Dur ve kullanıcı onayını bekle; F2'ye geçme.

## 11. Tam karakter sistemi (kullanıcı kararı, 2026-12-27)

Hayvan ve insan için tek çekirdek. Kapsül-SDF ve ayrı borulu gövde reddedildi; önerilen gövde yolu tek parça kontrol kafesidir (kullanıcı onayı bekliyor).

| Katman | Hedef |
|---|---|
| İskelet | Veriyle tanımlı şablon, eklem sınırları, FK/IK; ayak, el, omurga ve bakış hedefleri |
| Kas | Başlangıç ve bitiş noktası, lif yönü, hacmini koruyan kısalma |
| Yağ ve deri | Kasın üstünde kayan, gecikmeyle sallanan katman |
| Yüz | Çene, göz, göz kapağı, dudak kemikleri + ifade şekilleri |
| Yüzey | Sabit köşe düzenli kafes; şekil düzeltmeleri aynı köşe numaralarına yazılır |

**İki kalite:** Studio'da tam doku simülasyonu çalışır, sonucu yardımcı kemiklere ve şekil düzeltmelerine pişer. Oyunda pişmiş sonuç ile yakın karakterde ucuz yay hareketi oynar. Sürü simülasyon koşturmaz.

**Kodda bugünkü boşluk (kaynak araması, 2026-12-27):** ifade/düzeltme şekli desteği yok (`UfbxReader.cpp` blend shape'i reddeder), yay kemiği yok, `skinning.comp` yalnız dört ağırlıklı doğrusal karışım yapar. Raster, RT ve Player yolları aynı şekli göstermek zorunda.

| Adım | İş | Kapı |
|---|---|---|
| T1 | Ortak iskelet + kurt FK/IK ve yürüyüşü | Çubuk iskelet onayı |
| T2 | Kurt kafesi, ağırlıklar | Gri siluet onayı |
| T3 | Motora şekil düzeltmesi kanalı (raster, RT, Player) | Üç yolda aynı görüntü |
| T4 | Kas, yağ, deri simülasyonu ve pişirme | Uç pozlar, hacim, kendine geçme |
| T5 | Oyunda yay hareketi; kurt yüzü | Süre ölçümü, görsel onay |
| T6 | İnsan: gövde, el, yüz; sonra saç ve giysi | Her biri ayrı onay |
