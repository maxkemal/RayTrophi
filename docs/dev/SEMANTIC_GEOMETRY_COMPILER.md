# Semantik Geometri Derleyicisi: inceleme ve plan

> **Durum:** AKTİF — 2026-12-22: F0 geçti (§13), F1 ikinci derlemeyle canlı, MG1–MG13 geçti (§14, §16). İki token ölçümü (§15, §17): motorda dil %17 ucuz, sandalyede %6 pahalı (fark koşu dağılımı içinde). F1 kapısı **yalnız özellik ağırlıklı parçalarda** geçildi. Konik boru ve yay yazıldı (§18), derleme ve sandalye ölçümü bekliyor.

Amaç: ajan geometrik niyeti kısa bir metinle tarif eder, motor mesh'i üretir. İnceleme salt
okunurdu. "Doğrulandı" yazan satırlar kaynakta ikinci kez kontrol edildi, diğerleri tek
taramanın sonucudur ve üstüne kod yazılmadan önce kontrol edilmelidir.

## 1. Karar özeti

1. **Yapılmalı, ama önerilenden küçük.** İlk sürüm: bir metin formatı, bir operatör tablosu,
   iki geometri çekirdeği (kesin mesh ve SDF), beş IPC metodu.
2. **Kaynak metin modelin kendisidir.** Ayrı bir Feature DAG yapısı saklanmaz. Graf metinden
   çıkarılır, ara sonuçlar içerik hash'iyle önbelleklenir.
3. **Constraint çözücü yok.** İlişkiler tek yönlü yerleştirmedir ve sırayla hesaplanır.
4. **Referanslar topolojiden değil operatörden gelir.** `body.top` bir yüz araması değil,
   silindirin parametrelerinden hesaplanan bir çerçevedir.
5. **Yeni bağımlılık adayı yalnız Manifold** (Apache-2.0). Open CASCADE önerilmiyor.
6. **Devam kararı ölçüme bağlı.** F1 sonunda bugünkü yöntemlere göre belirgin token kazancı
   yoksa proje durur.

## 2. Kodda bugün ne var

| Yetenek | Yer | Kullanım |
|---|---|---|
| Profil süpürme: paralel taşınan çerçeve, noktada yarıçap ve burulma, kapak, UV | `MeshEdit/ProfileSweep.h` (doğrulandı) | Doğrudan |
| Döndürme ve loft | `MeshEdit/ProfileRevolve.h`, `ProfileLoft.h` (doğrulandı) | Doğrudan |
| Dar bant SDF ve marching cubes, kaynaklı çıktı, malzeme aktarımı | `RemeshNode::compute`, `src/Utils/MeshModifiers.cpp:2668` (doğrulandı) | Ayıklanacak, düğümün içinde gömülü |
| OpenVDB: `VolumeToMesh.h`, `Composite.h`, `LevelSetFilter.h` | vcpkg'de kurulu (doğrulandı), motor bu amaçla çağırmıyor | Doğrudan |
| Mesh'i sahneye tek geri alma adımıyla ekleme | `AddBlueprintContent`, `src/Api/RtApiBlueprint.cpp:114` (doğrulandı) | Uyarlanacak: `CompiledDocument` alıyor |
| UV açma | `uv.unwrap`, xatlas | Doğrudan |
| Gürültü | `CurlNoise.h` | Doğrudan |
| LOD sadeleştirme | `Viewport/ScatterLodSimplifier.h` | Uyarlanacak |
| Metot keşfi | `agent.discover` ve üretilen tanım tablosu | Doğrudan |
| Bitki üreticileri | `Vegetation::build(const Recipe&)` | Bütün olarak uyarlanacak |
| İskelet ve ağırlık | `rig.add_bone`, bind ve envelope | Uyarlanacak. Üretilmiş mesh'i kabul ettiği doğrulanmadı |

**Eksik olanlar**

- Mesh boolean. `boolean.sdf` kayıtta `Planned` (`MeshTool.cpp:139`, doğrulandı).
  `AGENT_MESH_MODELING_COOKBOOK.md` onu çalışıyormuş gibi tarif ediyor. O tarif yanlış.
- Boyutları eksen eksen verilebilen primitive'ler. Bugünkü tek `size` alıyor.
- Yüz grubu veya bölge kimliği. Malzeme kimliği köşe başına `uint16`.
- Kapalılık, kendini kesme ve et kalınlığı kontrolleri. Bugünkü doğrulama NaN, indeks ve
  sıfır alanlı üçgene bakıyor.
- Ajan için ucuz görüntü. `viewport.get_screenshot` base64'ü JSON içinde döndürüyor (doğrulandı).

**Neden mevcut geometri node grafı üstüne kurulmuyor:** `SceneUI::evaluateGeometryGraph` UI
katmanında yaşıyor, hazır bir taban mesh istiyor ve tek nesneye bağlı. Node'ların alttaki
fonksiyonları kullanılabilir. Grafın kendisi bu işin taşıyıcısı olmaya uygun değil.

## 3. Bitki üreticileri hakkındaki varsayım

"Dal üreticisinin altındaki tüp algoritması boru, boynuz ve uzuv için de kullanılır" fikri
doğru, ama o algoritma bitki kodunda değil:

- `WoodMesher::limb()` özel, anonim ad alanında ve `Recipe`, ağaç profili, kabuk gürültüsü ile
  kök boynuna bağlı. Ayırmak yeniden yazmak demek.
- Gövde-dal birleşimi gerçek kaynak değil, gövdeye oturtulan ayrı bir kabuk. Çatallar iç içe
  geçiyor. Ağaçta göze batmaz, yaratık omzunda batar.
- Aynı işin genel hali `ProfileSweep`'te hazır.

Bitki tarafından alınacak iki şey var. Birincisi üreticinin bütünü: `gen tree species=...`
tek satırlık bir operatör olur. İkincisi desen: kendini tarif eden alan tablosu, bağımsız
rastgele akışlar, sabit uzuv kimlikleri, iptal edilebilir üretim. **Bitki koduna dokunulmaz.**
Orada şu an Codex çalışıyor.

Yol, nehir ve arazi mesh'leri kendi alan verisini istiyor, ilk sürümde kullanılmaz. Saç ve
scatter örnekleyicileri eski `Triangle` facade'ına bağlı ya da tel üretiyor.

## 4. Önerinin zayıf noktaları

| Konu | Sorun | Öneri |
|---|---|---|
| `fillet r=5` | Boolean sonrası keyfi kenarda sağlam fillet zor bir problem. Bu depoda bevel üretim kalitesine ulaşamadığı için arayüzden çıkarılmıştı (`MESH_KERNEL_LIBRARY_EVALUATION.md`) | Yuvarlatma 2B profilde ve primitive'de yapılır. Birleşim yerinde SDF `blend` kullanılır. Genel kenar fillet'i söz verilmez |
| `finish style=industrial quality=high` | Belirsiz. Ajan ne aldığını bilmez, bakıp düzeltir ve token harcar | Yalnız ölçülebilir işler: normal, UV, malzeme bölgesi, üçgen bütçesi |
| `creature`, `head type=reptile` | Bu geometri dili değil, içerik kütüphanesi. Her tür ayrı emek ister ve sonuçlar birbirine benzer | `limb` ve `blend` ile iskelet tabanlı hacim. Anatomi ajanın bilgisidir |
| `manufacturing` profili | Mesh çekirdeği üretim hassasiyeti vermez | Kapsam dışı |
| 20 ilişki operatörü | Çoğu aynı işin eş anlamlısı | `at`, `on`, `around`, `between`, `mirror`, `pattern` |
| Kendini kesme, et kalınlığı | Pahalı kontroller | Yalnız `inspect` ile istenince |
| 40 hazır operatör (gear, hinge, stair...) | Bakım yükü tek geliştiriciye biner | Dilin içinde `def` ile yazılan kütüphane, C++ değil |

En büyük teknik risk **iki çekirdeğin sınırı**. Kesin mesh keskin kenarı korur ama yumuşak
birleşemez. SDF yumuşak birleşir ama keskin kenarı voxel boyutunda bozar. Kural: her parça tek
çekirdekte üretilir. `blend` girdilerini SDF'ye çevirir, sonucu tekrar mesh'tir. Dönüşüm
raporda görünür.

## 5. Mimari seçenekleri

| Seçenek | Artı | Eksi |
|---|---|---|
| A. Mevcut IPC'yi JSON batch ile kullanmak | Az kod | JSON'un token yükü, ilişki ve parametre yok |
| B. Yalnız Python: ajan köşe üretir, `scene.create_mesh` ile yollar | Bugün çalışıyor, sınırsız ifade gücü | Geometriyi ajan hesaplar, değişiklikte her şey yeniden |
| C. Python kurucu kütüphanesi | Ajan Python'ı zaten biliyor, döngü bedava | IPC'den kod çalıştırma yetkisi ister, parametreyi sonradan değiştirmek zor |
| **D. Satır tabanlı küçük dil** | Kısa, saklanabilir, satır satır yamalanabilir, güvenli | Yeni sözdizimi, ajan bir kez öğrenmeli |
| E. Open CASCADE üstünde B-Rep | Gerçek fillet ve hassasiyet | LGPL-2.1, büyük bağımlılık, organik modele katkısı yok |

**Öneri D.** B elenmiyor, **ölçüt** olarak kullanılıyor: yeni dil B'yi yenemiyorsa gereksizdir.

## 6. Dil

> Uygulanan dil §14'te ve `model.help` çıktısındadır. Aşağısı ilk taslak; `pattern=`, `foot.bottom` ve `mat ad:` biçimleri değişti.

Kurallar bir paragrafa sığmalı: satır `ad = operatör parametreler` biçimindedir. Değerler ifade
olabilir. Bir parça `ad.çapa` ile anılır. `-` ile başlayan satır üstteki parçadan keser. `let`
değişken, `def` yeniden kullanılabilir parça tanımlar. Aynı adı tekrar tanımlamak hatadır.

```
model motor mm
let R=90 L=240
body  = cyl r=R h=L axis=z round=3
fins  = box 4,18,L*0.8 round=1 at=body.side pattern=ring(32)
front = cyl r=R+4 h=14 round=4 on=body.top
shaft = cyl r=12.5 h=60 on=front.top
foot  = box 60,20,50 round=4 at=body.side(-90) pattern=line(2,150)
- hole d=12 through=foot.bottom
mat steel: shaft
mat paint: *
```

```
model beast m seed=7
spine = curve 0,1,0  .6,1.15,0  1.4,1.1,0  2.1,1.3,0
torso = limb spine r=.2,.38,.33,.16
leg   = limb hip,knee,foot r=.17,.09,.06 at=torso(.25,.8) mirror=z
tail  = limb torso.start -.8,.9,0 -1.6,.5,0 r=.16,.07,.01
skin  = blend torso,leg,tail k=.08
```

Örnekler hedefi gösterir, sözleşme değildir. Ayrıntılar F1'de sabitlenir.

**Çapalar.** Her operatör kendi çapalarını analitik yayınlar (`cyl`: top, bottom, side(açı),
axis. `limb`: start, end, (t)). Üretilen her üçgen, geldiği parçanın ve bölgenin kimliğini
taşır. "En büyük yüz" ve "yakındaki kenar" gibi sorgular yoktur, çünkü model değişince
sessizce başka yere bağlanırlar. Bulunamayan çapa hatadır.

**Operatörler (ilk küme):** `box cyl sphere cone capsule`, `extrude revolve sweep loft`,
`limb`, `curve`, `cut join intersect blend`, `pattern mirror`, `noise`, `gen`.

**Hesaplama.** Her satırın anahtarı `hash(operatör sürümü, parametreler, girdi anahtarları)`.
Değişen satır ve ona bağlı olanlar yeniden üretilir. Kirli bayrağı tutulmaz, bayat sonuç
sınıfı baştan oluşmaz. Geri alma, önceki metne dönmektir.

## 7. IPC yüzeyi

Ad alanı geçici olarak `model.*`:

| Metot | İş |
|---|---|
| `model.build {source}` | Üretir ve sahneye tek adımda yazar. Hata varsa sahne değişmez |
| `model.patch {name, lines}` | Adı eşleşen satırları değiştirir, yenileri ekler |
| `model.inspect {name, part?, checks?}` | Ölçü, çapa, açıklık, kaynak metin |
| `model.view {name, views, size}` | Kamera kendiliğinden kadrajlar, birkaç açı tek görüntüde, **dosya yolu** döner |
| `model.help {topic?}` | Kısa dil özeti. Konu verilirse tek operatör |

Başarı yanıtı tek satırdır: sınırlar, parça ve üçgen sayısı, kapalı mı, uyarılar. Hata yanıtı
satır numarası, neden ve hesaplanabiliyorsa geçerli değer verir. `model.help` metni operatör
tablosundan üretilir, elle yazılmaz.

Uzun üretim ana thread'i tutmamalı. IPC çağrıları orada çalışıyor ve 30 saniyede zaman aşımına
uğruyor. Hesaplama ayrık veri üstünde işçi thread'de yapılır, yalnız sahneye yazma ana
thread'dedir.

## 8. Bağımlılıklar

| Kütüphane | Lisans | Karar |
|---|---|---|
| Manifold (vcpkg portu 3.0.0) | Apache-2.0 | F0'da denenir. Boolean ve kaynak yüz izi için |
| Clipper2 (1.5.2) | BSL-1.0 | Manifold ile gelebilir. 2B profil ofseti için uygun |
| OpenVDB | Kurulu | Yumuşak birleşim ve yüzey çıkarma için ilk aday |
| Open CASCADE (7.9.0) | LGPL-2.1 | Hayır. Gerçek CAD ihtiyacı doğarsa yeniden bakılır |
| CGAL | Bazı parçaları GPL veya ticari | Hayır |
| OpenSubdiv | — | Gerek yok, Catmull-Clark motorda var |

Binary boyutu etkisi bilinmiyor, F0'da ölçülür. Player'a girmemeli: üretilen mesh normal
varlıktır, derleyici yalnız Studio'ya bağlanır.

## 9. Dosya planı

| Dosya | İçerik |
|---|---|
| `include/ModelGen/Source.h`, `src/ModelGen/Source.cpp` | Ayrıştırıcı, ifadeler, satır yaması |
| `ModelGen/OpTable` | Operatör tablosu: parametre, varsayılan, çapa, yardım metni |
| `ModelGen/Evaluate` | Sıralama, hash önbelleği, iptal |
| `ModelGen/SolidOps` | Primitive, profil operatörleri, Manifold köprüsü |
| `ModelGen/FieldOps` | `limb`, `blend`, yüzey çıkarma |
| `ModelGen/Report` | Kontroller ve kısa yanıt |
| `Api/RtApiModelGen.h/.cpp`, `RtIpcModelGen.cpp`, `RtPythonModelGen.cpp` | API, IPC, Python |
| `RtIpcSecurity.cpp`, `ipc_descriptor_overlay.json`, `RayTrophiStudio.vcxproj` | Yetki, tarif, proje |

`ModelGen/` sahneyi, UI'yı ve Vulkan'ı tanımaz. Girdi metin, çıktı `TriangleMesh` ve rapor.
Böylece uygulama açılmadan test edilebilir. Kaynak metin nesneyle birlikte `.rtp`'ye yazılır.
Elle düzenlenen mesh'in kaynakla bağı açıkça koparılır, `model.patch` o düzenlemeyi sessizce
ezmez.

## 10. Fazlar

**F0 — Risk denemesi.** Bağımsız test programı. `ProfileSweep` çıktısı Manifold'a girer mi?
Çıktı UV dikişinde ve kapaklarda köşeleri tekrarlıyor, Manifold ise kapalı mesh ister. Konum
bazlı kaynak, ardından delik açma, ardından UV ve bölge kimliğinin geri alınması denenir.
*Geçer:* delikli braket kapalı çıkar ve her üçgenin kaynağı bilinir.
*Kalırsa:* boolean yaklaşımı baştan düşünülür, sonraki fazlara geçilmez.

**F1 — Uçtan uca dilim.** Dil, `box cyl extrude revolve sweep`, kesme, çapalar, `pattern`,
`mirror`, `model.build/inspect/view/help`. Yalnız kesin mesh çekirdeği.
*Modeller:* braket, kanatlı motor, dirsekli boru.
*Geçer:* §11'deki ölçüm B seçeneğini yener.

**F2 — Organik ve yama.** `limb`, `blend`, `noise`, `model.patch`, önbellek, `.rtp` kaydı,
işçi thread. *Modeller:* kök, tutamak, dört ayaklı, hibrit.

**F3 — Kütüphane.** `def` ile dişli, flanş, merdiven, korkuluk. `gen tree` uyarlaması. LOD,
çarpışma ve UV profilleri.

**F4 — Animasyon.** `limb` iskeletinden kemik ve ağırlık. F2 yaratığının kalitesi yeterliyse.

## 11. Ölçüm

Karşılaştırma **üç yöntemle** yapılır: düşük seviyeli `mesh.*` çağrıları, Python ile köşe
üretip `scene.create_mesh` (B), yeni dil. İkinci yöntem zorunlu: ajanlar onu zaten iyi
kullanıyor ve yalnız birincisiyle karşılaştırmak kazancı olduğundan büyük gösterir.

Aynı model tarifi temiz bağlamlı ajana verilir, her yöntem en az üç kez koşulur. Ölçülen:
toplam token (yardım, yanıt, görüntü ve düzeltme dahil), çağrı ve düzeltme sayısı, kapalılık,
ölçü hatası, tek parametre değişikliğinin token maliyeti. Görsel kaliteyi kullanıcı, yöntemi
bilmeden puanlar.

En sinsi başarısızlık: **geçerli ama yanlış model.** Rapor `valid` der, sınırlar makuldür,
kanatlar gövdenin içine gömülüdür. Bu yüzden parça başına görünürlük ve temas bilgisi raporda
yer almalı: tamamen içeride kalan ya da hiçbir şeye değmeyen parça uyarıdır.

## 12. Kararlar

1. Manifold F0 denemesi: kullanıcı onayladı, 2026-12-22. Motora bağlanması ayrı karar.
2. Hedef (kullanıcı, 2026-12-22): **hem Studio sinematik hem oyun**, en yüksek görselden mobile
   kadar. Aynı kaynak metin bütçeye göre derlenir. CAD/üretim hassasiyeti kapsam dışı.

## 13. F0 sonuçları (2026-12-22)

Bağımsız program: Manifold 3.0.0 ve Clipper2 1.5.2 statik, tek thread. Motorun gerçek
`ProfileSweep.cpp` dosyası bağlandı. Üretilen dört model boş sahnede `scene.create_mesh` ile
Studio'ya yazıldı, raster ve RT görüntüde düzgündü.

**Karar: geçti.** Boolean yaklaşımı uygulanabilir. F1 için aşağıdaki kurallar zorunlu.

| Soru | Sonuç |
|---|---|
| Süpürme çıktısı çekirdeğe girer mi? | Doğrudan hayır (`NotManifold`). `MeshGL::Merge()` sonrası evet, UV dikişi korunarak |
| Üçgenin kaynağı bilinir mi? | Evet, kaynağı bilinmeyen üçgen 0. Yan yüz ve kapaklar ayrı bölge olarak izlendi |
| UV boolean'dan sağ çıkar mı? | Evet, en büyük hata 1,9e-4 |
| Ölçü doğruluğu | Braket hacmi hesaplanan değerle aynı, altı delik doğru |
| Tekrarlanabilirlik | Tek thread'de iki koşu bayt bayt aynı. Paralel derleme denenmedi |
| Hibrit | SDF gövdeye keskin silindirik delik açıldı, sonuç kapalı |
| Boyut | Deneme programının tamamı 558 KB |

| Tolerans (120–240 mm parça) | Braket | Motor (32 kanat, 8 delik) |
|---|---|---|
| 1,5 mm | 236 üçgen, 1,0 ms | 968 üçgen, 5,6 ms |
| 0,25 mm | 358 üçgen, 1,5 ms | 1412 üçgen, 8,3 ms |
| 0,01 mm | 1588 üçgen, 8,0 ms | 4984 üçgen, 30 ms |

Yumuşak birleşimli dört ayaklı gövde (`LevelSet`): 4 cm hücrede 25,6 bin üçgen ve 0,2–0,3 sn,
2 cm hücrede 104 bin üçgen ve 1,0–1,4 sn. Anatomi kabadır, amaç birleşimi denemekti.

**F1'e giren zorunlu kurallar**

1. **Kesici her zaman taşırılır.** Boru içi, dış kabukla aynı uç düzleminde bitince bir uçta
   ince zar kaldı. Hacim doğru, mesh kapalı, `Status` temizdi: sessiz ve makul görünen hata.
   Delik iki uçtan uzatılınca kalmadı. Raporda beklenen delik sayısı (genus) denetlenmeli.
2. **Bozuk üçgen float çıktıda sayılır.** Çekirdek double çalışıyor, float'a inince boruda 78
   sıfır alanlı üçgen oluştu ve `scene.create_mesh` reddetti. `SetTolerance` 2'ye indirdi.
   Kalanı için kısa kenar birleştiren, iğne üçgeni çeviren onarım geçişi gerekti.
3. **`FlatMeshValidator.cpp:56` eşiği mutlak** (çapraz çarpım uzunluğu 1e-7). Metre biriminde
   yaklaşık 0,3 mm kenarlı sağlam üçgeni de reddeder. Sinematik detay için boyuta göreli olmalı.
4. **Süpürme kapağı merkezden yelpaze.** U profilde kapak 1300 yerine 3300 birim alan örttü,
   yani kendi üstüne bindi. İçbükey profilde Manifold'un üçgenleyicisi kullanılmalı.
5. **Süpürme köşeyi kaçırabilir.** Profil eşit aralıkla örnekleniyor. 6 köşeli L, 40 örnekte
   hacmin %0,5'ini kaybetti. Örnekler köşelere oturtulmalı.
6. **Kaba `LevelSet` tek başına güvenilmez.** 8 cm hücrede 48 üçgenlik kopuk parça çıktı,
   4 cm'de genus sayısı açıklanamadı. 3 ve 2 cm temizdi. En ince uzuv en az birkaç hücre
   kalınlığında olmalı, kopuk parçalar raporlanmalı.

**Henüz bilinmeyen:** token kazancı, paralel derlemede tekrarlanabilirlik, Android hedefi
(derleyici oraya girmeyecek), normal haritası pişirme.

**Kalite ölçeği.** Tolerans tek başına mobil profili çözmez. Mobil için küçük parçaları atma ve
yüksek çözünürlükten normal haritası pişirme de gerekir. İkisi F3'e eklenir.

## 14. F1 uygulaması (2026-12-22)

Kod: `ModelGen/` (sahneyi, arayüzü ve GPU'yu bilmez), `RtApiModelGen`, `RtIpcModelGen`,
`RtPythonModelGen`. Manifold `external/manifold` altında, değiştirilmedi; ilk derleme 3.0.0, sonra 4.0.0 (§16). Clipper2'ye
gerek kalmadı. Player derlemesine girmez.

**Dil.** Tek kaynak `model.help` (yaklaşık 2800 karakter, operatör tablosundan üretilir).
Operatörler: `box cyl sphere capsule torus extrude revolve pipe hole`. Yerleştirme: `on at move
rot axis sink`, çoğaltma: `ring grid line mirror`.

**Verilen kararlar**

- `-` satırı yalnız üstündeki parçayı, o parçanın kendi çerçevesinde ve her kopyasında keser.
  Sonraki parçaları da kesmek için `cut ad = ...` kullanılır. Bu yüzden gövdeye oturan ayağa
  açılan delik gövdede durur ve `through_holes` sayısına girmez.
- `on=` tabanı yüzeye oturtur ve biraz gömer (eğri yüzeyde kiriş payı kadar). Yüzeye tam
  değen iki parça tek katı olmayabilirdi.
- `axis=x` ve `axis=z` yatan parçalarda `side(90)` yukarıdır.
- Normaller boolean'dan önce, temiz parça üzerinde hesaplanır. Delik açmak komşu gölgelemeyi bozmaz.
- Eğri toleransı modelin boyundan gelir: önce kaba bir geçiş boyu ölçer.
- Süpürme ve yuvarlatma kodu kendimizin; motorun `ProfileSweep`'i §13'teki 4. ve 5. madde
  yüzünden kullanılmadı.
- `model.patch` F2'den öne alındı. Metinler oturum belleğindedir, **`.rtp`'ye yazılmaz** (F2).
  Yama, sahnedeki mesh'in geometri özetine uyan metinden başlar, yani geri alma izlenir.
- Elle düzenlenmiş ya da metinden üretilmemiş nesne `overwrite=true` olmadan değişmez.
- Panelde ayarlanan malzeme, metindeki değer değişmedikçe korunur. Nesneye başka malzeme
  **atanmışsa** yeniden kurulum onu metindekine döndürür (bilinen sınır).

**Ölçülen** (motor dışı, tek thread, ayrıştırma + iki geçiş + rapor):

| Model | Metin | Oyun kalitesi | Not |
|---|---|---|---|
| Braket, 6 delik | 176 karakter | 572 üçgen, 8 ms | |
| Motor, 32 kanat | 496 karakter | 3476 üçgen, 44 ms | mobil 1596, sinematik 19608 üçgen, 205 ms |
| Dirsekli boru, flanşlı | 199 karakter | 3510 üçgen, 44 ms | |

Test: `scripts/test/build_model_gen_test.bat` (motorsuz), `scripts/test/rt_model_gen_ipc.py` (canlı).

**Canlı (2026-12-22, ilk derleme):** MG1–MG12 geçti; braket 572 üçgen, 63 ms. Taşınan nesne yama
sonrası yerinde kaldı, raster ve RT aynı göründü. Kaydet/aç denenmedi.

## 15. Token ölçümü, birinci tur (2026-12-22)

Görev: kanatlı elektrik motoru (gövde, 32 kanat, 6 kör vida delikli kapak, mil, 4 delikli ayak).
İkinci adım: gövde 300, 24 kanat, vida çemberi 160. Ajanlar Sonnet, temiz bağlam. Denetleyici
sahneden dışa aktarılan mesh'i bilinen noktalarda sarım sayısıyla yokladı (108 + 96 nokta).
B ve C'nin üçer koşusu da iki adımda hatasız, kapalı ve ters normalsizdi.

| Ortalama | C (yeni dil) | B (Python ile köşe) |
|---|---|---|
| İlk model, çıktı token | 4789 | 7449 |
| İlk model, tur | 10 | 5,3 |
| Değişiklik, çıktı token | 714 | 2981 |
| Değişiklik, tur | 2,3 | 6 |
| İki adım, ağırlıklı maliyet | 221,6 bin | 249,6 bin |
| Koşu koşu ağırlıklı | 213 / 243 / 208 | 273 / 237 / 239 |

Ağırlıklı maliyet = çıktı×5 + yeni girdi×1,25 + önbellek×0,1 (girdi token cinsinden). Yaklaşık
65 bin tokenlık ajan başlangıç bağlamı iki yöntemde de içindedir.

A yöntemi (düşük seviyeli `mesh.*`) tek denemeyle ölçüldü: doğru model, ama 57 tur, 67 bin çıktı
token'ı, 1,27 milyon ağırlıklı maliyet (C'nin ilk adımının ~6,5 katı) ve 294 ayrı nesne. 50 çağrı
sınırını aştığı için durduruldu, değişiklik adımı koşulmadı; ikinci koşuya gerek yok. Ajanın yan
bulgusu (doğrulanmadı): `mesh.profile.sweep` küçük ölçüde bazı köşelere sıfır normal yazıyor,
10 kat büyük üretip küçültünce düzeliyor.

**Yorum.** Çıktı token'ı %47 az, değişiklik adımı açıkça ucuz. Toplam maliyette ise fark %11 ve
koşu aralıkları örtüşüyor. Üstelik B'nin değişiklik adımı motorun bir kusuruna takıldı: silinen ad
`scene.create_mesh`'te yeniden kullanılamıyor (B2 ve B3'te 3–4 boşa tur). O turlar çıkarılınca iki
yöntem kabaca **eşit**. Yani F1 kapısı (C, B'yi geçer) bu turda **geçilmedi**.

C ilk modelde turlarını dile değil yüzeye harcadı. Bulunan ve kaynakta düzeltilenler:

- `model.help` çağrı parametrelerini (`source`, `quality`) yazmıyordu; ajanlar tahmin etti.
- `on=` ile oturan parçanın yüzeyden çıkan boyu gömme payı kadar kısalıyordu ve kaliteyle
  değişiyordu. Artık yalnız taban uzar, ölçü her kalitede tamdır.
- Hata yanıtında satır numarası ve öneri ajana ulaşmıyordu.
- **Sessiz hata:** silinmiş bir modeli aynı adla kurmak "başarılı" diyor, nesne görünmüyordu.

**Sınırlar.** Tek görev, tek model, yöntem başına üç koşu; görevi dili yazan taraf seçti. Kör
görsel puanlama yapılmadı.

**Sırada:** ikinci derlemeden sonra C ve B'yi yeniden koş (B'ye her seferinde yeni ad kullanması
söylensin), dilin lehine olmayan en az bir görev ekle.


## 16. Manifold 4.0.0'a geçiş (2026-12-22)

Motor dışında 9 model × 3 kalite, iki sürüm yan yana:

- Hacim, yüzey alanı ve delik sayısı aynı; üçgen sayısı neredeyse aynı. Dil testleri 0 hata.
- İğne üçgen (yükseklik/kenar < 1e-3) toplamı 299'dan ~150'ye indi; sinematik motorda 73'ten 3'e.
  Bilerek 0,0005 mm aralıklı kurulan modelde değişmedi, oradaki iğneler modelin gerçek şekli.
- Kabuk modelinin mobil kalitesinde 3.0.0 yüzeyinden sapan normal üretiyordu (16 üçgen); 4.0.0'da yok.
- **Bedeli:** tipik olarak %10–50 yavaş (sinematik motor 100 → 156 ms, dirsek 309 → 393 ms).

Kod değişikliği: `CalculateNormals` ve `GetMeshGL64`'ün normal indeksi kalktı, `SetTolerance` yerine
`Simplify`, daire sayısı `{n}` ile veriliyor. Yalnız gereken 18 `.cpp` alındı (2B motor yok);
`version.h` elle üretildi. Sürüm yükseltirken `Warp`'ın normal izini sildiğini unutma: normaller
her zaman oturtma bittikten **sonra**, `finish()` içinde hesaplanır.

## 17. Token ölçümü, ikinci tur (2026-12-22)

İkinci derlemeyle, Manifold 4.0.0 ve §15'teki düzeltmelerle. İki görev: aynı motor ve dilin
lehine olmayan yeni bir **sandalye** (eğik ve konik ayaklar, kavisli sırt, çubuklar). Sonnet, temiz
bağlam, yöntem başına üç koşu, sonra bir değişiklik adımı. B'ye her kurulumda yeni ad kullanması
söylendi. Denetleyici 12 modelin iki hâlini de yokladı: 24/24 doğru, kapalı, ters normalsiz.

| Ortalama | Motor C (dil) | Motor B (Python) | Sandalye C | Sandalye B |
|---|---|---|---|---|
| İlk model, çıktı token | 2969 | 7753 | 4176 | 4889 |
| İlk model, tur | 6,7 | 5,0 | 6,7 | 4,0 |
| İlk model, ağırlıklı | 119,4 bin | 135,7 bin | 127,1 bin | 108,8 bin |
| Değişiklik, çıktı token | 661 | 1576 | 955 | 1104 |
| Değişiklik, ağırlıklı | 27,4 bin | 40,3 bin | 23,9 bin | 33,4 bin |
| **İki adım, ağırlıklı** | **146,8 bin** | **176,0 bin** | **151,0 bin** | **142,2 bin** |
| Koşu koşu | 142 / 142 / 156 | 173 / 167 / 187 | 153 / 138 / 162 | 140 / 142 / 144 |

Formül §15'teki. Başlangıç bağlamının yarısı bu kez önbellekten geldi, bu yüzden mutlak sayılar
§15 ile karşılaştırılmaz; yalnız aynı turun C ve B'si karşılaştırılır.

**Yorum.** Motorda C %17 ucuz ve koşu aralıkları örtüşmüyor. Sandalyede C %6 pahalı, aralıklar
örtüşüyor: kazanç yok. Değişiklik adımı iki görevde de ucuz (%32 ve %28). Yani dil delik, kanat
halkası, yuvarlatma gibi **özelliği olan** parçalarda kazandırıyor; iki nokta arası çubuk ve
silindirden oluşan nesnede kazandırmıyor. F1 kapısı genel olarak **geçilmiş sayılmaz**.
Üçgen sayısı da C'de az (motor 2092'ye karşı 4480–4892, sandalye ~1300'e karşı 2092–2396), ama
B'ninkini ajan seçti; bu dilin ölçülmüş bir üstünlüğü değil.

**Sandalyede turlar nereye gitti** (koşu kayıtlarından):

- **`pipe` konik olamıyor.** "A'dan B'ye, altta 22 üstte 36" yazılamadığı için ajanlar uzunluk ve
  dönüş açısını Python'da trigonometriyle hesapladı; dilin avantajı burada kayboldu.
- **Kavisli sırt için yay yok.** Ajanlar yay noktalarını Python'da üretip `extrude`'a verdi.
- **`at=` ile `move=` karışıyor.** C1 ve C3 sırtlığı `at=` ile koydu, `at=` merkezlediği için ya da
  kaydırma hiç yazılmadığı için parça yanlış yerde kaldı. "Not touching" uyarısı ikisinde de
  yakalattı; bedeli birer ek tur.
- Dilden bağımsız: motor C1, C3 ve sandalye C3 ölçüm klasöründeki `ipc.py` yardımcısını yanlış
  çağırıp tur kaybetti. Bu ölçüm düzeneğinin gürültüsü ve C'nin aleyhine; sayılardan çıkarılmadı.

**Öneri (yazıldı, §18):** `pipe`'a `d2=`, ana hatta yay parçası, `extrude` için `at=`/`move=`
davranışını yardım metninde örnekle göstermek. Sonra yalnız sandalyeyi yeniden ölçmek yeter.

**Sınırlar.** Yalnız Sonnet, iki görev, yöntem başına üç koşu; görevleri dili yazan taraf seçti.
Serbest biçimli yüzeyler (karakter, organik) kapsam dışı. Kör görsel puanlama yapılmadı.

## 18. Konik boru, yay ve `at=` (2026-12-22)

- **`pipe ... d=36 d2=22`:** çap yol boyunca doğrusal değişir, dönüş açısı hesabı gerekmez.
  `id=` sabit kalır, `box=` konik olmaz.
- **`~` ile yay:** `A ~M B`, A'dan M üzerinden B'ye yay çizer; `extrude`, `revolve` ve `pipe`
  kabul eder. M her kalitede köşe olarak kalır, yani tepe noktası kesindir. Kapalı ana hatta
  son nokta `~` olabilir (yay başa döner).
- **`at=` artık çizilmiş şekilleri de ortalar.** Önceden `extrude`, `revolve` ve `pipe` için
  yalnız kaydırma ekliyordu, yardım metni ise "merkez buraya" diyordu; §17'deki karışıklığın
  sebebi buydu. Çizildiği yerden kaydırmak için `move=`.
- `box=W,H`: yatay yolda H diktir (yardımda yazıyor).

Sınırlar: yayın uçlarına `round`/`fillet` uygulanmaz. Boru yolunda yay ile düz parça 2°'den fazla
kırılıyorsa ya da yay çubuktan darsa açık hata verir.

Motor dışı testler 0 hata. §17'deki sandalye trigonometri olmadan 13 satır, 552 karakter; ölçüleri
üç kalitede tutuyor. Bunu dili yazan taraf yazdı, **token ölçümü değildir**; ajan ölçümü derlemeden sonra.

## 19. Mesh Boolean: aynı çekirdek, sahne nesneleri için (2026-12-22, canlı)

Model dili arayüze girmiyor; Manifold'un kullanıcıya açık yüzü bu araç. `MeshEdit/MeshBoolean.{h,cpp}` sahneyi bilmez,
`Api/RtApiMeshBoolean.cpp` sahneye bağlar. IPC `mesh.boolean`, Python `rt.mesh.boolean`, Edit Mesh panelinde Boolean bölümü.

- Kesici hedefin yerel uzayına taşınır; hedefin adı, transform'u ve malzemesi kalır. Kesilen yüz kesicinin malzeme ve UV'sini alır.
- Geometri ve kesicinin akıbeti (gizle, bırak, sil) tek geri alma adımıdır.
- Girişte: aynı yerdeki köşeler birleşir, kutuplardaki çökmüş üçgenler atılır, yüz yönleri kayıtlı normallere uydurulur.
  Son madde şart: `scene.add_primitive` silindirinin yan yüzleri içe, kapakları dışa sarılıdır.
- Sonuçta ince şerit kalırsa ya da yüzey kapanmazsa katı, boyutunun milyonda biriyle sadeleştirilip yeniden okunur. Ortadan kesilen motor küresi bunu ister.
- Açık mesh reddedilir. Modifier'lı, geometri graph'lı, önbellekli, skin'li ve terrain hedefler de reddedilir.
- İnce üçgen onarımı `MeshEdit/ClosedSurface.h` içinde, model derleyicisiyle ortak.
- Ölçü (motor dışı, tek iş parçacığı): 2 × 490 bin üçgenlik fark ~6 sn; ana iş parçacığında çalışır, o sürede pencere donar.
- Yapılmadı: canlı (yıkıcı olmayan) Boolean geometry node'u, ek köşe verilerinin taşınması.

## 20. Katı model kütüphanesi, parti 1 (2026-12-22, IPC canlı 18/18)

F3'ün ilk dilimi. Modeller kod değil metin: `RayTrophiStudio/assets/models/<kategori>/<ad>.model`. Yeni model derleme istemez.

- **Ayar satırı:** `let d=80  #: Dış çap | 20..500 [int]`. Etiket ve aralık metnin içindedir; aralık, üstteki değişkenleri
  kullanabilir ve her derlemede denetlenir. Verilmeyen ayar ifadesini izler, aralık kayarsa içine çekilir (`adjusted`).
- Metin nesnenin yanında durduğu için kütüphane dosyası sonradan değişse de sahnedeki nesne ölçülerini korur.
- **IPC:** `model.library` (listele, ara, tek modelin ayarları), `model.add`, `model.set`, `model.save`. Python `rt.model.*`.
- **Proje kaydı:** metin, `prefab_sources` içinde mesh sırasıyla saklanır (`ModelGen/ModelScene.h`). Adı değişen ya da
  kopyalanan nesne geometrisinden tanınır. Yeni proje açılınca bellek temizlenir.
- **Dil:** `cyl ... sides=N` prizma ve piramit verir.
- **İçerik:** basic 15, profiles 5, parts 7. Taban y=0'dadır. basic ve profiles metre, parts mm.
- **Kabul:** `build_model_library_test.bat` her modeli üç kalitede, her ayarı iki uca yakın kurar; kapalı mı, uyarı var mı bakar.
- **Sıradaki:** parti 2 §21'de; parti 3 eşya, hazır kesiciler, LOD ve çarpışma şekli.
- **Bilinen:** `my_models` uygulamanın assets klasöründedir (bitki ayarlarıyla aynı yer); klasör silinirse gider.

## 21. Katı model kütüphanesi, parti 2 (2026-12-22, canlı 23/23)

22 yeni model, toplam 49: mechanical 9, architecture 12, nature 1. Her biri ölçüleri panelde ve `model.set` ile değişen metindir.

- **Döngü gerekmedi.** `ring` ve `line` yetti. `line` ikinci dörtlüyle satırı da tekrarlar: `line=N,DX,DY,DZ,M,DX,DY,DZ`.
- **`jitter=MESAFE[,DERECE[,TOHUM]]`** her kopyayı biraz farklı oynatır ve döndürür; aynı metin her makinede aynı sonucu verir.
- **`rock X,Y,Z [seed= facets= rough= flat=]`** kaya. Noktalar yalnız merkezden çıkan kendi ışınında oynar, yüzey kendini kesemez.
- **`floor`, `ceil`** ve malzemede **`glass=0..1`** (transmission).
- **Ayar sınırı düzeltmesi:** değer 9 basamakla yazılıyor ama sonraki sınırlar yuvarlanmamış değerden hesaplanıyordu. Birkaç ölçü
  birlikte değişip sınıra dayanınca metin kendi aralığının dışında kalıyordu. Rastgele birleşim testi yakaladı.
- **Kabul:** test artık her modele 12 rastgele ölçü birleşimi de uygular ve modelleri paralel kurar (~15 sn).
- **Panel:** çift tıklama ekler; kart sahneye sürüklenir. Bırakma, Asset Browser'ın ışınını ve kutusunu kullanır.
- **Taşınan:** Procedural Generator penceresi söküldü. Kaya ve tuğla duvar kütüphane modeli oldu, torus ve merdivenin karşılığı vardı,
  tane ve kristal üreticisi Modeling sekmesinde bölüm oldu. İçteki "Modeling" bölümünün adı "Edit Mesh".
- **Bilinen:** cıvata dişi düz silindirdir. `door` tek parçadır; açılacak kapı için `door_frame` ve menteşesi x=0'da olan `door_leaf`.

## 22. Gruplar ve yeni şekiller (2026-12-22, canlı)

37 yeni model, toplam 86. Yeni gruplar: interior 9, exterior 6, decor 6, equipment 7, weapons 7; mechanical'a yay ve dişli cıvata.

- **Grup klasördür.** Yeni klasör açmak yeter, kod istemez; panel onu My Models'tan önce gösterir.
- **Yeni model derleme istemez.** Panel açıkken eklenen ya da değişen dosyayı ~2 sn içinde kendisi görür.
- **`& op`** üstteki parçanın yalnız bu şeklin içinde kalan kısmını tutar; kurallar `-` ile aynıdır.
- **`extrude ... top=SX[,SY] twist=DERECE`** +z ucunu 0,0 çevresinde ölçekler (0 sivri uç) ve burar. Bıçak ve ok ucu böyle yapılır.
- **`helix d= h= turns= t= [d2=]`** yuvarlak tel; yay, sargı ve vida dişi.
- **`hull x,y,z,r ...`** toplar etrafında gergin yüzey; kabza, yastık.
- **Parametrik nereye kadar:** ölçüsü ve tekrarı olan sert yüzeyler (mobilya, bina, alet, eski silah) için uygun. Karakter, kumaş,
  hayvan ve oyma süs için uygun değil; onlar heykel ya da içe aktarma işidir.
- **Dikkat:** `spring` ve `threaded_bolt` ağırdır (Game 10–14 bin, Cinematic ~135 bin üçgen). Oyunda `hex_bolt`.
- **Bilinen:** her nesne tek kapalı mesh'tir. Açılan çekmece ya da dönen parça ayrı model ister.

## 23. Sonraya: seçili yüzlere materyal atama (kullanıcı isteği, 2026-12-22, yazılmadı)

**Var olan:** veri ve çizim hazır. `materialID` köşe başına durur, bir mesh birden çok slot taşır; import, Boolean ve model kütüphanesi
bunu kullanır. Material panelindeki slot listesi ve `material.assign {source_material_name}` var olan bir slotu **bütünüyle** değiştirir.
**Eksik:** Edit Mesh'te seçilen yüzlere materyal verip yeni slot açmak. Panelde de IPC'de de yok.

- `mesh.assign_material {object, faces, material}`; Python, yetki ve ajan tarifi. Edit Mesh'te yüz seçiliyken "Assign Material".
- ★ Kimlik köşede olduğu için, indeksli mesh'te seçimin sınırındaki ortak köşeler **bölünmeli** (UV ve normal korunur).
  Bölünmezse komşu üçgen de boyanır; hatasız ve makul görünür.
- Slot listesi (`material_slots_cache`), CPU BVH ve Vulkan bağları tazelenmeli. Tek geri alma adımı: `FlatMeshGeometryCommand`.
- Materyale göre yüz seçme ("Select by Material") aynı partide ucuz.
- Kütüphane nesnesinde ölçü değişince mesh yeniden kurulur ve elle atama gider; Model Settings bunu "edited" sayıp sormalı.

## 24. Yıpranma ve hasar: `wear.*` (Y1 + Y2 CANLI, 2026-12-22, 23/23)

İstek: nesneler tek çağrıyla eskisin; boya katmanları ve Smart UV kullanılsın, hasar geometriye de işlesin.
Boya tarafı `mesh_paint_fill_layer_smart_masks_report.md` (2026-05-01, uygulanmadı) planının devamıdır.

**Ölçülen bugünkü durum (12:32 exe):**
- Boya 8 kanal, katman, karışım, IPC: var. Tasarımdaki Fill Layer kodda yok.
- ★ `paint.apply_mask edge_wear|dirt` geometriye **bakmaz**: UV karesinin kenarını ve altını boyar.
- `MeshPointiness` köşe başınadır. 12 üçgenlik kutuda yüz içinde köşe olmadığı için kenarı ayıramaz; tek başına yetmez.
- Kütüphane nesnesinin UV'si metre ölçekli kutu izdüşümüdür, adalar üst üste biner: boyadan önce `uv.unwrap` şart
  (sandık 1180 üçgen, 0,2 sn; sınır 25.000 üçgen).
- Boolean ile kenar kırığı çalışıyor: sandıkta 6 kesim, her biri 10-26 ms, tek kapalı yüzey. Ama kütüphanenin `rock` kesicisi
  ~4.300 üçgen; 6 kırık sandığı 1.180'den 9.418'e çıkardı. Kendi 20-60 üçgenlik kesicisi gerekir.
- ★ Hata: `uv.unwrap` sonrası `model.set` uyarmadan yeniden kurdu, açılım gitti (el düzenlemesi denetimi UV'yi saymıyor).
- Boya seti malzeme slotu başınadır; sandık 2 slot, yani 2 set. 1024'te 4 kanal ~16 MB/set, katman tamponları hariç.

**Tek çağrı:** `wear.apply {object, preset, amount 0..1, seed, edges, dirt, dust, stains, scratches, damage, resolution}`,
`wear.presets`, `wear.get`, `wear.clear`. Sıra sabittir: **geometri hasarı -> Smart UV -> maskeler -> boya katmanları**. Tek geri alma.

- **Maskeler texel başına ve nesne uzayında:** dışbükey keskin kenara uzaklık, girinti (CPU ışınıyla AO), yukarı bakan yüz (toz),
  tabana yakınlık (çamur), 3B gürültü (ada dikişinde kopmaz). Eski sahte iki maske bunlarla değiştirilir.
- **Katmanlar:** Edge Wear, Dirt, Dust, Stains, Scratches; ayrı ayrı kapatılır, üstüne elle boyanır.
- **Hazır ayarlar malzemeye göre:** painted_metal (boya dökülür, pas), bare_metal, wood, stone, plastic, leather.
- **Geometri:** `chips` dışbükey kenardan küçük kesimler, kesik yüz iç malzemeyi alır; `dents` yerel bölme + itme;
  `cracks` ikinci adım. İnce parçada derinlik kalınlığın payıyla sınırlı, parça kopmaz, sonuç kapalı kalmalı.
- **Tarif nesnede saklanır:** ölçü değişince aynı tohumla yeniden uygulanır. Elle boyanan katman varsa önce sorulur.
- **Oyun:** varsayılan 1024, mobil 512. Çok sayıda kopyada aynı set paylaşılır; küçük kırık yerine normal map.

**Partiler:** Y1 maskeler + boya + tarif + yukarıdaki hata; Y2 kırık ve ezik; Y3 çatlak, model kütüphanesinde "aged" ön izleme.
Y1 ve Y2 aynı derlemeye girebilir.
★ Sinsi: malzemesi doku kullanan içe aktarılmış nesnede açılım değişirse doku kayar; `wear.apply` bunu reddedip nedenini söylemeli.

### 24.1 Yazılan ve tasarımdan ayrılan yerler

- Çekirdek `Wear/` motoru tanımaz (`WearDamage`, `WearPaint`, `WearUnwrap`); motor bağı `RtApiWear.cpp`. Üç adım: hazırla (ana iş parçacığı), hesapla (herhangi), işle.
- Hazır ayarlara `ceramic`, `fabric`, `glass` eklendi: `auto` vazoyu ve koltuğu paslandırıyordu.
- Boya her zaman malzemenin **kopyasına** yazılır (`..._worn`); özgün malzeme ve mesh kayıtta durur. Her değişiklik yeni nesneden başlar, aşınma birikmez.
- Doku boyutu parça başına 256–1024 seçilir (tasarımda sabit 1024). Kopyalar arasında set paylaşımı **yazılmadı**.
- Kenar bulma: malzeme düğümü Pointiness köşe başına olduğu için seyrek mesh'te yetmez. Geometri düğümündeki açıyla kenar seçimi (`selectBevelEdgesByAngle`)
  işaretsizdir (dış ve iç kenarı ayırmaz) ve HalfEdgeMesh ister; aynı açı fikri çekirdekte işaretli olarak yazıldı.
- Ezik, iğne gibi üçgeni ters çevirebiliyordu (pencerede 624 ters normal). Çeviren ezik atılır; pencerede 8 yerine 1 ezik kalır.
- `model.set` aşınmış nesnede aşınmayı yeni ölçüye göre yeniden yapar. Elle UV açılımı artık el düzenlemesi sayılır (yukarıdaki hata kapandı).
- Süre (motor dışı, 86 model): hasar 10–190 ms, atlas 0,3–6,9 sn (en kötüsü tuğla duvar), boya 0,1–0,9 sn. Hesap arka planda.
- Geri alma geçmişindeki boya 768 MB'ı aşarsa en eskisi atılır, geri alınca yeniden hesaplanır. Elle boyanan atılmaz.
- Kalan (Y3): çatlak, kütüphanede "aged" ön izleme, yuvarlanmış kenar (bevel), set paylaşımı.

### 24.2 İçe aktarılan nesneler ve GPU yolu

Arşivden 10 dosya, 20 nesne (18:39 exe): 14'ü eskidi, 6'sı reddedildi (3 "birkaç mesh'ten oluşuyor", 3 "dokusu tekrar ediyor", KayKit renk paleti).
- ★ Ahşap masa ve koltuk paslandı: glTF metallik katsayısını 1 bırakır, gerçek değer dokudadır. `auto` artık dokuların alan ağırlıklı ortalamasını okur.
  Bilinmeyen dokulu yüzey `plastic` sayılır, paslanmaz. `brass` ayarı eklendi (yeşil pas). Yanıt seçilen ayarı `preset` olarak söyler.
- 4K: 13,9 sn (8,8 hesap) ve 8 nesneden sonra süreç belleği 11 GB. 2K: 4,5 sn (2,4 hesap). 1K: 1,4 sn. Otomatik üst sınır 2048.
- Ezik üçgeni 3.744'ten 28.006'ya çıkardı: 8.000'i ya da mesh'in kendi üçgen sayısını (hangisi büyükse) aşınca ezik sayısı yarılanır.

**GPU (kullanıcı isteği; Player'ın ıslak boyası örnek, CPU yedek kalır). Yazılmadı.**
`WetPaintGpu` Studio'da da derleniyor ama aşınma için doğrudan kullanılamaz: damla ve akma benzetimidir, tek boya katmanı tutar,
sonucu projeye kaydedilmez, CPU pikselleri eşlenmez. Yeniden kullanılacak kısımlar: `SimulationComputeContext`, texel başına konum/normal pişirme
(`WetPaintGeometryBake`), dokunun aygıttan aygıta kopyalanması.
1. Katman birleştirme çekirdeği (`paint_composite.comp`): bütün Mesh Paint hızlanır, en az risk. CPU ile birebir karşılaştırılır.
2. Aşınma maskesi çekirdeği (`wear_mask.comp`): kenar ızgarası ve ışınlar tamponda; gürültü tamsayı karma, CPU ile aynı desen.
3. Sonuç bir kez CPU'ya indirilir: kayıt, geri alma ve elle boya CPU katmanlarını ister. Kaydırıcı sürüklenirken indirme gerekmez, canlı ön izleme buradan gelir.
★ Sinsi: CPU ve GPU deseni ayrışırsa aynı tohum başka makinede başka görünür; test iki yolu aynı nesnede karşılaştırmalı.

### 24.3 Işınlar ekran kartında (2026-12-22, CANLI, 23/23)

§24.2'deki sıra ölçümle değişti. 2048'de sandığın boyaması 3,7 sn, bunun **2,9 sn'si çukur ışınları** (16 ışın, yarım çözünürlük);
maskeler, bulanıklık, doku kenarları 0,1'er sn. Bu yüzden önce ışınlar taşındı, katman birleştirme değil.

- `Wear::Painter` üçe bölündü: `begin` (texel yerleri, ışın noktaları), `trace` (CPU) ya da `shaders/wear_open_sky.comp`, `finish` (maskeler, katmanlar).
  Aynı ağaç, aynı ışınlar. Sonuç tek seferde CPU'ya iner; kayıt, geri alma, elle boyama aynen çalışır.
- ★ `wearCompute` işçi iş parçacığında koşar ama **Vulkan kuyruğunun kilidi yoktur**. Işınlar `rtapi::enqueue` ile ana döngüde atılır.
  Ana döngü 2 sn içinde almazsa (meşgul, kapanıyor) CPU devam eder; böylece kapanışta kilitlenme olmaz.
- 32.768 noktalık parçalar, her biri beklenir (sürücü süre sınırı). Son render sürerken, 20.000 noktadan azında ve Vulkan yoksa CPU.
- `wear.apply` yanıtı: `rays {device, milliseconds}`, `commit_milliseconds`.

Motor dışı karşılaştırma `scripts/test/build_wear_gpu_test.bat` (RTX 3060, gerçek SPV):

| Üçgen / doku | CPU ışın | GPU, kopyalar dahil | Farklı piksel |
|---|---|---|---|
| 600 / 2048 | 659 ms | 37 ms | %0,0000 |
| 38.400 / 1024 | 1186 ms | 241 ms | %0,0000 |
| 38.400 / 2048 | 3347 ms | 230 ms | %0,0001 |

**Canlı (19:13 exe, 2048):** ışın 0,20-0,24 sn (ana döngüyü bekleme dahil), hesap 0,86-0,93 sn, commit **1,25-1,32 sn**.
Commit ana döngüde koşar, pencere o süre donar. 

### 24.4 Pencere donması (2026-12-22, CANLI, 19:33 exe)

Commit süresi çözünürlükle büyüyor: koltukta 128'de 30 ms, 1024'te 294, 2048'de 940-1020. Yani neredeyse hepsi piksel işiydi.
Sebep: boya kanalları tek tek bağlanıyor, her yeni kanalda bütün kanallar yeniden birleştiriliyordu; üstüne katman kopyası, özet ve son birleştirme.

- `buildPaint` tuvali, katman yığınını ve birleşik dokuları `wearCompute` içinde (işçi) kurar. Commit yalnız sahneye takar ve malzemeyi günceller.
- Tuval üretimi `MeshPaintAdapter`'dan `Paint::makePaintCanvas`'a çıkarıldı (`Paint/PaintCanvas.h`); Mesh Paint aynı işlevi kullanır.
- Fırçanın yazabileceği tuvaller işe başlarken kopyalanır. Malzeme bu arada değişirse commit reddeder, eski görünümü takmaz.
- `commit_steps {check, shape, paint, refresh}`: kalan donma nereden, oradan okunur. `refresh` Vulkan doku yüklemesidir ve ana döngüde kalmak zorundadır.
- GPU katman birleştirme bu iş için gereksizleşti; Mesh Paint fırçası için ayrıca ölçülmeli.
- Ölçüm: 2K'da 0,8–1,3 sn → 0,18–0,37 sn, tamamı `refresh`. Boya eski exe ile aynı.

### 24.5 Ekranda kalan eski doku (2026-12-22, CANLI, 19:43 exe)

Yeniden eskitme ve geri alma veride doğruydu, ekranda değildi. `SceneTextureManager` görüntüyü doku ADIYLA tanır; aynı adlı yeni tuval, ölçüsü de aynıysa,
eskisinin görüntüsünü alıyordu. İpucu `refresh` süresiydi: ilk commit 230 ms, sonrakiler 5 ms, yani hiçbir şey yüklenmiyordu.

- `keepImages`: ekrandaki `Texture` nesnesi yerinde kalır, gelen ve giden görünüm piksellerini değiş tokuş eder. Her yeniden eskitmede yeni GPU görüntüsü de birikmez.
- Tuval adı `m_uid` taşır: silinmiş ama kartta duran bir tuvalle karışmaz.
- Ortak kod (`buildSceneTextureKey`) değiştirilmedi. Aynı adı taşıyan iki ayrı doku üreten başka bir yol varsa aynı hata orada da çıkar.
- `commit_milliseconds` donmanın tamamı değildir: Solid'de doku yüklemesi ertelenir (2 ms görünür), ışın izlemede sonraki kare sahneyi yeniden kurar (+1,3–2,0 sn,
  çözünürlükten bağımsız). Test artık commit ile sonraki yanıtı birlikte ölçer (WE2d, WE24). Yalnız boya değişince `shape` geometriyi yeniden göndermez ve yalnız aşınan
  malzemeler `updateBackendMaterial` ile gider. Duruşun kaynağı `rebuildAccelerationStructure` içindeki doku temizliğiydi; geometri değişiminde artık atlanır (20:36 exe; küçük sahnede 30–50 ms).
- Ölçüm tuzağı: Preview'da zemin ızgarası her karede titrer (ortalama fark 4), boyanın farkını örter. Test yalnız nesneyi, 24×24'e küçültüp karşılaştırır.

### 24.6 Biçim değişince yalnız o nesne (2026-12-22, CANLI, 4/4, 21:27 exe)

Yaş, ezik ve kopma üçgenleri değiştirir; öteki sürgüler yalnız boyar ve hiçbir şey kurmaz (ölçüldü). Biçim değişince sahnenin bütünü kuruluyordu.

- `FlatMeshGeometryCommand` nesneyi `MeshTopologyEdits`'e yazar ve tam kurulum bayraklarını önceki haline döndürür. Başkasının istediği kurulum silinmez.
- Ana döngü nesneyi takas eder: raster tamponları (`raster.mesh_swap`), ışın izleme BLAS'ı (`accel.vulkan_rt.mesh_swap`), RayFusion BLAS'ı (`rayfusion.blas.mesh_swap`).
  Üst seviye yapı (TLAS) her seferinde yenilenir; o küçüktür. Sayılar `perf.list`'te görünür.
- Yeni BLAS eskisinin sıra numarasını alır, böylece örnekler ve arkadaki saç BLAS'ları kaymaz.
- Kuşak zinciri: takas yalnız GPU kopyası tam değişiklikten önceki kuşaktaysa yapılır. Araya başka değişiklik girerse tam kurulum olur.
- Köşe sayısı eşit, indeksler farklı olabilir. O zaman eski "yerinde güncelle" yolu hatasız yanlış çizerdi; bu yüzden isim listesi var.
- Tam kurulumda kalanlar: iskeletli mesh, scatter kaynağı, rüzgârlı bitki, aynı adı taşıyan birden çok mesh, OptiX.
- CPU ışın yapısı (Embree) bütün sahneyi kurmaya devam eder; ardışık değişiklikler 0,4 sn bekleyip tek kurulumda birleşir. CPU görünümünde beklemez.

### 24.7 Boya sürgüsünün maliyeti (2026-12-22, CANLI, 31/31, 21:27 exe)

park_bench, 2 malzeme, motor dışında: 1024'te atlas 920 ms, ışınlar 510 ms (CPU), başlangıç 40, boyama 120. 2048'de ışınlar 1780, boyama 560.
Kenar, çizik, kir, toz, leke, pas ve kabartma atlası ve ışınları değiştirmez; sonuç her seferinde aynıydı.

- `atlases` (32 MB) ve `skies` (64 MB): anahtar, sonucun bağlı olduğu bütün verinin özeti. Nesne değişince haber vermek gerekmez.
- Pikselleri aynı kalan doku yeniden yüklenmez (`keepImages`). Örnek: kabartma yalnız normal dokusunu değiştirir.
- Kalan duruş: değişen her doku iki görüntüleyiciye ayrı yüklenir, 1024'te malzeme başına ~17 ms (`material.slot.sync`).
- `wear.apply` yanıtındaki `reused {atlas, rays}` neyin yeniden kullanıldığını söyler.
- Panel `wearGet`'i yoklamaz: o, elle boyamayı anlamak için bütün katman piksellerini okur. Panel `wearState(object, &settings)` kullanır;
  100 bin köşeden büyük mesh'te yalnız `wearRevision` ya da geometri kuşağı değişince bakar.
