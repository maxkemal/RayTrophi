# Ada macerası: devir notu

> **Durum:** AKTİF — 2026-12-23. Yeni sohbet buradan başlar. A0 bitti. A1 çıplak ada kuruldu, biçimi kullanıcı 2026-12-23'te onayladı. A2 arazi kısmı kuruldu, yürüyüş sınaması açık. Paketler: [ISLAND_WORK_PACKAGES.md](ISLAND_WORK_PACKAGES.md).

## Çizim çekirdeği (25 Aralık gündüz)

Ölçüm yeri: patika, göz `[245.31, 167.45, 23.14]` (trails.json yüksekliği + deniz 60 m; ilk ölçümler 60 m eksikti, arazinin altındaydı, geçersiz). 1920×1080, `quality`, TAA açık. Başlangıç: GPU 80,8 ms, ana 49,1, derinlik 16,8, 64 M üçgen; bitkisiz 27,9.

- **Doku okuması dizinle** (`material_texture_arrays.glsl`, yalnız masaüstü 64 sayfa): 64 dallı switch gitti, SPV 1,7 → 0,9 MB. Ormanda ana geçiş değişmedi (49,1), bitkisiz 11,5 → 9,0 ms.
- **TAA'nın gizli bedeli:** TAA ana geçişe 17 ms ekliyordu (önceki rüzgâr + iki clip vektörü). Tek `vPreviousOffset` ve 60 m ötesinde bugünkü rüzgâr: ana 48,5 → 40,7. Kalan bedel ~8 ms. `snow_patch.vert` aynı arayüze geçti: üç shader birlikte dağıtılmalı.
- **Ağaç LOD'u** (`ScatterLod.h`, `TreeLod.h`, önbellek v6): eşikler 360/140/90 → 900/300/120 px, üretilmiş ağaçta daha derin LOD2. Eski ağlarla eşik denemesi (900/350/120): 80,5 → 59,2 ms, görüntüde fark seçilmedi. Yeni ağlar CANLI: 64 → 35,8 M üçgen, bu ve üstteki işlerle toplam 80,8 → 48,4 ms. Bütün sahneleri etkiler.
- **Kuytuda gök parıltısı:** yansıma payı da kapanmaya göre azalıyor, zemin karartması 1,2 m ve 160 m'ye kadar. Derlendi, görüntüye BAKILMADI.
- Gölgeleme bloklarının hepsi kapalıyken 40,9 → 34,6: kalan üçgen.
- **Tek geçişli çizim YAZILDI, masaüstünde varsayılan:** 48,6 → 33,2 ms (ana 24,7 → 7,7). Kod haritası ve kalanlar [VISIBILITY_RENDER_PLAN.md](VISIBILITY_RENDER_PLAN.md).

## Sıradaki işler (25 Aralık, buradan başla)

Son durum: `Valley.rtp` 24 Aralık 23:57 kaydı. Görev testi (`play_valley.py`) baştan sona PASS. Aşağıdakiler sırayla.

1. **Bitkileri oturtma YAPILDI (28 Aralık, derleme 32):** 16 grup yeniden dikildi, sahne kaydedildi. Motor artık eğim payına taban yarıçapının %30'unu ekliyor (`InstanceGroup.cpp`); ortanca gömülme palmiye 63, ladin 72, çam 46, geniş yapraklı 33 cm. Yedek: `E:/RayTrophi_yedek/Valley_1228_dikim_oncesi`. Arazi değişirse `valley_plants.py <plan> plant` yeniden çalıştırılır. **Dikkat:** derleme 33'e kadar ada sahnesini açıp KAYDETME; sönük kaydedilen lambaların rengi açılışta beyaza dönüyor (kaynakta düzeltildi).
   - Neden: kayıtlı bitki yüksekliği zeminle 3 cm içinde aynı (16 grup, 120'şer örnek), ama bitki dik duruyor ve tabanının yamaç aşağı kenarı havada kalıyordu. Kütük ve taşlar da yamaca hiç yatmıyordu.
   - Bazılarının aşağıda kalması: neden BULUNMADI, dikimden sonra yeniden bak.
2. **Patika (kullanıcı: "patikayı yapmadık sanırım, su üstü geçişleri göremedim").** Önce oyunda patikanın ve geçişlerin gerçekten görünüp görünmediğine bak.
   - Bilinen kusur: patika doğal zeminden yüksek (sahil başında 2,2 m, vadide 445. metrede 4,7 m, zirvede 3,1 m). `trails.py` yükseklik profili üst ve alt sınırın ortalamasını alıyor; doğal zemini izlemeli, yalnız dik yeri kesmeli.
   - Arazi değişince bitkiler yeniden dikilir; bu yüzden 2 ve 3, dikimden ÖNCE yapılırsa tek dikim yeter. Başlangıç kopyaları: `valley_project/yedek_nehirli` (patikasız arazi), `yedek_patikali`, `yedek_gorevsiz` (bitkili, görevsiz).
3. **Su üstü geçişler:** her dere ve nehir kesişiminde köprü ya da basamak taşı; yaklaşırken uzaktan seçilmeli. Köprülerin beton/pas görünümü yakından zayıf.
4. **Oyuncunun yanında kabartılı zemin** (kullanıcı fikri, öneri): motorda kalıp var, `snow_patch.vert` kameranın çevresine 5 cm'lik ızgara çiziyor. Aynısı patika ve istasyon avlusunda katman kabartmasıyla yapılabilir. Maliyeti ölçülmedi, kullanıcı onayı bekliyor.
5. **Hayalet izi (TAA), YAPILMADI, neden kısmen bulundu.** Kuş ve hayvan shader'ları (`fauna_*`) hareket vektörü yazmıyor; `InsectRender.cpp::createPass` yalnız renk ve derinliğe çiziyor. Yapılacak: `objectPreviousClipImage` ikinci renk hedefi olsun, `raster_taa.comp` "hareketli ama vektörsüz" işaretinde geçmişi kıssın. Bekçide yol var (`SkinnedMotionHistory.cpp`), Player'da gerçekten çalıştığı SINANMADI.
6. **Ölçüm, YAPILMADI:** her durakta sim ve çizim (`viewport.frame_timings`; önce istasyondaki sim), rüzgâr açık, bulutlu, yağışlı.
7. **Player açılışı ~90 sn, parçalarına ayrılmadı.**
8. **Ağaç gövdelerinin çarpışması yok:** oyuncu palmiyenin içine giriyor. Motorda `colliders.scatter` kuralı var, vadide yazılı değil.
   - **LOD gerilemesi (RoadValley, 25 Aralık, neden BULUNDU, düzeltme CANLI, 25 Aralık 00:56 Player):** `ss_hl_fir` 68.514 üçgen, LOD1/LOD2 `none (no_saving)`; 14-18 Aralık'ta 31.048 / 12.228'di. `ScatterLodBuilder.cpp` ağaç kuralı (`in.tree`) 4 üçgenden büyük bağımsız parçayı atılmaz sayıyor; bu ladinin 3.088 parçasının ortalaması 22 üçgen, yani hiçbiri atılamıyor. Öneri: ağaç kuralı kazanç vermezse genel seyreltmeye düş (toptan QEM'e değil). Ölçü: konum [1,87 4,52 113,50], 1080p, 17,8 M üçgen, tam ayrıntı 15,8 M / 398 nesne.
   - **FPS kaybı (kullanıcı: eskiden 85, bugün 36), 25 Aralık ölçümü.** RoadValley, aynı başlangıç noktası, 1080p, `full`, TAA kapalı, kopya exe'ler yan yana: 17 Aralık paketi (`dist/SonSinyal_RoadValley_Demo`) GPU **17,0 ms** (ana 8,1, derinlik 5,4, gölge 2,9; tam üçgen 5,3 M), bugünkü Player **~25,8 ms** (ana 15,1, derinlik 7,5, gölge 2,3; tam üçgen 17,5 M).
     - Ortam karartması (`previewGtao`) kapalı: ana geçiş 15,1 → 12,6 ms. Yalnız yaprak erimi eski haline dönünce 14,1. Yani genel 1,5 + yaprak 1,0 ms.
     - **Karartma ucuzlatıldı, CANLI (shader, derleme istemez):** yaprakta 4 yerine 3 örnek ve ×1,18 düzeltme; ana geçiş ~11,3 → ~10,9 ms. Ortalama parlaklık üç bölgede %0,3 içinde aynı, desen yok. Yürürken ve TAA açıkken BAKILMADI, Android'e derlenmedi.
     - Denenip bırakılanlar: ucuz trigonometri (kazanç yok); 2×2 piksele paylaştırma (−0,9 ms, yakın yaprakta dama deseni); üstüne komşu ortalaması (−0,7 ms, desen azalıyor ama kalıyor); uzakta 2 örnek (−0,2 ms, uzak orman açılıyor). Maliyet derinlik tamponu okumaları.
     - Kalan ~2 ms için yol: ayrı, yarım çözünürlüklü karartma geçişi ve kenar koruyan yumuşatma. C++ ister, yapılmadı.
     - Ladin LOD'u düzeltildi, aynı kurulumda art arda: 25,4 → **19,6 ms**, 39 → 49 FPS (ana 14,9 → 11,4, derinlik 7,5 → 5,6; tam üçgen 18 → 4,8 M). `ss_highland_tree_0` 68.514 → 40.234 / 21.444. 17 Aralık paketine kalan 2,6 ms fark, karartmanın payı (2,5) kadar.
     - AÇIK: 17 Aralık paketi bugün 17,0 ms, notlarda o günkü derlemeler 10,9 ms (`ROADVALLEY_NPC_PLANI.md`, 10,5 M üçgen; bugün pakette 14,4 M). 19 Aralık'ta hızlı raster 90-97 FPS, 8,4 M üçgen. Kart tam hızda (1845 MHz, 170 W sınırında). Fark açıklanmadı.
   - **Vadi neden RoadValley'den tek düze (kullanıcı gözlemi):** RoadValley güneş 16,8°, gök şiddeti 5, toz 0, sis açık, postfx pozlama 1,65 / gama 1,25 / doygunluk 1,04. Vadi güneş 34°, gök 10, toz 1, sis kapalı, postfx hepsi 1. Player'ın kendi renk ayarı iki sahnede ortak. Deneme: güneşi alçalt, gök şiddetini yarıya indir, postfx'i RoadValley gibi yap.
9. Bakılmayan: gece lambalar, sesler, bekçinin yürüyüşü, Android. Zirvede kar üstündeki kütükler.

Öğrenilen: yürüyen dost karaktere kendi kinematik gövdesi gerekir, yoksa `all_static` onun sabit bir kopyasını çıkarır ve yerinden kıpırdamaz. `spawn_yaw` kayıtlı Studio kamerasından sayılır; `story.py`den hemen sonra kaydet.

## Kullanıcının isteği

Güzel bir denizin ortasında bir ada: sahil, orman, dere, vadi ve patikalardan geçen bir yol macerası. Hedef zirveye yakın istasyon. **İstasyon baştan yapılır**, eski Son Sinyal istasyonu taşınmaz. Sahne motorun gücünü göstermeli: arazi üreteci, Vegetation Studio, semantik model dili, ses, yaşayan doğa, su. **Token'a dikkat.**

Neden önemli: kullanıcı daha önce zip gönderdi, ilgi görmedi. Bu sahne video ve küçük bir Player sürümünün adayı.

## Oyuncunun yolu (yol ve ölçüler 2026-12-23'te onaylandı)

Oynanış 10–15 dakika. Her durak bir sistemi gösterir, istasyon uzaktan hep görünür ve yönü verir.

| Durak | Ne görülür | Hangi sistem |
|---|---|---|
| 1 Sahil | Kıyıya vuran dalga, ıslak kum, sabah ışığı, martı yerine eldeki kuşlar | Water V4, atmosfer |
| 2 Orman | Rüzgârda ağaçlar, yaprak ışığı, kelebek ve arı, kuş sesi | Vegetation Studio, fauna, ses |
| 3 Dere ve şelale | Dereyi izleyen patika, su içen geyik, balık, ahşap köprü | `terrain.carve_river`, `water.river_*`, `model.build` |
| 4 Vadi | Açık çayır, sürü, uzaktan kurt, hava dönmeye başlar | Fauna, hava |
| 5 Yamaç | Seyrek çam, kaya, sis ya da yağmur, aşağıda bütün ada | Arazi, bulut, yağış |
| 6 İstasyon | Akşam varış, ışıklar yanar, içeride kısa görev, gece göğü ve deniz | `model.*`, `wear.*`, oyun kuralları |

Öneri ölçüler: ada yaklaşık 2 km, zirve 250–350 m, istasyon zirvenin 30–50 m altındaki düzlükte, patika 1,5–2,5 km ve en çok %15 eğim. Hikâye tek cümle: istasyondaki işaret kesildi, yukarı çık ve geri getir.

Hedef (kullanıcı, 2026-12-23): tam kalite, AAA görünümde bir oyun. Görüntü ile hız çelişirse önce motoru iyileştir, sonra kaliteyi düşürmeyi öner.

## Token kuralları

1. **Sahne betikten kurulur.** `scripts/island/` içinde aşama başına bir betik, ortak ayarlar tek JSON'da. Yeniden kurmak tek komut olmalı. Tek tek IPC çağrısı ve elle yerleştirme yok.
2. **Önce kaba, sonra ayrıntı.** Boş arazi, deniz ve patika beğenilmeden ağaç ya da istasyon yapılmaz.
3. Her aşamada en çok üç küçük görüntü (sahil, vadi, yukarıdan). Görüntüler scratch klasöründe, sonra silinir.
4. Metot listesini okuma: `agent.discover` ile yalnız gereken metoda bak. Panonun ve notların tamamını okuma.
5. **Motor adayla birlikte gelişir** (kullanıcı kararı, 2026-12-23). Adada görülen eksik üçe ayrılır: yolu kesen hemen düzeltilir; görüntüyü ya da hızı belirgin iyileştiren Codex'e paket olur; kalanı aşağıdaki listeye yazılır. Çözüm genel motor özelliği olur, adaya özel kod çekirdeğe girmez. C++ işleri toplanır, aşama başına en çok bir tam derleme.
6. Bitki ve modelde önce kütüphane: `vegetation.presets/species`, `model.library` (86 model).

## Varlık sırası (kullanıcı kararı, 2026-12-23)

Ana hedef her şeyi Studio'nun becerileriyle üretmek. Sıra: 1) Studio üretimi (arazi, Vegetation Studio, `model.*`, `wear.*`). 2) Görsel kalite yetmezse yerel Megascans. 3) O da yoksa Bridge'den indirme; kullanıcının hesabı açık ve indirmeye izin verdi. Megascans kullanılan her yer aşağıdaki eksikler tablosuna "Studio bunu neden üretemedi" diye yazılır.

- `E:\bridgeKlasoru\Downloaded`: 56 model, 39 bitki, 149 yüzey, 1 yaprak atlası.
  - Sahil: Sandy Ground, Beach Sand, Shoreline Beach Rocks, Sea Thrift. Dere: River Bed, Softstem Bulrush, Swamp Grass, yosunlu kayalar.
  - Orman: Beech/Lady Fern, Wood Sorrel, Forest Floor, Mossy Forest Floor, Mossy Log, Broken Stump. Çayır: Wild/Tundra Grass, Field Poppy, Goldenrods, Clover.
  - Yamaç: Rock Cliff (5), Nordic Rock Coarse, Icelandic Mossy Rock, Tundra Mossy Ground, Tundra Rock Formation.
  - İstasyon: Rusty/Painted Metal Sheet, Concrete Slabs, Worn Wooden Planks, Rusty Metal Workbench.
- `E:\3d model_arsiv\fab_3d_models`: Nordic Coastal Cliff (Massive low/mid/high, high 48 bin üçgen; Huge low/mid), Massive Tundra Rock Formation, Icelandic Boulder, slate ocağı. Ölçüler santimetre.
- LOD'lar çoğunlukla indirilmemiş. Önce motorun kendi LOD zinciri denenir. 187–360 bin üçgenli taramalar ve `old_tree` (3,6 milyon) doğrudan sahneye girmez.
- Yayından önce: Megascans/Fab lisansı ve pakette ham dosya kalıp kalmadığı bakılacak. Aynı klasördeki Sketchfab modellerinin lisansı dosyada yazmıyor.

## Kurulum betikleri

Ayarlar `scripts/island/island.json`. Sıra, boş projede ve çıktı klasörü scratchpad olarak:

1. `layout.py <klasör>`: 16 bit yükseklik ve çevrimdışı önizleme (2048 için ~25 sn).
2. `build.py <klasör>`: arazi, aşındırma, dört yüzey bölgesi, deniz, dere, güneş, görüntüler (~50 sn). Yalnız kendi kurduğu Island/Sea/Stream'i siler, başka sahnede durur.
3. `shape.py <klasör> [--again]`: Studio'suz ~4 sn; kayıtlı aşınmış yükseklikten şelale, dere yatağı ve patika üretir (`final.r16`, `stream.json`, `trail.json`).
4. `finish.py <klasör>`: sonucu açık projeye işler, patikayı `RoadCarve` ile canlı tutar, kaydeder.
5. `measure.py <Island.rtp> <klasör>`: Player kare süresi, dört bakış.
6. `walk.py <Island.rtp> <klasör> <ilk nokta> <sayı>`: patikanın bir bölümünü Player'da yürür (Codex'in `rt_trail_walk.py`si), ayağı görünen zeminle karşılaştırır. Toplam 648 nokta, 25 nokta ~17 sn.

Proje repo dışında: `E:/RayTrophi_projesi/island_project/Island.rtp`. Yüzeyler `E:/bridgeKlasoru/Downloaded/surface` (kullanıcı, 2026-12-23): çimen `grass_patchy_vcjmej0s` 4 m, kaya `rock_cliff_vl3ieftg` 10 m, yüksek yamaç `moss_ground_vjuieadr` 4 m, kum `sand_beach_xdheagk` 2 m.

**A2 KURULDU (2026-12-23):** şelale tek parça 25 m, dere hiçbir noktada gömülü değil, patika 2,29 km (medyan %13, %95'i ≤ %16, 72 m'si %17'den dik). Toprak yüzey kum katmanını `RoadCarve` maskesiyle kullanır (motorda 4 katman var). Köprü (-222, -129), 119 m, dere yatağına oturur. **Yürüyüş:** 648 noktanın tamamı dört parçada, takılma ve düşme 0, çizgiden en çok 0,43 m; köprü eklendikten sonra yalnız 265–339 yeniden yürünüp geçti. Player 1080p: şelale 9,6, sahil 8,6, vadi 8,2, istasyon 9,9 ms. Oyuncu projede kayıtlı: `Island.rtp` Player'da sahilden başlar. **Açık:** şelale dudağında küçük dikdörtgen su parçası, uzak kayada doku tekrarı. **Hazır, sahneye işlenmedi:** `shape.py` artık oyulmuş dere yatağı, havuz, `gravel.png` ve `worn.png` üretir; `finish.py` onları bağlar (ilk canlı koşuda iğne adlarını doğrula).

**A1 ölçüleri (2026-12-23):** 2,46 km² kara, 1,9 × 1,7 km, zirve 282 m (aşınma öncesi hedef 300), istasyon düzlüğü 255 m. İstasyon direği yolun üç bölümünün %37, %50, %98'inde görünür; ilk iki bölüm taslaktan düşük. Player 1080p, bitkisiz: sahil 8,1 ms, vadi 7,5 ms, istasyon 9,0 ms. Bu süreler 9 halkalı denizle; 15 halkalı derlemeden sonra yeniden ölç.

## Aşamalar

| # | İş | Bitti ölçütü | Kim |
|---|---|---|---|
| A0 | Aşağıdaki bilinmeyenleri dene | Her satıra evet/hayır ve sayı | Claude, tek betik |
| A1 | Ada kabası: yükseklik, sahil, vadi, zirve düzlüğü, deniz | Kullanıcı üç görüntüde biçimi onaylar; Player kare süresi kayıtlı | Claude |
| A2 | Dere, şelale, patika | Oyuncu sahilden düzlüğe takılmadan yürür | Claude |
| A3 | Arazi yüzeyi ve bitki kuşakları: sahil, orman, çayır, yamaç | Patika açık kalır, kare bütçesi tutar | Antigravity ayar, Claude karar |
| A4 | İstasyon: önce kütle, sonra iç, sonra yıpranma | Dıştan ve içten tek üslup | Claude tasarım, Antigravity parça |
| A5 | Canlılar, bölge sesleri, gün ve hava akışı | Her durakta farklı ses ve canlı | Codex, Claude |
| A6 | Görev, kayıt noktaları, Player paketi | Baştan sona bir oynanış | Codex, Claude |
| A7 | 60–90 saniyelik video için kamera yolu | Kullanıcı onayı | Claude |

Bütçe önerisi: Player 1080p'de 60 FPS. RoadValley dersi: CPU tavanı 70 FPS'ti, yağmur post geçişi 4,15 ms. A1'den sonra her aşamada ölç.

## A0 sonuçları (2026-12-23, canlı)

| Soru | Cevap | Sayı |
|---|---|---|
| Ada biçimi | Evet, `.r16` + Heightmap node. Node'un `heightScale` değeri 1 olmalı, arazi ölçeği ikinci kez çarpılıyor. Motorun kendi üreteç node'ları denenmedi | Dosyayla fark en çok 0,81 m |
| 2 km arazide ayrıntı | Kısmen. Hücre 1,17 m; uzaktan ve patika için yeterli, yakın ayrıntı doku ve kayadan gelecek | 2048², 8,4 M üçgen, aşındırmayla 6–14 sn. Bellek ayrı ölçülmedi |
| Okyanus + dere birlikte | Evet, ağız denize bağlanıyor | 82 nokta, 1'i 1 m'den fazla gömülü (2,0 m). Motor tek şelale saymıyor, iniş basamaklı |
| Kıyı alanı | Evet, bütün ada | Hücre 1,94 m, ~140 ms |
| Dar patika | Evet, `RoadCarve` 1,8 m genişlikte çalışıyor; yolu biz planlıyoruz | 2,38 km, medyan eğim %13, %95'i ≤ %24, en dik %72; 335 m'si %17'den dik. Yana eğim medyanı %4 |
| Zirveden orman | Bitki aşamasında ölçülecek | açık |

Dersler: patika eğimini plan noktaları arasında değil, yol boyunca 3 m'de bir ölç. `water.list` yerine `water.status` okuyan temizlik 9 denizi üst üste bıraktı; `build.py` artık tam iki su gövdesi olduğunu denetliyor.

## Adada bulunan motor eksikleri

| Eksik | Hangi durakta | Sınıf (keser / iyileştirir / sonra) | Durum |
|---|---|---|---|
| `terrain.import_heightmap` ve Heightmap node'unun PNG yolu 8 bit okur (256 basamak) ve gamma uygular. 16 bit PNG kodu ölü dal. | Bütün ada | sonra: `.r16` yolu tam 16 bit | Betik `.r16` kullanıyor; C++ düzeltmesi kaynakta, derlenmedi |
| Okyanus yüzeyi kameradan 1536 m'de bitiyordu, yüksekten bakınca kenarı görünüyor | Zirve, istasyon | keser | 15 halka (98 km) kaynakta, derlenmedi |
| Raster arazi katmanı gri pürüzlülük dokusunu `.g`'den okuyordu, tek kanallı dokuda 0 çıkıp yüzey ayna gibi parlıyordu | Bütün arazi | keser | Düzeltildi (`material_preview_frag.frag`), altı `.spv` iki klasörde, canlı görüldü |
| İçinde eğri nesnesi olan proje Player'da hiç açılmıyordu (siyah, yalnız günlükte uyarı) | Patika | keser | `RuntimeSceneViewer.cpp` düzeltildi, canlı geçti (12-23) |
| **Player araziyi çarpışmada 256×256'ya indiriyordu:** 9,4 m hücre, oyuncu görünen zeminden sapıyordu ve yürüyüş testi yine geçiyordu | Patika, bütün zemin | keser | `PlayerCharacterController.cpp` düzeltildi, canlı geçti. Aynı 25 nokta: 0,3 m'den fazla sapan 14 → 1 |
| Ayar komutu araziyi oyuncu zemini olarak adıyla kabul etmiyordu ("flat collider not found") | Oyuncu | iyileştirir | `GameDesign.cpp` düzeltildi, derleme bekliyor; o zamana kadar `colliders.mode = all_static` |
| Uzak denizde seyrek koyu çizik | Deniz | keser | C6 ile gitti (tek karede bakıldı); çok ince tek bir çapraz çizgi kaldı |
| Arazinin su altındaki kenarı denizde ince çizgi olarak görünüyor | Manzara | iyileştirir | shader düzeltildi (24 Aralık 20:40): derinlikten değil, kıyı alanının bittiği yerde `fwidth` sıçramasından su yarı saydam oluyordu (`water_raster_slw.frag`) |
| Bitki sistemi araziden tür seçip dağıtamıyor, yalnız üç profille sayı öneriyor | Orman | iyileştirir | Codex C3 kaynakta, derleme bekliyor |
| Nesne taşımak kareyi 2 sn donduruyor: her yer değişiminde bütün bitki üçgenleri ışık için taranıyor | Bütün ada | iyileştirir | `RayFusionSceneAS.cpp` düzeltildi, derleme bekliyor |
| Tek nesne eklemek ya da silmek bütün sahneyi baştan kuruyor (`buildRasterGeometry`, `ensureScatterLodMeshes`, bütün BLAS): nesne başına ~18 sn | Eşyalar, istasyon | iyileştirir | açık. Betik hepsini tek karede ekliyor (`in_app.py`, 42 nesne 69 sn). Kalıcı çözüm: yalnız eklenen ağı yükle |
| Silinen adı aynı karede yeniden kullanmak "is deleted" hatası verir | Betik | sonra | `props.py` silmeyi ayrı karede yapıyor |
| `wear.*` `edges`: oluklu tahta ve sacda bütün yüzey kenar sayılıp ağarıyor | İstasyon | sonra | Betik değeri kısıyor |
| Arazinin ayrıntı kademesi yok, 8,4 M üçgen her karede | Bütün ada | iyileştirir | Codex C2 kaynakta, derleme bekliyor |

## Varlıklar ve lisans

- Halka açılabilecek içerik hedeflenir. Kelebek, arı, uğur böceği, yusufçuk ve çekirge tamamen bizim üretimimiz.
- Geyik, kurt, tilki ve serçe indirilmiş modellerden türedi, lisansları belirsiz. Yalnız test sahnesi; halka açık sürümden önce tek tek bakılır.
- Dokular ve sesler için `RayTrophiStudio/assets/THIRD_PARTY_ASSETS.md`. Demo sahne ve modeller GitHub'a gitmez.

## Ada işi başlamadan bekleyenler

1. Tam derleme 2026-12-23 18:45'te alındı. Deniz ufku ve 16 bit içe aktarma sonraki artımlı derlemede.
2. [NEXT_BUILD_CHECKS.md](NEXT_BUILD_CHECKS.md) içindeki hayvan modeli kontrolleri canlı yapılmadı.
3. Karga ve çiğdeci modelleri kapalı kanatta durdu, arı kuşu hazır ama türe bağlı değil. Adayı bekletmez.
4. Drive'daki hayvan arşivi zip'i klasörde henüz görülmedi. Beklenen boy 407.461.458 bayt.
5. Bu ağaçtaki değişiklikler commit edilmedi. Commit yalnız kullanıcı isteyince; `git add -A` yok.

## Gerekirse bak

[TERRAIN_NODE_CONTRACT_REDESIGN.md](TERRAIN_NODE_CONTRACT_REDESIGN.md) · [TERRAIN_ROAD_NETWORK_ROADMAP.md](TERRAIN_ROAD_NETWORK_ROADMAP.md) · [WATER_V4_ARCHITECTURE_PLAN.md](WATER_V4_ARCHITECTURE_PLAN.md) · [VEG_HANDOFF.md](VEG_HANDOFF.md) · [SEMANTIC_GEOMETRY_COMPILER.md](SEMANTIC_GEOMETRY_COMPILER.md) · [HANDOFF_LIVING_WORLD.md](HANDOFF_LIVING_WORLD.md) · [AJAN_KOORDINASYON.md](AJAN_KOORDINASYON.md)

## Durum 2026-12-23 akşam

- **Sahnede kayıtlı (`Island.rtp`):** oyulmuş çakıllı dere, havuz, patika kaplaması, köprü. Köprü bölümü (265–339) yüründü: takılma, düşme yok, ayak −0,34…+0,06 m. Patikanın kalanı yeni zeminde yeniden yürünmedi.
- **Arazi kademesi açık kalıyor.** Player 1080p açık/kapalı: şelale 7,4/10,7, sahil 6,6/9,1, vadi 5,5/8,7, istasyon 7,8/10,5 ms.
- **Biyom doldurma (C3)** çalışıyor, patika ve dere boş kalıyor; türleri kaba, 5.000 ağaç 15–32 ms.
- **Kütüphane ormanı (kaydedilmedi):** `plants.py`, 7.500 köknar ve çam, 10,5–19,6 ms, yakından çok iyi. Uzak kart kötü → C7. Lisansları bilinmiyor, yayına girmez.
- **Yol kenarı çim ve çiçek (kaydedilmedi):** `bake_cover.py` 22 modeli üretti; `plants.py` ekiyor. Boy ve yoğunluk doğru değildi: boy için `height_m` derleme bekliyor, yoğunluk için aday sayısı artırıldı, denenmedi.
- **Sıra:** derleme → `finish.py` (C5 açık) → `plants.py` → bak, ölç, kaydet. Üst zeminlerin height yuvası `build.py` ile bağlanıyor, açık projede elle bağla.
- `tree_pack` USD ağaçları tek başına 82–170 milyon üçgen ve dokusuz → Antigravity A7.

## Orman, ikinci tur (2026-12-23 gece)

- **Kaynak:** `tree_pack` USD ağaçları, `scripts/island/bake_nanite_trees.py`. Dosyalarda renk dokusu yok; yaprak UV'si gerçek yaprak kalıbı verdiği için dokuyu `leaf_paint.py` boyuyor. Her yaprak kendi yerinde ayrı parça, dallar fotoğraf kart, gövde iskeletten örülen tüp.
- **Boyut:** ağaç başına 20–170 bin üçgen (önce 6–30 bin). LOD `plant_lod`.
- **Dosya tuzakları:** ağın eklem sırası iskeletten farklı; meşe ve çamda uç eklemler konumsuz (0,0,0); bazı dallar köke bağlı; söğütte çok gövde.
- **Kart hatası (düzeltildi, `raster_cull.comp`):** üçgen bütçesi dolunca `proxy_px=0` olan çiçekler de karta düşüyordu. 17.780 → 720 kart.
- **Bütçe:** viewport kalitesi Otomatik iken 10M'ye iner; `plants.py` Quality seçer.
- **Açık:** kütüphane malzemesinde parlaklık dosyadakinden farklı okunuyor (Codex C11).
- **Maliyet (Player 1080p, 22:16, kayıtlı orman):** şelale 43, vadi 45, sahil 68, istasyon 68 ms. Bu oynanmaz. İstasyonda ana çizim 42 ms (47M üçgen), derinlik 13,6, gölge 9,3.
- **Denendi, istasyon:** LOD2 oranı 0,16 → 0,05 ve `proxy_px` 30 ile 67 → 45 ms (ana çizim 17 ms), gölge yenilemesi seyrek ile 40 ms. Kalan fark CPU (22 ms, 1.736 çizim, ~35 grup).
- **Karar:** yeni LOD değerleri `island.json` içinde, kayıtlı sahnede YOK. Derlemeden sonra: shader kopyası → `fills` kalkar (C8) → yeniden dikim → `proxy_px` 90 (C7) → `measure.py ... presets`. Hedef 16 ms.
- **Kalan:** patika 0–648 yeni zeminde yeniden yürünmedi; kaya, istasyon, sahne nesneleri konmadı.
- **Havada görünen ağaç (kullanıcı gözlemi):** yere basıyorlar. 300 m'den gövde görünüyor, 800 m'de ince çam gövdesi pikselin altında kalıp kayboluyor. Arazi LOD'u değil (açık/kapalı aynı). `plants.py` artık zirveye ve uçurum çevresine uzun ağaç koymuyor; yeniden dikimde etkin.
- **"sim 8 sn" (kullanıcı gözlemi):** ilk yüklemede ağların GPU'ya kurulması 7,6 sn, Player bunu sim satırına yazıyor. Ayrıca her karede 12,3 ms: GPU rüzgârı açıkken 650 bin bitkinin matrisi CPU'da yeniden karşılaştırılıyordu. Kaynakta düzeltildi, derleme bekliyor.
- **Sahil sesi (Antigravity, CC0):** `assets/audio/cc0_coast/` içinde üç kayıt: kumsal dalgası, kayalık kırılması, sakin dalga + uzak martı. Bağlama planı: kumsal kaydı kıyı boyunca ana döngü, kırılma burun ve kayalıklarda, martılı kayıt yalnız sahil durağında. Üçü üst üste çalarsa dalga bulanıklaşır. Martı ayrı ses değil, dalgayla aynı kayıtta. Henüz sahneye bağlı değil, dinlenmedi.
- **Orman, üçüncü tur (2026-12-23 23:30, KAYITLI):** zirveler boş, çim tek dolumda 450 bin, uzak ağaçlar C7 kartı. Ayrıntı ve gölge ayarı `scripts/island/lod.py` (yeniden dikmeden uygular; değerler `island.json` `plant_lod`, `shrub_lod`, `cover_lod`).
- **Maliyet (Player 1080p, `quality`):** şelale 43 → 26,6, sahil 68 → 24,7, vadi 45 → 27,5, istasyon 68 → 15,2 ms. Hedef 16. Yük GPU'da: ana çizim, sonra gölge (6–13 ms, ağaçların uzak gölgesi) ve derinlik. En ağır kaynak gül çalısıydı (40 bin üçgen); GLB'leri 8 bine indirmek, vadide gölge ve FSR sıradaki adımlar.
- **Açık görsel:** patika basamakları ve dik yarma yüzleri çıplak, yamaç kaplaması uzuyor; uzak kartlar koyu (Codex C16).
- **Bozuk yapraklar (kullanıcı gözlemi, DÜZELDİ, 00:00 kaydı):** ağaçlar yeniden pişince UV'ler değişti, açık proje aynı adlı ESKİ atlası kullanmayı sürdürdü. `stamp.py` her GLB'de malzeme ve doku adına içerik özeti yazar, 4096 atlası 2048'e indirir; pişirme betikleri kendiliğinden çağırır. Motorda kalıcı çözüm Codex C17.
- **GPU belleği:** 4096 atlaslarla 11,9 GB (Studio kilitleniyor), 2048 ile Studio'da yaklaşık 9,7 GB. Aynı türün dört GLB'si aynı atlası ayrı yüklüyor gibi, Codex C18.
- **Dikim sırası:** eski bitki malzemeleri projede kalır. Çoğalırsa Studio kapalıyken yedek al, `Island.rtp.shared` içinde `vegetation_island` malzemelerinin `texture` alanlarını sil, sonra dik.
- **Doku sıkıştırma (24 Aralık):** `project.texture_bake` elle çalışır. Island.rtp: 5,3 dk, GPU belleği 6,3 → 3,9 GB, görüntü aynı. Bitki dokusu değişince kaydet, pişir, projeyi yeniden aç. 597 yuvadan 22'si pişmedi, nedeni bakılmadı.
- **Player'da uzak kart yok (24 Aralık):** Player 291, Studio 315 ağ kuruyor; aradaki 24 kart. Sebep eski `Texture` düzeniyle kalmış nesne dosyaları, sahne ya da kart ayarı DEĞİL. Yeni derlemeden önceki Player ölçümleri kartsızdır.
- **24 Aralık 02:20, kartlar Player'da:** şelale 17,8, sahil 22,0, vadi 21,5, istasyon 14,6 ms. Sahilde kalan yük 9,5M LOD üçgeni, vadide 6,3M tam üçgen ve 12,7M gölge üçgeni. Malzeme temizliği artık güvenli, `Island.rtp` üzerinde henüz uygulanmadı.

## Sahne dolumu (24 Aralık)

- **Sıra:** `finish.py` → `props.py <klasör>` → `plants.py <klasör> [grup,grup]` → `lod.py`. `<klasör>` artık kalıcı: `E:/RayTrophi_projesi/island_project/plan`.
- `props.py`: Antigravity'nin `props.json` planı + `station.json` (istasyon binası, çatı, 48 m iskele, direk düzeltmesi, ışıklar). Yükseklik canlı araziden okunur, eğimde yakındaki düz yere kayar. Nesneler `P_` adıyla; `--redo=ad,ad` yalnız onları yeniler. Bina altını `footprints.json` ile bitkiden korur.
- `props.py` istasyonun içini de kurar (`interior.json`, 12 model, bina çerçevesinde yerel konum).
- `story.py <klasör> [tr|en]`: `story.json` görevini `game.objectives` (sıra ve kayıt noktası), `game.components` (etkileşim), `game.rules_v2` ve HUD olarak yazar. Sert düşüşte son kayıt noktasına döner.
- `sounds.py <blender.exe>` bir kez: sekiz mono döngü ses `island_project/assets/audio/` içine. `living.py <klasör>`: böcek, hayvan, kuş ve 13 `Island_*` ses kaynağı.
- `play.py <Island.rtp> <geçici klasör>`: Player'da görevi baştan sona dener.
- Doku pişirmesinden sonra `wear.apply` nesne başına ~40 sn (bütün doku önbelleğini yeniden okuyor). Yeni eşyayı pişirmeden ÖNCE ekle, ya da düzeltmeyi içeren derlemeyi bekle.
- `bake_rocks.py`: dokuz Megascans kaya, kütük ve dal (900–9.000 üçgen). `plants.py` bunları `stones`, `boulders`, `crags`, `litter` grupları olarak dağıtır.
- **Sıra eki:** `living.py` sonra `story.py` (sesleri başlatan kural orada; kaynak kimlikleri değişince yeniden çalıştır). Görev yazıları `hud.briefing`, ortada, koyu pano üstünde; kısa uyarılar `hud.toast`.
- **Ölçüm, sahne dolu, Player 1080p, 24 Aralık** (parantez: dolumdan önce): şelale 18,4 ms (17,8), sahil 24,3 (22,0), vadi 24,0 (21,5), istasyon 15,8 (14,6). En ağır: ana geçiş 8–12 ms, gölge haritası vadide 5,8 ms (13,3 M üçgen), ön derinlik 5,5 ms. CPU gölge kaydı 5–7 ms. Hayvan yoğunluğu sonradan artırıldı, bu tablo onu içermez.
- **Kalan:** gül çalısı (A15) ve harita/tabela dokuları (A16) Antigravity'de; Studio'da ses varlıkları dört kez içe aktarıldı (`Island_audio` 109 MB, silme komutu yok, oyunu etkilemez); hayvan ve böceklerin yakından görünüşü, seslerin düzeyi kulakla denenmedi; arazide yürüyüş baştan sona yeniden yapılmadı.
- **Görev yazıları sadeleşti (24 Aralık, sahneye HENÜZ uygulanmadı, resimle bakılmadı):** `story.py` artık tek katman: brifing açıkken resmin tamamı kararır, hedef yazısı ve kısa uyarılar gizlenir; hiçbir yazının kutusu yok, okunurluk konturla. Derlemeden sonra `story.py <plan> tr` + kayıt + Player'da pencere resmi.
- **Yön (kullanıcı):** istasyon eski askeri üsse dönüşüyor; çit, atık, patlayıcı sandık, NPC. Görevler panoda A17–A20. NPC kararı: önce yalnız dost (balıkçı, yürüyüşçü, istasyon görevlisi). Düz alan x -20…40, z -232…-153 (3.780 m²).
- **24 Aralık 12:35, kayıtlı sahne:** sade görev yazıları, hafif güller (`rose_light`, eskisi `assets/rose_full`), röle dolabı patika kenarında (-17,15, 221,3, -110,0; eskisi 3,4 m yukarıda dik setteydi, oyuncu kayıyordu). Yeni yerinde tuş DENENMEDİ.
- **ARAZİ ÖNERİSİ (kullanıcı kararı bekliyor):** `E:/height_maps/gaea/Height_map_4k.png` (4096, 16 bit, dallanan drenaj). Aday 1: piksel x 768–2815, y 1024–3071, tam ölçek 560 m, 2400 m kenar; kenara doğru yumuşak düşüş 420 m (r 560–1080 m + gürültü), deniz pencerenin yüzde 22'lik diliminin 8 m üstü. Kabaca 1,34 km² kara, en yüksek 205 m, ortanca eğim 24°. Boyama: `semantic` katmanlarında b ve a boş; `HydraulicErosion` wear/deposits/discharge, `SoilDepth`, `WetnessMap`, `SatMapColorRamp` + `SatMapOutput.strength`.

## BÜYÜK DÜNYA: vadi (24 Aralık, kullanıcı kararı; yukarıdaki arazi önerisinin yerini aldı)

Hedef: sahilde palmiye, ovada geniş yapraklılar, yamaçta çam ve ladin, uzun vadi, akan nehir, canlılar, patikalar, vadilere dolmuş kar. Eski `Island.rtp` DURUYOR, dokunulmadı.

- **Çalıştırma (Studio boş sahnede):** `compose.py <plan>` (Studio'suz, `base.r16`), sonra `WORLD=valley python scripts/island/world.py <plan>`; `<plan>` = `E:/RayTrophi_projesi/valley_project/plan`. `studio.py` artık `WORLD` ortam değişkeniyle ayar dosyası seçer (varsayılan `island`).
- **Zincir:** Gaea dokusu + planlı vadi → Lithology → HydraulicErosion → ThermalErosion → SurfaceRelief → SnowClimate → HeightOutput. Boya: FlowMask, SoilDepth, SlopeMask, kar → SurfaceComposer; çakıl yalnız akıntı > 0,5 (Remap); kum deniz seviyesinin 3,5 m üstüne kadar; SatMap gücü 0,6.
- **Ölçü:** 4096 örnek (1 m), kara 10,2 km², tepe 676 m; değerlendirme 37 sn; Studio dahil VRAM 5,1 GB. Kar arazinin %21'ine değiyor (deniz dahil), dik duvarda (47° üstü) tutunmuyor.
- **Dersler:** akıntı maskesi ham bağlanırsa arazinin %73'üne çakıl sızar ve doku döşemesi çizgi çizgi görünür. Yayımlanan maske adı `mask.<ad>`; `terrain.field_stats` parametresi `terrain`, `name` değil.
- **Kanallar düzeltildi (24 Aralık):** ilk kurulumda toprak, ıslaklık ve buz kanalları tam SIFIRDI, çünkü çimen girişi düz yerin hepsini istiyordu. Şimdi: GrassMask → çayır, kalan toprak; dere yatağı = havza birikimi (WatershedAnalysis, boğazları açar) + erozyonun oyduğu kanallar; dere kumu = erozyonun `deposits` çıktısı, düz ve 170 m altı; yosun ve taş döküntüsü 5. ve 6. yuvada. Maskeler çok dar aralıklı çıkıyor: bağlamadan önce `field_stats(histogram_bins)` ile ölç, `ranges` ile aç.
- **Kaya sertliği yalnız su erozyonuna gider (kullanıcı kararı).** Toprak, çimen, kabartma ya da renge bağlanırsa yamaçta bant çizgileri basar.
- **2026-12-24 15:40, NEHİRLER KURULDU ve kaydedildi.** 6 nehir: ana nehir 2,8 km (karlı dağ → güneybatı kıyısında şelale), iki kolu, güneydoğuda 20 m derin boğazlı nehir, kuzey ve güney dereleri. Yeniden açılınca su yatağında kaldı; kuru kalan yalnız uç noktalar (en çok 0,3 m).
  - Sıra: `world.py` → kaydet → `plan/ground.rthm` sil → `rivers.py` (Studio gerekmez) → `river_water.py` → kaydet. Ayar `valley.json` → `rivers`. Bitkiler için maske `mask.riverside`.
  - **24 Aralık 18:40, DERELER YENİDEN (kullanıcı: su çok aşağıda, kenarlar testere, akış izleri kopuk).** `rivers.py` artık bitmiş zemini yazar (`river_high` = `river_low`, yalnız erozyon DONDURULMUŞKEN geçerli): dar yarık yerine eğimli vadi, gürültü yok, kıyı geçişi bulanık, su yatağı doldurur (`fill_m`), 263 yan kol (69 km) nehre ya da denize kadar bağlı. Sıra: `rivers.py` → `trails.py` (Studio gerekmez, zemini `plan/river_ground.f32`'den alır, `ground_trails.rthm` artık kullanılmaz) → `river_water.py` → `trail_ground.py`. Yalnız suyu yeniden dökmek: `river_water.py <klasör> water`. `plan/ground.rthm` = nehirsiz donmuş zemin, SİLME. **Diken dersi:** iki kez yazılan son nokta su şeridini katlıyordu.
  - **ORMAN:** `valley_plants.py <klasör> build | masks | plant ad,ad`; ayar `valley.json` → `trees`, `plants`. Dere taşı `stream_rocks` rüzgârsız olmalı, yoksa su onu engel saymaz.
    - **DİKİLDİ, KAYITLI (2026-12-24 19:34):** 47.900 ağaç, 350 palmiye, 1,1 milyon çim, 80 bin çiçek, 90 bin eğrelti, 14 bin çalı (toplam 1,35 milyon). Zemin plana göre en çok 2 cm sapıyor.
    - Yaprak rengi `valley.json` → `trees` içindeki `leaf`, `tips`, `transmission`. Dokulu malzemede `base_color` çarpanı etkisizdir, rengi üreteçten değiştir. `masks` ~80 sn sürer, yarıda kesme (hesap bitmeden dikilirse eski maske kullanılır).
    - Ölçü, Studio ekran yakalama yolu, kare başına GPU: kumsal ~41 ms (28 M üçgen, ağaçlar yenilenmeden önce), ladin kuşağı ~59 ms (52 M üçgen; hedef 41 M aşılıyor). Yakındaki ağacı karta çevirmeyen yeni kural bunu artırıyor olabilir, ayrı ölçülmedi. Player'da ölçülmedi; ayrıntı ve gölge ayarı orada yapılacak.
    - Açık: palmiye yaprağı fazla yeşil (GLB dokusundan), patika dışında orman zemini seyrek, RT görünümü.
  - **KÖPRÜLER VE ÜS KONDU, KAYITLI (24 Aralık 20:30):** `valley_props.py <klasör> [--dry] [--redo=ad,ad|all]`, 57 nesne, 158 bin üçgen, adları `P_<ad>`. Köprü yeri `plan/trails.json`'dan, üs `base.json`'dan (patikadan 1,5 m uzağa kayar). Üç köprü göz hizasında bakıldı, doğru oturuyor. Yıpranma adı "concrete" YOK, beton için "stone". Açık: çelik köprünün beton ayağı da paslı (yıpranma nesnenin tamamına uygulanıyor), üs binaları yakından sade.
  - **KAR VE BİTKİ (kullanıcı: kar üstünde çam çok):** bitki maskeleri artık grafikte `SnowClimate` kar çıkışından düşülür (ağaç 0,15–0,5, alçak bitki 0,02–0,25; kaya ve kütük etkilenmez). Kar sınırı değişirse bitki yeniden dikilince uyar. Ladin alanının %71'i karın içindeydi; kardan çıkan ladinler kuytu vadi kıvrımlarına taşındı (7000). Boşluklar: çayır 550 bin, orman altı 450 bin, çiçek 220 bin. Kaydedildi, dokular pişirildi.
  - **SONRAKİ ADIM:** görevler, hayvanlar, dost NPC; Player maliyeti en son. River kits dalları kullanılmadı (kıymık boyunda). Studio 1680×945 vadi manzarası: ~50 M üçgen, ana geçiş ~42 ms, derinlik ön geçişi ~19 ms; Player'da ölçülmedi.
  - **YAPRAK (24 Aralık gece):** taç içi örtülme, RT ayna düzeltmesi, yeni parlama ve geçirgenlik kayıtlı; bkz. NEXT_BUILD_CHECKS "Yaprak derinliği". Shader denemesinde altı `material_preview_*` kopyasını değiştir ve Studio'yu YENİDEN AÇ; çalışırken değiştirilen dosya ekrana gelmedi.
  - **BELLEK (24 Aralık):** bkz. NEXT_BUILD_CHECKS "Bellek". Doku pişirme 885 yuva, ~11 dk, 12'si kalite sınırıyla ham kaldı.
  - **Tuzak:** GPU damla erozyonu her çalışmada biraz farklı (`terrain_hydraulic_droplet.comp`, kayan noktalı `atomicAdd` sırası) ve proje her açılışta yeniden hesaplar. Zeminin %95'i 0,3 m içinde, yer yer 1,3 m. Nehir bu yüzden mutlak yükseklikle (Min/Max) oyulur. **Bitki ve eşya dikmeden ÖNCE erozyon sonucu dondurulmalı** (`terrain.set_node_frozen`, düğüm 9 ve 10; YAPILDI ve kayıtlı).
  - Açık: kıyı çok düzgün kanal gibi (taş ve bitki gelecek), Player kare süresi ölçülmedi.
- **2026-12-24 akşam, EROZYON DONDURULDU, ÜS DÜZLÜĞÜ VE PATİKALAR KAYITLI.** Dondurulmuş arazi yeniden açılınca 16,7 M noktanın hiçbiri değişmedi; açılış 83 → 52 sn, tam hesap 43 → 11 sn; iki `.rtnf` toplam 671 MB.
  - `trails.py` (Studio gerekmez) → `trail_ground.py` (Studio açık, kaydetmez). Ayar `valley.json` → `trails`; `river_water.py` yeniden koşarsa `trail_ground.py` de koşmalı. Zemin değişirse önce `plan/ground_trails.rthm` silinir, ama patikalar İŞLENMEMİŞ bir kayıttan alınmalı (yedek: `valley_project/yedek_nehirli`, dondurulmamış; en doğrusu plan klasöründeki dosyayı saklamak).
  - Üs: (727, 114), 44,3 m, yarıçap 46 m, kanyon kenarı. Patikalar: doğu koyu kumsalı (1330, 570) → üs 938 m; üs → ana vadi 1119 m; vadi → karlı seyir noktası (−960, −560) 379 m, 1363 m yol, %26 eğim; üs → kuzeydoğu koyu 711 m. Plandan sapma ≤ 6 cm.
  - Üç köprü yeri `plan/trails.json` → `bridges` (konum, yükseklik, açıklık, yön); köprü modelleri KONMADI. Bitki için maskeler: `mask.trail`, `mask.riverside`.
  - Patika yüzeyi toprak katmanıdır (çimen maskesinden düşülür) + SatMap "Footpath"; plaj kumu denendi, pembe şerit gibi durdu. Karda patika kar altında kalır.
- **2026-12-24 14:20, RENKLER AÇIK (neon uyarısı geçersiz, düzeldi):** ada 14:08 exe'siyle kuruldu, kaydedildi, temiz açılışta doğru. Kullanıcı biçimi onayladı. Aynı oturumda ikinci kez hesaplama, yeni derlemeye kadar neon renk verir: ayar değiştirince Studio'yu yeniden aç. Watershed hâlâ 9976 hücrede yön döngüsü kesiyor (dere kopuklarının adayı). Sıradaki: nehir suyu.
- **2026-12-24, ŞEKİL DEĞİŞTİ:** ada artık `Height_map_4k.png`'nin kendi biçimi (kullanıcı seçti; planlı vadi çizimi söküldü). `compose.py` yalnız kıyıyı yapar: düzensiz kıyı çizgisi, geniş alçalma kuşağı, batı kütlesine geniş yükseltme. Ayar `valley.json` → `island`. 9,2 km², doruk x −1285 z −835, 619 m. Eski vadi yedeği: `valley_project/yedek_planli_vadi` (522 MB; kullanıcı yeni adayı onaylayınca silinmesini SOR). Bu bölümde eski vadinin koordinatları geçiyorsa geçersizdir.
- **Dereler (net.py ile bakıldı):** ana kol karlı dağdan güneybatı kıyısına iner, ağzın hemen üstünde kısa bir boşluk var; kuzeyde, doğuda ve güneyde ayrı dereler denize varıyor, doğu içindeki bir kol ortada kopuk. En derin kapalı çukur 2,6 m.
- **Yosun yalnız kayada:** yosun maskesi tek hücrelik çukurlara düşüp çayır ve kumda mürekkep lekesi gibi duruyordu; kaya eğimiyle çarpıldı. SatMap "Damp Hollows" aynı nedenle `concavity` yerine `valley` okur.
- **Açık:** çok yüksekten (1700 m) bakınca haritanın köşelerinde deniz üstünde kum rengi benekler. Taban orada 57 m derinde, arazi değil; çizim kaynaklı sanılıyor, araştırılmadı.
- **Dere ağı:** RiverNetwork + RiverBedCarve (havza ≥ 0,25 km²), kaynaktan denize kesintisiz. Havza düğümünde `flatEpsilon` 2e-7 olmalı; varsayılan 1e-5, 1 m hücrede %1,35 eğimi "düz" sayıp ağı sessizce koparıyordu.
- **Sert bloklar:** Lithology sertliği × Voronoi çatlak ağı → su ve kaya düşmesi. Moloz (yuva 6) = talus + duvardaki oyuklar. **Çeşitlilik:** `mask.stone` (750 m), `mask.tone` (340 m), `mask.earth` (çıplak toprak) → tarifte pas, bazalt, kireç, kil, turba, kuru ot.
- **Kabartma iki kademe:** `relief` 24 m, `crag` 9 m. Sertlik bağlı değilken düğüm 0,38 varsayar, genlik ona göre büyük yazıldı. Denizdeki ince çizgiler Studio ızgarasıdır, arazi değil.
- **SatMap:** adaya özel tarif `assets/terrain/satmap_presets/atlantic_valley.json` (iki kopya), 10 katman; kayada alfa 0,12, yani kaplamanın kendi rengi kalır.
- **`world_layers.py`** kaplamaları tek başına yeniden bağlar (saniyeler); düğüm değişikliği bütün zinciri yeniden hesaplar (~65–85 sn). Derleme gelene kadar her tam kurulumu TAZE Studio'da yap (beyaz SatMap hatası, artık malzemeler).
- **AÇIK:** kapalı çukurlar küçük (en derini 26 m, toplam 0,15 km²; rapordaki 75 m ara adım değeri); 28 m'ye kadar olanları havza düğümü açıyor. Nehir suyu, patika, üs düzlüğü, bitki, Player kare süresi YAPILMADI.
- **Sıra:** nehir ve gölet → üs düzlüğü (`terrain.sculpt` flatten IPC'de hazır) ve patika → kuşak kuşak bitki (kum palmiye, ova meşe/akçaağaç, 150 m üstü çam, 250–420 m ladin, üstü çıplak) → eşya, görev, canlılar → Player ölçümü (hedef 16 ms).
