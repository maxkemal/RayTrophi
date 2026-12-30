# KAT-1 | Dıştan içe gerçek kapalı kas katmanı

**Durum: 2 deneme, arka bacak/kalça KISMİ (teknik ve görsel FAIL).** Paketin 6. maddesi gereği bütün ata geçilmedi. KAS-2 başlamadı. Mevcut ayrıntı kasları, AĞ-1 ve deri yolu değiştirilmedi.

## Yeni yöntem

- `scripts/character/muscle_layer.py`: AĞ-1 `body_topology.make` gerçek 23.770 köşeli / 23.768 dörtgenli oyun ağını okur. Sol arka bacak ve kalça yüzlerini seçer, yansıma ile iki taraf üretir. Kasların üretim ağı **voksel değildir**; ortak AĞ-1 yüzey köşelerinden iç/dış normal kolonları ve kapalı dörtgen kabuk çıkarılır. Bone meshes mevcut iskelet üreticisinden okunur; kas ağında voksel/implicit grid yok.
- `anatomy/horse.json` yalnız ilave `layer_settings` (deri 2,5 mm + yağ 5 mm, ölçülmemiş yaklaşık ayar), mevcut dış gruplarda `layer_guide` ve `layer_width_mm`. Hedef hacim mevcut ayrıntı kaslarının grup üyeleri toplamı, yeni hacim uydurulmadı; kaynak önceki Payne et al. [Tablo 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC1571521/). Derin dolgu mesh üretilmez, mevcut hedef hacim, \`rigid_role\` ve her pozun doğrudan femur kemik matrisi \`state["fillers"]\` metadata olarak taşınır; görüntüde dolgu mesh yoktur.
- Tutunma çizgilerinin deriye izdüşümü ve veri lif rehberleri ile gerçek yüz komşuluk grafiğinde geodezik bölgeleme; her seçilmiş dış dörtgenin tek sahibi vardır. Ayrı adacıklar birleşen yüz komşusuna atanır. Dış sınır köşesi ortak, teğetsel düzeltme en çok 3 mm; kalınlık sınırda sıfıra yakın, geniş ortada. İçe yönelen kolon gerçek üçgen BVH ile karşı deri ve kemik yüzeyine sınırlandırılır; işaretli iskelet yakınında kassız yüzler bırakılır. Kemik çıkıntısında eski deriyi yeniden şekillendirme yapılmadı.
- Gerçek kapalı kabuk hacmi yönlü üçgen toplamıyla ikiye bölünerek çözülür; iç kapasite yetmezse yalnız dış normal alanı büyür. Kemiğe değen isimli kolonlar seçilerek iç kabuk bağlantısı gerçek kemiğe uzatılır. Bütün anatomik bağlanma çizgisi henüz karşılanmadı. Kasılma, bağlanma yolu pozlu uzunluk oranı ve bağımsız 0–1 efor alanı; tepe lif yönü boyunca değişir, ortak sınır değişmez; hacim yeniden çözülür.
- `scripts/test/check_muscle_layer.py`: öz sınama (kapalı küp, gerçek ray vuruşu, açık kabuk, 18 ayrı FAIL girdisi), gerçek yayımlanan kabuklar, gerçek kemik/komşu yüz derinliği ve mevcut `body_cage.subdivide` ile tek CC seviyesinden sonra yüz açısı. Tek CC yalnız ölçüm için, 19.632 üçgenli gerçek kas mesh bütçesine eklenmedi.

### İki deneme

1. Geodezik yüz sahipliği, normal kolon ve kapalı kabuk. 20.248 üçgen iki yan; test 12,68 sn; 8/8 tek parça, açık/çok yüzlü 0, ayna 0. TFL dar alan %15,73 hacim sapması ve 191 mm dış büyüme, SM 126 mm; gerçek girişim istirahat 9,09 mm kemik / 8,02 mm komşu, dörtnal 12,20 / 34,91 mm; grup max CC P95 105,68°, fiziksel tutunma yok. 
2. Yüz sahipliğini **gerçek alan** ile hacim kapasitesine göre denge, ortak normalleri yumuşatma, yüz merkezi ve köşe BVH kemik sınırı, iç/dış eğrilik kolon sınırı, dış kalınlığı ayrı yumuşak profil, isimli kemik ray tutunmaları. 8/8 hacim eşikte, rest doku girişimi ciddi düştü ve 26 bağlantı örneği kemiğe gerçek ulaştı; hareketli girişim/açı/efor kapıları kaldı. **Üçüncü geometri denemesi yok.**

## Son gerçek kabul (sol taraf, dinlenme/dörtnal 23/48)

`python -B scripts/test/check_muscle_layer.py --self-test` PASS.  
`python -B scripts/test/check_muscle_layer.py`: son yalnız-ölçüm tekrarında **14,968 sn** (≤60 sn PASS); aynı ikinci geometriyi ve aynı hacim/kemik/komşu değerlerini tekrar verdi. İlk ikinci aday `--out .../compare.npz` ile 19,034 sn. FAIL teknik kabul.

| Ölçüm | Sonuç / sınır |
|---|---|
| Kapalı fiziksel hacim, tüm 8 grup | en büyük dinlenme sapması %0,00000638, ≤%10 PASS |
| Poz hacmi dinlenmeye göre | en büyük fark %0,00001244, ≤%3 PASS |
| Efor hacmi dinlenmeye göre | en büyük fark %0,00001007, ≤%3 PASS |
| Kemiğe giriş | **1,308 mm** TFL–coxa rest; **12,703 mm** gastrocnemius–calcaneus dörtnal (≤1 FAIL) |
| Örneklenen komşu girişimi | 0,101 mm calf front–BF rest; **22,796 mm** ST–SM dörtnal (ortak kolonlar hareketli pozda kesişebiliyor; tasarım FAIL) |
| Açık / çok yüzlü kenar | 0 / 0 |
| En çok bağlı bileşen | 1 (8/8 grup tek kapalı) |
| Paylaşılan sınır dış konumu | 0 mm fark; ancak ileride iç hacim kesişmediği anlamına gelmiyor |
| Tek CC seviye global komşu dörtgen yüz P95 | **44,277°** (üçgen P95 26,992°), ≤8° FAIL |
| Grup P95'lerinin en büyüğü | **127,568°** TFL |
| Ayna | tam double yansıma 0 mm; float32 karşılaştırma NPZ yuvarlama 0,000066 mm |
| Efor tepe değişimi (min) | **2,297 mm gastrocnemius**, >3 mm FAIL (7/8 grup geçti) |
| İzole komşu efor tepe değişimi | 0 mm, <1 PASS |
| Gerçek isimli kemik yüzüne ≤1 mm ulaşan tutunma | 8/8 grup en az bir temas, 26/62 örnek (maks mesafe 0,300 mm); tüm anatomik çizgi tamamlanmadı |
| Dış dörtgen ters yüz (rapor, sol taraf) | rest 1, dörtnal 6 (SM 3 / quad 3 hareket); KAS-2 kapısı değil |
| Gerçek kas CPU mesh | **19.632 üçgen** iki taraf, 9.844 köşe; 2.005 sol yüz, 278 sol yüz kassız |
| Bütün at bütçe projeksiyonu | 4,896 üçgen/atanan dış dörtgen (iki taraf toplamında); tüm 23.768 yüz aynı oranla 116.363 üçgen olur. ≤100k için en fazla ~20.425 dörtgen (%85,9) seçilmeli veya iç ağ seyreltilmeli. Bütün at çözülmedi, bütçenin bütünü PASS iddiası yok. |
| Dinlenme/poz doğrulama örneği | 14.738 / 14.738 gerçek üçgen köşe ve merkez; içeride kararı gerçek üçgen ışın paritesi, yüz uzaklığı yakın aday gerçek üçgenler. Sürekli bütün üçgen kesişimlerinin matematiksel ispatı değildir. |

**Kas açık/kapalı gövde farkı:** kapalı = AĞ-1 gri deri; açık = gerçek kas dış konumuna deri+yağ ofseti geri eklenmiş karşılık (ortak teğetsel düzeltme ve gerekli dışa büyüme dahil). Sol yüz P95 / maksimum. Bu sonuçlar kasın gerçekten gövdeyi itip itmediğini gösterir, görsel doğru olduğu anlamına gelmez.

| Kas grubu | Hedef cm³ | Açık/kapalı P95 / maks mm | Efor tepe mm | CC quad açı P95 | Kemik temas / yazılmış site | İki taraf üçgen |
|---|---:|---:|---:|---:|---:|---:|
| Gluteus medius | 7520 | 40,00 / 42,96 | 7,46 | 24,56° | 5/9 | 2360 |
| Gluteus TFL | 1840 | 3,00 / 3,00 | 14,33 | 127,57° | 3/7 | 928 |
| Biceps femoris | 6950 | 69,30 / 80,56 | 8,89 | 44,98° | 3/10 | 4368 |
| Semitendinosus | 3870 | 82,75 / 88,36 | 6,40 | 25,26° | 3/7 | 2248 |
| Semimembranosus | 3360 | 55,08 / 65,71 | 6,83 | 42,58° | 1/6 | 3648 |
| Quadriceps | 5620 | 83,55 / 112,70 | 10,24 | 73,21° | 5/8 | 1936 |
| Gastrocnemius | 1430 | 69,66 / 84,79 | **2,30** | 68,63° | 3/7 | 2400 |
| Baldır önü | 843,51 | 55,32 / 62,79 | 4,86 | 36,62° | 3/8 | 1744 |

TFL dinlenmede 1840 cm³ hacmi tamamen içe sığdırdı: 3 mm fark yalnız sınırın teğetsel düzeltilmesi, **dış kas katkısı rest 0 mm**; efor 14,33 mm olduğu için dinamik katkı var. BF/ST/quad/gastro gibi geniş kalınlık farkları gerçek fiziksel hacimden kaynaklanır, ancak dar bölgeleme ve konservatif iç kolon kapasiteleri hacmi dışa zorlamıştır. Özellikle ön/yan quad ve alt baldırdaki 60–113 mm şişkinlikler anatomik doğruluk değil; dıştan-içe çözümün bu halde katı kapaklar/kırık görünümle hacim sığdırabildiğini gösterir. Kullanıcının gövdeyi kasa uydurma kararı anatomik doğru katman için geçerli; bu yanlış şekle göre deriyi büyütmek doğru olmaz.

## Üç gerçek karşılaştırma görüntüsü — teknik/görsel FAIL

- `docs/dev/.captures/kat1_review/side.png`
- `docs/dev/.captures/kat1_review/rear.png`
- `docs/dev/.captures/kat1_review/oblique.png`

Renderer tam aynı test geometri arşivi `docs/dev/.captures/kat1_review/compare.npz` kullandı: kas 9.844×3 float32 metre, 19.632×3 int32 triangle; grup kimliği 19.632, isim 8; sağ panel AĞ-1 23.770×3 ve 47.536×3 derinin üçgenleri. Sol panel yalnız üretilen arka kas katmanı, sağ panel tam gri AĞ-1; üç kamerada aynı ölçek, rest. Üst sağrı önceki KAS-1B ayrı şişkin yatay parçalardan daha çok gövde konturuna oturuyor; fakat renk sınırları merdivenli, çapraz iç yüz ve kalça-diz ile alt baldır kapakları kırık taş gibi. Arka orta açıklık ve dışa taşan genişlik sürüyor. Gerçek [UMN lateral](https://open.lib.umn.edu/app/uploads/sites/549/2021/10/image1-2.jpeg) ve [posterior veteriner çizimi](https://horsesidevetguide.com/hsvg/OnlineDatabase/media/1005.correction%20.png) ile karşılaştırıldığında sürekli yuvarlak sağrı ve akışkan hamstring yüzleri eksik. Üst ön kesim açık görüntü arka-bölge kapsamından, her kas grubu topolojik olarak kapalıdır. İnceleme dosyaları git dışı; yalnız kullanıcı incelemesi, kabul değil.

C++/commit/fiziksel deri değişikliği, `horse_body.json` kemik/hacim, rig hareket ve İSK-1/H-4 dosyaları değiştirilmedi. Sonuç FAIL olduğundan bütün ata otomatik geçilmedi.

Son bağımsız doğrulama: `check_muscle_layer.py --self-test` PASS (18 ret), tam test 15,353 sn, aynı ölçüler; çıkış 1: kemik rest/poz, hareketli kolon kesişmesi, tek CC dörtgen açı, izole gastro eforu. Yerel 6.3 ajan yalnız karşılaştırma çizicisini yazdı, öztest geçti; üç PNG gerçek NPZ üzerinden bağımsız çalıştırılıp incelendi.
