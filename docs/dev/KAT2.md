# KAT-2 — 1. aşama / kas haritası

**30 Aralık 2026 — Sayısal harita testi PASS; görsel kabul BEKLİYOR.** KAT-2'nin
katman aşaması ve KAS-2 başlatılmadı. Ayrı görev AĞ-2'nin dosyalarına dokunulmadı.

## Uygulama

- \`RayTrophiStudio/assets/characters/anatomy/horse_muscle_map.json\`: 8 arka
  ve 12 gövde dış kas grubu. Her grup elle yazılmış bir kapalı eğri; düğümler
  kemik/eklem dinlenme koordinatına göre mm cinsinden. TC, TR, TI, KD, PA, TT,
  CA ve gövde tutunmaları paket tablosuna, \`horse_surface.json\`,
  \`anatomy/horse_body.json\` ve \`anatomy/horse.json\` verilerine dayanır.
- \`scripts/character/muscle_map.py\`: periyodik kübik eğri, 192 örnekle
  işaretli mesafe, yan/arka/iç görünümden gerçek deri üçgenlerine ışınla
  görünürlük; kenarda smoothstep. 8 ek kassız işaret eğrisi ve yön/bölgeyle
  tanımlı karın altı maskesi. Bir tarafta çözüm ve X aynası. Son yumuşak
  ağırlıklar köşe başına, poz başına tekrar etiketleme yok.
- Otomatik geodezik bölme, en yakın kas seçimi, yüz kenarıyla sınır çizme,
  topoloji veya konum değişikliği yok. Farklı bakışların izdüşümleri ham
  düzeyde sol tarafta 252 köşede çakışıyor; veriyle açıkça verilen
  öncelik sırasına göre önceki eğrinin **işaretli alanı** sonraki eğriden
  çıkarılıyor. Ağırlık alanında 0 birden çok pozitif grup. Bu, sürekli
  eğrilerden elde edilmiş köşe alanıdır; iki ayrı renkte komşu köşeler
  aynı yüzü paylaşabilir (530 dörtgen). Üçgen içi enterpolasyon bu
  yüzlerde grili renk geçişi verir; pikselde tam analitik maske değildir.
- İlk taslakta iki ön kol grubunda birer tek köşe ada vardı; elle
  yazılmış düğümlerle daraltılarak giderildi. SM iç bakışında yandan
  görünürlüğe gerçek ışın mesafesi ile içe bakan normal şartı kondu.
  Düzeltme geodezik doldurma veya bağlı bileşen silme değildir.
- İlk görüntülerde masseter üst sınırı göze uzanıyordu. Kemik yerel
  eğrisi doğal yanak/mandibula alanına geri çekildi: sol 542 -> 35
  köşe, ağırlıklı alan 453,62 -> 181,26 cm²; en yakın pozitif köşenin
  göz merkezinden yatay/düşey izdüşüm mesafesi 64,34 mm, veri göz
  yarıçapı 27 mm; net açıklık 37,34 mm. Bu köşe ölçüsüdür, tüm
  sürekli eriyen piksel rengi için ayrı anatomik kabul iddiası değil.

## Pişirme çıktısı ve orijinal referans

AĞ-1 **orijinal** oyun ağı: 23.770 köşe, 23.768 dörtgen, 47.536 üçgen.
AĞ-2 yürütülürken haritayı yeniden orijinal referans üzerinde pişirmek
için AĞ-1 koordinat+üçgen dizileri
\`docs/dev/.captures/kat2_review/ag1_reference.npz\` içine ayrı sabitlendi.
Bu dosya ile son \`map.npz\` konumları/topolojisi bit düzeyinde aynı.
Çıktı alanları: points [m], triangles, colors [0,1], groups, weights,
owner. Yeni bir deri ağında aynı analitik eğriler yeniden izdüşürülmelidir;
bu ikili veri eski AĞ-1'e aittir, AĞ-2'ye aktarılmış gibi sunulmaz.

Komutlar:

\`\`\`powershell
python -B scripts/character/muscle_map.py --reference docs/dev/.captures/kat2_review/ag1_reference.npz --out docs/dev/.captures/kat2_review/map.npz
python -B scripts/test/check_muscle_map.py --self-test
python -B scripts/test/check_muscle_map.py --npz docs/dev/.captures/kat2_review/map.npz --reference docs/dev/.captures/kat2_review/ag1_reference.npz
\`\`\`

## Ölçüm (son, masseter düzeltmesi dahil)

**PASS KAT-2 MAP — 20/20 grup tek bileşen/yan, çakışan köşe 0, karın 0/792 yüz, kassız işaret 0/210 köşe, ayna 0, eğri kesişimi 0, kapanış teğeti hatası 0, SM dış görünür köşe 0, göz açıklığı 37,34 mm, referans farkı 0, 2,41 sn.**
Self-test PASS (işaretli mesafe, yumuşak kenar, örtüşme ve 17 hata enjeksiyonu).
Dışa verilen ağırlık/RGB ile sabitlenmiş ağdan yeniden hesaplanan alan farkı
0. Sonuçlar orijinal dörtgen kenar grafında ölçülür; boş, kopuk grup yok.
Periyodik eğrinin örnek teğet yönünde en büyük dönüş 19,37°; kapanış
kesintisizdir. Eğrinin matematiksel yumuşaklığı, seyrek oyun ağı üzerinde
çizilen sınırın görsel yumuşaklığıyla aynı değildir.

| Grup | Sol pozitif köşe | Ağırlıklı sol alan cm² |
|---|---:|---:|
| gluteus medius | 241 | 1147,76 |
| gluteus superficialis + TFL | 36 | 291,18 |
| biceps femoris | 181 | 872,27 |
| semitendinosus | 203 | 374,11 |
| semimembranosus | 73 | 162,63 |
| quadriceps | 17 | 53,45 |
| gastrocnemius | 127 | 302,18 |
| baldır önü | 93 | 242,88 |
| masseter | 35 | 181,26 |
| back long | 119 | 1063,46 |
| trapezius | 150 | 582,37 |
| brachiocephalicus | 253 | 805,00 |
| deltoid/scapula | 87 | 586,71 |
| neck side | 260 | 979,34 |
| triceps | 73 | 599,70 |
| pectoral | 118 | 381,40 |
| latissimus | 110 | 1123,43 |
| abdomen side | 56 | 674,38 |
| forearm cranial | 126 | 258,24 |
| forearm caudal | 130 | 188,81 |

Pozitif boyalı 4.914 köşe (iki taraf); bir köşesi boyalı olan yüzlerin
toplam alanı %50,34, ağırlıklı toplam alan %40,40. Geri kalan alan gri
ve haritasız; başın kas dışı yüzleri, tırnaklar, kuyruk, karın altı vb.
gri alanların tamamının kasla dolması hedeflenmemiştir. Anatomik tam
yüzey kapsamı bu yüzdelerden kanıtlanmaz.

## Görsel inceleme

Gerçek ölçülen AĞ-1 haritası, köşe normalli yumuşak gölge, gri deri üzerine
renkli ağırlık; git dışı:

- \`docs/dev/.captures/kat2_review/map_side.png\`
- \`docs/dev/.captures/kat2_review/map_rear.png\`
- \`docs/dev/.captures/kat2_review/map_oblique.png\`
- \`docs/dev/.captures/kat2_review/map_inner.png\`

Bağımsız görsel kontrolde yüzlerden oluşan kaba gölge yerine yumuşak
köşe normalleri doğru çalışıyor; ancak düşük yoğunlukta oyun ağının
renk geçiş sınırları **gözle görülür tırtıklı**. İlk görüntüde göz
üstüne taşan masseter düzeltildi (ölçüm yukarıda); yeniden üretilen dört
PNG'de gözün boya dışında olduğu da görsel olarak doğrulandı. İç bacak
incelemesinde yalnız gerçek öne bakan medial bacak yüzleri ve kesit
silüeti görünür; arka yüz gizli, yapay kesit kapağı eklenmedi. Sınırları yalnız
periyodik eğri PASS diye görsel kabul saymıyoruz. Sürekli eğrinin daha
düzgün piksel/yüksek ağ gösterimi sonraki onay/düzen gerektirir.
Kullanıcı inceleme onayı olmadan KAT-2 2. aşama başlamaz.

Bağımsız son doğrulama: pinli MAP testi 2,856 sn PASS, 17 hata kapısı öztest PASS; map ve AĞ-2 before NPZ konum/üçgenleri bit-eşit. Yerel 6.3 ajan smooth çiziciyi iki küçük turda yazıp sınadı; 4 PNG gerçek son veriden yeniden çizildi.
