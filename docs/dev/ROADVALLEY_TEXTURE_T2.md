# RoadValley T2 · 17 Aralık 2026

## Kullanım

Windows Studio ve Player aynı kullanıcı hesabında varsayılan olarak
`%LOCALAPPDATA%\RayTrophi\TextureCache\v3` dizinini okur. İki uygulamaya da
aynı mutlak `RAYTROPHI_TEXTURE_CACHE` yolu verilirse doğrudan o dizin kullanılır.
Örneğin eski cache E: sürücüsündeyse ortak depoyu da E: üzerinde seçmek,
dosya sistemi desteklediğinde sabit bağlantı ile ikinci fiziksel kopyayı önler.
Sürücüler arasında ilk geçiş DDS baytlarını kopyalar. Eski kayıtlar kendiliğinden silinmez.
Clear Legacy Project Cache yalnız etkin projenin eski textures dizinini temizler.
Paylaşılan nesnelerin otomatik temizliği bu aşamada yok.

Studio'da kayıtlı projeyle File → Vulkan Texture Cache → Bake Texture Cache seçilir.
Açılışta ve Player'da okuma yapılır. Sıkıştırma yalnız açık bake isteğinde başlar.
Playtest veya sahne hazırlığı sırasında başlatma kilitlidir. Devam eden iki iş
tamamlanabilir, yeni işler bekler. Proje yolu değişirse kalan kuyruk bırakılır.

Python `rt.project.texture_bake()` ve `rt.project.texture_bake_status()` ile
IPC `project.texture_bake` ve `project.texture_bake_status` aynı servisi çağırır.
Başlatma asenkrondur. Ana döngüye dönüp sonraki karelerde durum sorgulanır.
Başlatma hataları `playtest_locked`, `bake_busy`, `project_unsaved`, `empty_queue`.
Durum alanları `running, locked, done, total, reused, migrated, built, failed,
project_changed`. Sayılar doku nesnesi, rol ve renk uzayı birleşimlerini gösterir.
Başarısız girdinin nedeni Studio günlüğündedir. Başarısızlıkta kaynak korunur.

## Veri ve geçiş

SHA-256 anahtarı RGBA8 piksellerini, boyutları, doku rolünü, DXGI biçimini,
kanalı, sRGB seçimini, DirectXTex sürümünü, BC shader baytlarını ve mip/kalite
reçetesini kapsar. Dosya yolu ve tarih yalnız eski eşleme için kullanılır.
Yeni nesneler `<ilk iki karakter>/<anahtar>.dds` yolunda tutulur. Yan dosya
`.dds.sha256` ASCII anahtar ve tüm DDS baytlarının SHA-256 özetidir.
Yazar anahtar başına kilit alır. Geçici DDS ve özet ayrı ayrı atomik yayımlanır.
Eksik çift veya değişmiş veri geçersiz sayılır. Player kaynağa döner.

Eski kayıtta kaynak özeti yoktur. İlk geçişte özgün proje anahtarı,
tam mip zinciri ve açılmış temel seviyenin ilgili kanalları kontrol edilir.
Renk veya veri kanallarında RMS sınırı 10, BC7 alfada 4 bayt değeridir.
Bu yaklaşık bir eşlemedir. Küçük farkların eski sıkıştırma kaybından ayırt
edilmesi garanti edilemez. Kaydedilmemiş piksel değişiklikleri eski eşlemeyi
kullanmaz. İlk eşlemeden sonra eski DDS yanındaki `.v3` dosyası başka bir
içerik anahtarına tekrar aktarımı engeller. Yeni nesneler tam özetle aranır.
Android mevcut kaynak yolunda kalır.

## Kabul

- Çevrimdışı taramada RoadValley için 407 DDS tam zincirli bulundu.
  143 BC4, 92 BC5, 169 BC7 sRGB, 3 BC7 lineer. Bayt düzeyinde 322 farklı dosya.
  Bu değerler ilk bake sonucundaki aktarım sayısını öngörmez.
- x64 Release Studio ve Player derlendikten sonra orijinal projede ilk bake
  sayaçlarını kaydet. Aynı sahnede ikinci kez çalıştır. Başarılı girdilerde
  `built=0` ve `migrated=0` beklenir. Kalite reddi veya yazma hatası tekrar denenir.
- `python -B scripts/test/texture_cache_audit.py` çıktısında `invalid=0` ve
  sıfırdan fazla geçerli nesne beklenir. Ayrı bir test projesinde bir dokuyu
  değiştirip yalnız ilgili varyantların değiştiğini kontrol et.
- Player'da aynı kullanıcı ve depo ile 64 yuva, sıfır taşma ve görsel karşılaştırma yap.

## Canlı ölçüm · 17 Aralık 2026

Asıl RoadValley, Studio x64 Release, boş ortak depo, aynı oturumda iki IPC isteği.
Süreler istekten tamamlanmanın gözlenmesine kadar geçen duvar saatidir.

| Geçiş | Süre | İş | Aktarılan | Yeniden kullanılan | Yeni DDS | Hata |
|---|---:|---:|---:|---:|---:|---:|
| İlk | 160,923 sn | 425 | 309 | 62 | 16 | 38 |
| İkinci | 133,810 sn | 425 | 0 | 387 | 0 | 38 |

İkinci geçişte 676 ortak dosyanın boyutu ve yazma zamanı değişmedi.
338 DDS ve SHA-256 çifti geçerli, 595.188.668 bayt DDS. 136 BC4, 85 BC5,
114 BC7 sRGB, 3 BC7 lineer. 334 farklı DDS içeriğinin 318'i eski depoyla
birebir eşleşti. E: üzerinde eski dosyalar korundu, yeni depo C: üzerinde.

Her turda 36 eski geçiş kaydının geçici yolu Windows sınırını aştı.
Ortak nesne bu kayıttan önce yayımlandığı için sayaçlar aktarım sayısını
eksik gösterebilir. İki BC7 kalite reddi relay_wild_grass.png ve
vmcobd0ja_albedo.png kaynaklarını korudu. Her iki geçişte 424/425 sırasında
Windows bekleme zinciri aynı 256×256 BC7 nesnesinin yazıcı kilidini gösterdi.
İkinci geçişte 24,135 sn anında 424 iş tamamlanmıştı.

Ölçüm sonrası kaynakta genişletilmiş Win32 kayıt yolları ve doğrulanmış
nesneler için kilitsiz okuma eklendi. Bekleyen yazar 100 ms arayla yayımlanmış
nesneyi kontrol eder. Aynı uzunlukta 36 geçici yolun hepsi genişletilmiş
biçimde yazılıp yeniden adlandırıldı.

### Düzeltme sonrası · Studio x64 Release 01.17.24

Ortak depo doluyken asıl RoadValley projesinde iki IPC geçişi yapıldı.
İlk kurulum ve boş depodan aktarım bu ölçüme dahil değildir.

| Geçiş | Süre | 424 → 425 gözlenen süre | Yeniden kullanılan | Aktarılan | Yeni DDS | Kalite reddi |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 9,122 sn | 80 ms | 423 | 0 | 0 | 2 |
| 2 | 13,845 sn | 63 ms | 423 | 0 | 0 | 2 |

Son işin süresi IPC örnekleri arasındaki farktır. Önceki 133,810 sn olan
dolu depo geçişine göre süre %89,7–93,2 azaldı. İlk turdan sonra 369 eski
geçiş kaydı 405'e çıktı. Ölçüm istemcisinde de genişletilmiş yol kullanarak
405 kaydın tamamının ortak bir DDS'e işaret ettiği doğrulandı. İkinci turda
676 ortak dosyanın boyut ve yazma zamanı değişmedi. 338 DDS'in tümü SHA-256,
biçim ve tam mip denetimini geçti. Aynı iki BC7 kalite reddi her turda tekrar
denendi ve kaynak görüntüler korundu. Bu test Studio ile sınırlıdır.

## T3 için kayıt önerisi

Studio'da ayrı bir “Player için kaydet” komutu hedef platforma göre yeni bir
RTP kopyası üretir. Düzenleme projesinin yolunu veya BIN dosyasını değiştirmez.
PC kopyasında her gerekli varyant bir kez BIN içine yazılır. Tüm tüketicileri
karşılanan dokunun PNG/JPG verisi çıkarılır. Eksik varyant, özel kanal, CPU piksel
ihtiyacı veya kalite reddi varsa gerekli kaynak korunur. Player yerleşik DDS
bloklarını doğrudan okur. Bağımsız dizinde boş cache ile açılış, desteklenmeyen
cihaz geri dönüşü ve Android varyantı doğrulanmadan kaynaklar çıkarılmaz.
Bu kayıt biçimi T2 kapsamında uygulanmadı.
