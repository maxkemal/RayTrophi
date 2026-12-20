# Viewport merkezli çalışma alanı • UX1–UX5

18 Aralık 2026 · UX1–5 derlendi. Dış Studio IPC ve aktörlü kayıt / yeniden
açma geçti. Kullanıcı Studio görsel kontrolünü onayladı. **Studio UX1–5 kapandı.**
Sonraki çalışma [VFX kütüphanesi ve kart çeşitliliği](VFX_LIBRARY_DIVERSITY_PLAN.md).

İşaretler Studio kapsamındaki teslimi gösterir. Her panel genişliği, UI ölçeği
ve giriş aygıtı için ayrı ölçüm kaydı bulunmuyor. Player ve Android görsel
karşılaştırması platform testlerinde ele alınacak.

**Hedef** Kullanıcı viewport'ta seçtiği efektin oynatımını tek tıkla
kontrol edebilmeli, rengini ve boyutunu panel aramadan değiştirebilmeli.
Yeni efekt tasarımı alt editörde yapılmalı. [Genel UX yönü](TEMPLATE_HUB_UX_ROADMAP.md)
ve [mevcut VFX sözleşmesi](TRANSIENT_VFX.md) korunacak.

## Başlangıç durumu · UX1 öncesi

V1–V3 derlendi. RoadValley kopyasında 60 preset ve 88 katman, aktör CRUD,
dönüşüm, undo/redo, favori ve 12 etkin katman sınırı IPC testlerinden geçti.
Kullanıcı sürükleme, seçim ve boyutlandırmayı doğruladı. O aşamada aktörlü RTP kayıt turu
bekliyordu. Aktörler ortak saatle dönüyor, viewport ve taslak seçimi ayrı tutuluyordu.

## UX1 · Hızlı panel

- [x] Ortak aç/kapat, sabitle, boyut hatırlama ve odak davranışını küçük bir
  UI modülünde kur. İlk kullanıcı VFX. Diğer araçların panellerini şimdilik koru.
- [x] Tekrar tıklama ve kapatma düğmesi paneli gizler. Esc önce aktif işlemi
  iptal eder, ardından geçici paneli kapatır. Sabit panel seçim değişimini izler.
  Panel kapanınca viewport odağı geri gelir. Taslak korunur.
- [x] Var olan sol ray, sağ dock ve alt editörü kullan. Yeni kalıcı raf ekleme.
  N ve Tab kısayollarını, metin girişini, modal pencereleri ve gizmo odağını koru.

## UX2 · Ortak seçim ve oynatma

- [x] Viewport, Game Outliner ve FX Actor Inspector aynı aktör kimliğini izler.
  Kütüphane kartına bakmak aktör bağlantısını değiştirmez. Düzenleme kaynağını
  ve seçili aktörü açıkça göster. Kaydedilmemiş taslağı seçim değişiminde ezme.
- [x] Seçili aktör için viewport üzerinde küçük Play/Resume, Pause, Stop,
  Loop, renk ve Edit çubuğu göster. Ekran sınırlarına sığdır, gizmo ve seçimi engelleme.
- [x] Aktör başına zaman tut. Pause tam kareyi korur, Play kaldığı yerden
  sürdürür, Stop sıfıra döner ve çizimi durdurur. Loop kapalıyken tek oynatım
  sonunda durur. Hız değişince zaman sıçramaz. Başka aktör veya kütüphane
  önizlemesi etkilenmez. Oturum durumunu kalıcı ayarlardan ayır.

## UX3 · Sade Inspector ve yerel ayarlar

- [x] İlk görünümde oynatma, renk paleti/özel renk, boyut, parlaklık ve hız.
  Transform ve gelişmiş seçenekler katlanır. Hassas sayısal giriş, canlı
  geri bildirim, varsayılana dönme, sürükleme başına tek undo kaydı.
- [x] Aynı presetin iki örneği ayrı ayarlarla çalışır. Boyut mevcut ölçeği
  kullanır. Eğrileri ve kaynak preseti koru. Yalnız renk farkı için yeni kart
  çoğaltma. Mevcut kimlikleri silme. RGB/emisyon şu an portal ve plazmada,
  plazma aktör olarak desteklenmiyor. Desteksiz kontrolleri açıkça belirt.
- [x] Studio eski RTP varsayılanlarını korur. Yeni kalıcı ayarlar
  Studio kayıt/yükleme turunda doğrulandı.

## UX4 · Alt panel VFX Composer

- [x] Game Editors içinde VFX Library yanına Composer ekle. Edit seçili
  aktörün bağlı efektini açar. Dahili şablonu güvenli kopyala, proje presetinde
  ortak düzenlemenin kapsamını göster. Kopyayı bağlama açık bir işlem olsun.
- [x] New FX ile boş taslak veya şablon seçimi, adlandırma, katman ekleme,
  palet, zaman çizgisi, mevcut lifetime eğrileri, önizleme ve kaydet/iptal.
  Boş taslağı geçerli bir katman eklenene kadar kaydetme. Aynı veriyi kullanan
  eski Effects düzenleyicisini koru. Node Graph sonraki aşamada.

## UX4 ek kabul · Inspector → Curves

18 Aralık · Studio derlendi. Kullanıcı görsel kabulü tamamlandı. Katalog taramasında 60 kartta da ilk hedef Size multiplier.
Aurora Portal ile Curves aç, Color seç, bir anahtarı değiştir, tekrar Curves
aç. Aynı taslakta Color görünmeli ve preset sayısı artmamalı.

- Inspector üzerinden tek tıkla Composer açılır. Aynı aktörün kaydedilmemiş
  kopyası yeniden kullanılır. Bağlantı ve oynatma değişmez.
- Son düzenlenen katman ve kanal korunur. İlk açılışta etkin katmanda
  var olan eğri, yoksa Create curve gösterilir. Eğrisiz tek efekt yalnız
  açık oluşturma komutuyla katmanlı taslağa dönüşür.
- Dar ve geniş panelde fare ve klavye ile grafiğe ulaşma, tekrarlı açma,
  aktör değiştirme, iptal ve eskimiş bağlantı uyarısı kontrol edilir.

## UX5 · Viewport ile eşzamanlı zaman çubuğu

Kod ve çevrimdışı kontroller tamamlandı. Canlı kabul için Solar Rift ile
2,40 ve 2,70 saniyeye git. İkinci katman ilk konumda görünmemeli, ikincide
0,25 saniye yaşında olmalı. Eğri imleci katman başlangıcını ve ömrünü kullanır.

Inspector → Curves ile açılan kopya veya aktöre bağlı proje presetinde
**Follow actor** seçiliyse iki zaman çubuğu aynı aktörü gösterir. Aktör
kaydedilmiş presetini çizer. Kaydedilmemiş değişiklikleri kamera önünde
ayrı denemek için Follow actor seçimini kaldır. Başka aktör veya alakasız
bir taslak seçildiğinde yanlış aktöre zaman komutu gönderilmez.

Çubuğu veya eğri arka planını sürüklemek zamanı geçici olarak dondurur.
Bırakınca önceki oynatma kipine döner. Durdurulmuş aktör yeniden sıfırlanır.
Esc ve yarım kalan sürükleme eski konumu ve kipi geri getirir. Ctrl+tıklama
ile saniye girilebilir. −1 ve +1 düğmeleri duraklatıp efekt zamanında 1/60
saniye ilerler veya geri gider. Bu adım ekran hızından bağımsızdır.

Studio'da Playtest kapalıyken Python ve dış IPC aynı komutları kullanır.

```python
rt.game.effects("actor.seek", {"id": "vfx_1", "time_s": 2.7})
ipc.call("game.effects", operation="actor.step", config={"id": "vfx_1", "frames": -1})
```

Her ikisi de actor.playback yanıtını döndürür ve yalnız hedefi duraklatır.
time_s sonlu ve 0 ile duration_s arasında olmalıdır. frames yalnızca −1 veya
+1 tamsayısıdır. Son sınır son çizilebilir ana sabitlenir, Loop açıkken bile
adım diğer uca sarmaz. Hatalı değerlerde vfx_actor_invalid_time veya
vfx_actor_invalid_step, geçersiz alanlarda vfx_actor_invalid_fields döner.
Zaman komutları proje belgesine ve undo geçmişine girmez.

### Canlı kabul ölçütleri

- Seçili aktörün viewport çubuğu ve Composer aynı oynatma konumunu saniye
  cinsinden göstersin. Katman gecikmesi ve ömrü eğri imlecine yansısın.
- Her iki yüzeyde sürükleme, hassas sayı girişi ve kare adımı aynı aktörü
  konumlandırsın. Sürüklerken dondur, bırakınca önceki oynatma kipine dön.
  Esc önceki zamanı ve kipi geri getirsin. Stop, son kare ve Loop sınırlarını test et.
- Bağlı aktör ile bağımsız taslak önizlemesini açıkça ayır. Diğer aktörlerin
  saatine, undo geçmişine ve RTP verisine dokunma. Ortak zaman konumlandırma
  işlemini UI, rt.game.effects ve IPC game.effects üzerinden aynı servisle sun.
- İki farklı hızda aktör, gecikmeli katmanlar, seçim değişimi, klavye ve fare,
  dar/geniş panel ve desteklenen ölçeklerde imleç eşleşmesini doğrula.

## Uygulama ve kabul

Önce `AGENTS.md` ve koordinasyon panosunu oku. Başlangıç dosyaları
`src/UI/GameToolsUI.cpp`, `VfxActorUI.inl`, `VfxLibraryCards.inl`,
`VfxLibraryUI.h`, `GameDesignUI.cpp`, `VfxLayerEditor.inl`,
`src/Game/VfxActors.inl`, `VfxActorPlayback.inl`, `src/Api/VfxActorCommands.inl`.
Ana headerları mümkün olduğunca koru. Büyük dosyalara yalnız bağlantı ekle.
İşlemler UI, `rt.game.effects` ve IPC `game.effects` için aynı servisten geçsin.

- [x] İki aktörde bağımsız zaman, hız, loop, geçersiz değer reddi, seçim
  ve undo/redo testleri ekle. Mevcut VFX ve API denetimlerini çalıştır.
- [x] UX1–4 ilk x64 Release derlemesini kullanıcı aldı.
- [x] Curves ve UX5 x64 Release derlemesi.
- [x] `docs/dev/.captures/f12-copy/RoadValley.rtp` üzerinde dış IPC ve kayıt / yeniden açma.
- [x] Studio görsel kontrolü kullanıcı tarafından onaylandı.

## Uygulama ve komutlar · 18 Aralık

FX işareti, Outliner satırı veya Inspector düğmesi hızlı paneli açıp kapatır.
Pin sağ dock'a sabitler. Dock yoksa panel viewport kenarında kalır.
Edit alt editörde VFX Composer'ı açar. Dahili kart proje taslağına kopyalanır.
Save all presets ve Cancel all, Effects ile paylaşılan tüm taslakları kapsar.
Kayıt sonrası Link saved preset to selected actor düğmesi bağlantıyı değiştirir.
Proje presetini düzenlemek tüm bağlı aktörleri etkiler. RTP dosyasına yazmak
için ayrıca projeyi kaydet. Harici değişiklik algılanırsa kaydetme engellenir.

`rt.game.effects(operation, config)` ve IPC `game.effects` aynı işlemleri kullanır.
`actor.create` ve `actor.update` için isteğe bağlı kalıcı alanlar aşağıdadır.

| Alan | Aralık | Eski RTP varsayılanı |
|---|---|---|
| speed | 0.01–8 | 1 |
| brightness | 0–8 | 1 |
| tint | üç RGB bileşeni, her biri 0–1 | [1, 1, 1] |
| loop | boolean | true |

Boyut mevcut scale alanıdır. Portal katmanında renk ve parlaklık eğriden sonra
çarpılır. Beyaz kaynak paletini korur. Diğer katmanlar bu iki alanı yok sayar.
Değerler ortak yükleme ve düzenleme yolunda doğrulanır. Aralık veya tür hatası
`vfx_actor_invalid_settings` döndürür ve belge değişmez.

`actor.playback` boş config ile etkin aktörleri `playback[id]` altında
`state`, `time_s`, `duration_s` ve `portal` alanlarıyla döndürür.
Studio'da Playtest kapalıyken `actor.play`, `actor.pause`, `actor.stop`
yalnız `{"id":"vfx_1"}` alır ve aynı biçimi döndürür. Eksik veya devre dışı
aktör için `vfx_actor_missing_or_disabled` alınır. Durum playing, paused veya
stopped olabilir. Stop ve tek geçiş sonu zamanı sıfırlar. Etkinleştirme,
preset değiştirme, yükleme ve Playtest geçişi oynatımı baştan başlatır.
Oynatma komutları undo geçmişine veya RTP'ye yazılmaz. Player ve Android
aynı kalıcı ayarları simülasyon saatiyle okur. Düzenleme komutları Studio'ya aittir.

## Tek derleme sonrası kabul

1. Studio ve Player x64 Release artımlı derleme. Shader değişmedi.
2. Studio'da yalnız yukarıdaki RoadValley kopyası açık, Playtest ve kütüphane
   önizlemesi kapalıyken
   ayrı terminalde `python scripts/test/test_vfx_actors.py --live` ve ardından
   `python scripts/test/test_vfx_actor_playback.py --live` çalıştır.
3. Dar ve geniş görünümde desteklenen UI ölçeklerinde seçim, Pin, Esc,
   N/Tab, sayısal giriş, renk, gizmo ve sürükleme başına tek undo kontrolü yap.
   New FX ile boş kaydı engelle, katman ekle, önizle, iptal et. Dahili kartı
   kopyala, kaydet, açıkça bağla ve ikinci aktörün bağlantısını kontrol et.
4. İki farklı ayarlı aktörü kopyada kaydet. Yeniden açıp ayarları ve Player
   görünümünü karşılaştır. Android kabulünü ayrıca kaydet.

Çevrimdışı geçenler arasında API dilim denetimi, aktör ve oynatma kaynak
sözleşmeleri, 60 kartın şeması, renk denetimi, 5 ölçek ve 8 önbellek testi var.

18 Aralık · UX1–4 ilk derlemesinde dış Studio IPC ile iki `--live` testi geçti.
Aktör oluşturma, dönüşüm, seçim, çoğaltma, silme, bağımsız oynatma, hız,
duraklatma, tek geçiş sonu, renk ve parlaklık eğrileri, hatalı değer reddi
ve undo/redo doğrulandı. 60 kart kaynakla eşleşti. RTP SHA-256 değişmedi.

18 Aralık · UX5 derlemesinde iki canlı betik geçti. Seek, kare adımı, son
görünür an, farklı hızlarda iki aktör, gecikmeli katman, bağımsız kütüphane
önizlemesi, geçersiz değerler ve undo/redo sınandı. RoadValley test kopyasında
iki Aurora Portal ile project.save ve project.open başarılı oldu. Aktör ve
favori verileri hem diskte hem yeniden yüklenen sahnede kayıt öncesiyle eşleşti.
İkinci aktörün ölçeği 0,6, hızı 0,5, parlaklığı 1,6 ve döngüsü kapalıydı.
2,7 saniyede duraklatılmış oturum durumu kayda girmedi. Ana RTP SHA-256
özeti değişmedi. [Arşiv ölçümü](RTP_ARCHIVE.md) ayrıca kaydedildi.
