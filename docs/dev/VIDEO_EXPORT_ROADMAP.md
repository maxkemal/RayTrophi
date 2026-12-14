# Sesli video dışa aktarma yol haritası

## Hedef

Studio'da tek işlemle H.264 görüntü ve AAC ses içeren bir MP4 üretmek.
İlk uyumluluk hedefi Windows Studio'dan çıkan dosyanın Android Player'da
oynatılması. Aşağıdaki dışa aktarma işlemleri öneridir.

## Bugün çalışan parçalar

- `rtapi::renderSequence()` kare dizisini başlatır. Ana döngü son görüntü
  işlemlerinin ardından PNG yazar. `sequenceStatus()` ve `cancelSequence()`
  ile ilerleme ve iptal yönetilir. Aynı anda tek kare ve dizi işi başlatılamaz.
- `audio::AudioOfflineJob` zaman çizelgesindeki sesleri 48 kHz stereo
  float32 WAV olarak üretir. Başlangıç karesi, hariç tutulan son kare ve
  kesirli FPS alır. Geçici dosyayı işlem bitince hedefe taşır.
- Windows'ta kısa MP4 materyalleri [Source Reader](https://learn.microsoft.com/en-us/windows/win32/medfound/source-reader)
  ile sessiz oynatılıyor. Kamera görüntüsü açık Player önizlemesinden geliyor.
  Android Player'da bu iki materyal kaynağı henüz desteklenmiyor.

## Ortak iş ve zaman hesabı

`VideoExportJob` kare aralığını, çözünürlüğü, FPS pay ve paydasını, renk
ayarlarını, ses seçimini ve hedefi bir kez alır. İlk sürüm mevcut PNG ve WAV
çıktılarını kullanır. Kodlama başarısız olursa kullanıcı aynı kareleri yeniden
render almadan paketleyebilir. Sonraki aşamada bellek sınırı olan bir kuyrukla
kareler doğrudan kodlayıcıya gönderilebilir.

İlk kareye sıfır zamanı ver. Çıktıdaki i numaralı karenin saniye cinsinden
zamanı `i * fps_den / fps_num` olur. Kaynak ses sınırlarını `AudioOfflineJob`
ile aynı mutlak kare hesabından al. İlk örnek konumunu çıkararak sesi sıfıra
taşı. Son kare dahil seçildiyse ses işine bitiş olarak bir fazlasını gönder.
Her kareyi bağımsız hesaplamak kesirli FPS'te yuvarlama hatasının birikmesini önler.
İlk sürüm yalnız zaman çizelgesi miksini kapsar. Canlı mikrofon ve oyun sırasında
tetiklenen sesler ayrıca tasarlanmalı.

## Platformlar

| Ortam | Önerilen ilk adım | Kabul koşulu |
|---|---|---|
| Windows Studio | [Media Foundation Sink Writer](https://learn.microsoft.com/en-us/windows/win32/medfound/tutorial--using-the-sink-writer-to-encode-video) ve [MP4 kapsayıcı](https://learn.microsoft.com/en-us/windows/win32/medfound/mpeg-4-file-sink) ile H.264 ve AAC | Donanımlı ve yazılımsal yolları ayrı sınayıp seçilen kodlayıcıyı raporla. |
| Android Player | Paketli yerel klibi [Media3/ExoPlayer](https://developer.android.com/media/media3/exoplayer) ile oynatmayı dene. Materyal için çözülen kareyi motor dokusuna aktarma yolunu ayrıca doğrula. | APK içinde ve cihazda görüntü, ses, duraklatma, ileri sarma ve arka plandan dönüş çalışmalı. |
| Android'de ileride kayıt | Cihazda kayıt ihtiyacı doğarsa aynı kodlayıcı arayüzü için ayrı Android uygulaması değerlendir. | Android oyununu dağıtmak cihazda video kodlamaya bağlı olmamalı. |
| Linux ve macOS | Önce kare dizisi ve WAV üret. Yerel kodlayıcı veya taşınabilir eklentiyi ayrıca seç. | MP4 seçilemediğinde kullanıcı hangi dosyaların üretilebildiğini görmeli. |

Platform bağımlılıklarını ayrı dosyalarda tut. Ortak başlıklara Windows,
Android veya codec türleri taşıma. FFmpeg gibi bir bağımlılık eklenmeden önce
dağıtım boyutu, desteklenen cihazlar ve lisans koşullarını değerlendir.

## Arayüz ve denetim

- Render Animation panelinde kare dizisi veya MP4, dosya yolu, aralık, FPS,
  çözünürlük, kalite, bit hızı, ses, donanım tercihi ve ara kareleri saklama
  seçenekleri bulunmalı. Önizleme, Dengeli, Final ve Kare arşivi profilleri
  animasyon zamanını değiştirmemeli. PNG ile başla, EXR arşivini ayrıca doğrula.
- UI, Python ve IPC aynı işi yönetsin. Önerilen IPC adları `render.start_video`,
  `render.video_status` ve `render.cancel_video`. Python yüzeyi aynı işlemleri
  `rt.render` altında sunmalı. İş kimliği, aşama, ilerleme, kalan süre ve hata
  kodları tutarlı olmalı. Mevcut kare dizisi API'sini koru.
- Başlatmadan önce yazma izni, hedef çakışması, geçerli kare aralığı, çözünürlük,
  kodlayıcı ve boş alanı denetle. Çakışan render işini reddet. Kullanıcı iptal
  edebilmeli. Kodlayıcının son ses ve görüntü paketleri yazılıp kapsayıcı
  kapanmadan geçici dosyayı yayımlama. İptal, disk dolması ve cihaz kaybında
  önceki tamamlanmış dosyayı koru.

## Kabul sırası

1. Sıfırdan farklı başlangıçta 24, 24000/1001, 30 ve 60 FPS ile kısa ve uzun
   diziler üret. Kaynak ses sınırını bir örnek hassasiyetinde denetle. Kodlanmış
   dosyada ses gecikmesini ve son dolguyu hesaba katıp başlangıç ve bitişte
   görüntü ile test sesinin zaman farkını raporla.
2. Sessiz ve sesli çıktıda ilk, orta ve son kareyi karşılaştır. Görünür alan,
   yön, renk dönüşümü ve piksel oranını denetle. Özellikle 320 × 180 videoda
   320 × 192 çözücü tamponunun dolgu satırlarını göstermemeli.
3. Windows'ta kodlayıcı yokken, yazma hata verdiğinde ve iptalden sonra
   UI, Python ve IPC'nin aynı sonucu verdiğini doğrula. Saklanan karelerden
   yeniden paketlemeyi dene.
4. Aynı dosyayı Android tablete paketle. Oynatıcıdaki video ile oyun içindeki
   materyali ayrı kontrol et. Dar ve geniş panellerde, desteklenen ölçeklerde,
   klavye ve işaretçiyle ayar, doğrulama, başlatma ve iptal akışını sına.
