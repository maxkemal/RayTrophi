# Signal Relay yayın regresyonu

Template Hub’daki **Signal Relay** kartı `start.rtp` ve `levels/relay.rtp`
oluşturur. Windows Build Profile ve sabit oyun kimliği başlangıç RTP’sindedir.
Her oluşturma yeni bir oyun kimliği verdiğinden bağımsız örnek kopyaları ayrı
ilerleme slotları kullanır.

Derleme gerektirmeyen kontrol, takip edilen şablonun menüsünü, giriş bağlarını,
sahne geçişini ve checkpoint kurallarını inceler.

~~~powershell
python -B scripts/test/release_template_acceptance.py --static
~~~

Faz derlemesinden sonra yalıtılmış bir Studio oturumu açıkken ve bütün Player
oturumları kapalıyken dış terminalden canlı kabulü çalıştır.

~~~powershell
python -B scripts/test/release_template_acceptance.py --live
~~~

Canlı kabul Studio’nun `templates.open` IPC ucundan projeyi oluşturur ve
mevcut Windows paketleyicisiyle geçici bir klasöre ZIP alır. Paket kaynak
RTP’lerine erişim kapalıyken ZIP’ten çıkarılır. İlk Player çalıştırmasında
**New Game → Space → checkpoint** sınanır. Farklı bir dizine çıkarılmış
paketin yeni Player sürecinde **Continue** ile röleye dönüş ve kalıcı sinyal
değeri doğrulanır. Betik yalnızca kendi başlattığı Player süreçlerini kapatır
ve geçici checkpoint’i siler.

Betik her sahne geçişinde Player'ın IPC'den ilk kareyi `ready` olarak
bildirmesini bekler. Space göndermeden önce Player kontrol paneli açıksa
onu kapatır ve eşleyicinin Space'i engellemeden işlediğini kontrol eder.

Mevcut Windows paketini veya Android varlık dizinini, uygulamayı açmadan
ortak katalog sözleşmesine göre denetlemek için `--package <klasör>` kullan.
