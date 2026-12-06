# İlk oyunda kimlik ve Devam Et

**Signal Relay**, Studio başlangıç şablonları arasında iki sahneli bir örnek. Template Hub'da şablonu açıp proje konumunu seçince Studio yeni bir klasöre `start.rtp` ve `levels/relay.rtp` üretir. Her oluşturmada ayrı, sabit bir oyun kimliği atanır. Windows yayın profili hazır gelir.

Player'da **New Game** ile röleye geç. **Transmit Signal**, Space veya gamepad X ile sinyali gönder ve checkpoint'i oluştur. Player'ı başlangıç sahnesinden açıp **Continue** seçince röle ve kayıtlı sinyal durumu geri gelir. [Yayın regresyonu](RELEASE_TEMPLATE_ACCEPTANCE.md)

Studio'da başlangıç RTP'sini oyunun kataloğunun sahibi olarak kaydet. **Build Game** içindeki oyun kimliği kartında sabit bir oyun ID'si ve her sahne için ID ile göreli RTP yolunu tanımla. Örneğin `studio.mini-adventure` oyunu, `start` → `start.rtp` ve `level-two` → `levels/second.rtp` eşlemesini kullanabilir. Sürüm artarken oyun ve sahne ID'lerini koru. Bir sahne taşındığında yalnızca kataloğun yolunu değiştir.

Katalog `game_design.game_identity` alanında RTP'ye kaydedilir. Windows ve Android paketleyicileri onu `player_scenes.json` içine yerleştirip yolları paket dizinine bağlar. Kaynaktan başlatılan Player başlangıç RTP'sinden kataloğu alır ve listedeki sahneler arasında korur. Paketteki katalog, paket içi sahneler için kullanılır. İlerleme v2, oyun ID'si altında saklanan sahne ID'si ve persistent Blackboard değerlerinden oluşur. Kimliksiz RTP'ler mevcut v1 kayıt yolunu kullanır.

Bir kuralda `{"type":"game.save","slot":"checkpoint"}` kullanarak ikinci sahnede ilerlemeyi kaydet. Player Menu şablonundaki **Continue** aynı slotu açar. Mevcut bir menüde ana sayfa düğmesine `continue` menü eylemi atanabilir. Sahneler arası yükleme Player'ın mevcut kare arası kuyruğundan geçer. Geçerli kayıt, hedef sahne açıldığında uygulanır.

İki sahneyi de eski RTP dosyalarıyla kullanabilirsin. Kataloğu başlangıç RTP'sinde tut ve onu Windows ile Android profillerinin ilk sahnesi yap. Studio'nun kimlikli test slotları Player'ın slotlarından ayrı saklanır. Eski kimliksiz oyunlar v1 kayıt dizininde kalır. Yeni kimlik açıldığında, dosya adı temelli eski kayıtlar yeni oyun kimliğine otomatik taşınmaz.

Python'da `rt.game.identity("status")`, IPC'de `game.identity {operation:"status",config:{}}` aynı servisi okur. `validate` ve `configure`, `config.identity` kataloğunu alır. Mevcut `game.save_progress`, `game.load_progress` ve `game.list_progress` uçları kullanılmaya devam eder.

| Kabul | Beklenen |
| --- | --- |
| Studio'da katalog oluşturma, uygulama, geri alma ve RTP yeniden açma | Aynı oyun ve sahne ID'leri geri gelir |
| İkinci sahnede `checkpoint` kaydetme, Player'ı ilk sahneden açma, Continue | İkinci sahne yüklenir, kalıcı değişkenler geri gelir |
| İkinci sahnenin yolu veya paket dizini değişir, sahne ID'si aynı kalır | Kayıt yeni konuma çözümlenir |
| Farklı oyun kimliğine sahip iki oyun aynı RTP dosya adını kullanır | Slotları birbirinden ayrı kalır |
| Hedef sahne eksik veya kayıt geçersiz | Açık hata üretilir, kayıt ve mevcut ilerleme korunur |
| Eski kimliksiz RTP ve v1 slot | Mevcut davranış çalışır |

Statik kaynak denetimleri ve sentetik iki sahneli paket ön kontrolü, kimliğin ortak manifestten Android varlıklarına taşındığını doğruladı. Bu fazın ikili derlemesi ve canlı kabulü faz sonunda yapılır. Açık, yalıtılmış Studio ve Player oturumları ile iki gerçek RTP içeren örnek klasörde dış istemciyi çalıştır.

```powershell
python -B scripts/test/rt_game_identity_continue_ipc.py --exercise-disposable --fixture-root <örnek-klasör>
```
