# RayTrophi Çoklu Kamera ve Çoklu PC Algılama Saha Kılavuzu

Bu kılavuz, kamerayı okuyan **Kamera PC'si** ile sahneyi çalıştıran **Player PC'si**
kurulumunu ve aynı PC'de yapılan denemeyi anlatır. Mimari ve paketleme ayrıntıları
kaynak depodaki `docs/dev/PERCEPTION_ARCHITECTURE.md` ve
`docs/dev/PLAYER_PACKAGING.md` dosyalarındadır.

## Portlar ve kalıcı dosyalar

| Bileşen | Varsayılan | Not |
|---|---:|---|
| Kontrol kanalı | `9700/TCP` | El sıkışma, kamera yetenekleri ve akış ayarları |
| Kart kanalı | `9701/TCP` | İstenirse Hero kameradan kişi başına kart |
| Web kalibrasyon/durum | `9710/TCP` | Linux kamera düğümünde LAN'dan Windows tarayıcısına açılır |
| İskelet akışı | Player panelinin gösterdiği UDP portu | Ağ arayüzü kontrol bağlantısına göre seçilir |

Oda rig'i paket içine veya çalışma dizinine yazılmaz. Varsayılan yollar:

- Windows: `%LOCALAPPDATA%\RayTrophi\Perception\room_rig.v1.json`
- Linux kamera düğümü: `/var/lib/raytrophi-perception/room_rig.v1.json`

Linux düğümünün açılış profili ayrıca `/var/lib/raytrophi-perception/camera_profile.v1.json`
dosyasında tutulur. Windows ve Linux kamera düğümü aynı LAN üzerinde çalışabilir; disk
kaydı yoktur, kareler yalnızca canlı işleme için bellekte tutulur.

Kamera kareleri disk kaydı olmadan bellekte işlenir. Windows panelinin açılması gerçek
kamerayı kendiliğinden başlatmaz; canlı yakalama orada rol seçilip açıkça başlatılır.
Linux düğümünde ise kullanıcı **Açılışta algılamayı başlat** seçeneğini kaydetmişse
systemd açılışta bu kayıtlı canlı profili uygular.

## 1. Windows Player kurulumu

1. `dist\RayTrophiPlayer.zip` dosyasını Windows Player PC'de ayrı bir klasöre eksiksiz
   çıkarın. Kamera PC'niz de Windows ise aynı işlemi orada yapın. Linux kamera kurulumu
   için ikinci bölümü izleyin.
2. Paket, algılama için gereken gömülü Python'u içerir; sistem Python'u kurmak veya
   `pip install` çalıştırmak gerekmez.
3. Kurulumdan sonra her iki PC'de `perception\python\python.exe` ve
   `perception\bridge\multisensor\` bulunduğunu kontrol edin.
4. Paketli ortamda RGB-D SDK'sı bulunmayabilir. Kamera PC'sinde panelin **Tara / Scan**
   sonucunu kontrol edin: `opencv`, `realsense` veya `orbbec` arka ucu ve cihaz sayısı
   görünmelidir. SDK yoksa sentetik test çalışır; canlı RealSense/Orbbec yakalama için
   ilgili üretici SDK'sı ve sürücüsü ayrıca sağlanmalıdır.

### Kontrol panelini açma

Paket içindeki `perception\launchers\RayTrophi_Kontrol_Paneli.vbs` dosyasını çalıştırın.
Bu, Windows Player dağıtımının doğrudan başlatma yoludur. Panel her zaman çalıştığı
**kendi PC'sinin loopback adresini** (`127.0.0.1`) açar; tarayıcıya karşı PC'nin IP'sini
yazmak gerekmez.

Panelde şu roller bulunur:

- **Kamera PC'si:** Bu PC'nin kamera akışlarını LAN'a bağlar ve kopyalanabilir özel IPv4
  adresini gösterir.
- **Player PC'si:** Bu PC'nin Player'ına bağlanır; Kamera PC'sinin özel IPv4 adresi elle
  girilir.
- **Aynı PC:** Kamera ve Player aynı makinedeyse loopback üzerinden çalışır.

## 2. Linux/Pi kamera düğümü paketi

Linux/Pi kamera düğümü `dist/RayTrophiCameraNode-linux.tar.gz` arşivinde dağıtılır. Üst dizin
`RayTrophiCameraNode` olmalıdır ve 64-bit `x86_64` veya `aarch64` Linux hedefleri içindir.
İlk kabul hedefi Raspberry Pi 5 üzerinde 64-bit Raspberry Pi OS ve USB RGB kameradır.
CSI/libcamera şu anda bir bridge adaptörü değildir; CSI kamera bu paketle otomatik olarak
desteklenmiş sayılmaz. RGB-D SDK'larının hedef Linux/Pi üzerinde kullanılabilirliği de
ayrıca doğrulanmalıdır.

Kurucu hedefte bir Python sanal ortamı oluşturup hazır Python paketlerini indirir.
İlk kurulumda internet erişimi gerekir. Debian 13 tabanlı Raspberry Pi OS için
önce sistem kütüphanelerini kurun. Debian 12'de GLib paketinin adı `libglib2.0-0`'dır.

```bash
sudo apt update
sudo apt install python3-venv libgl1 libportaudio2 libglib2.0-0t64
tar -xzf RayTrophiCameraNode-linux.tar.gz
cd RayTrophiCameraNode
sudo bash ./launchers/install_service_linux.sh
```

Kurucu varsayılan olarak `/opt/raytrophi-camera` altına kurar ve
`raytrophi-perception.service` systemd birimini etkinleştirir. Kalıcı dosyalar:

- `/var/lib/raytrophi-perception/camera_profile.v1.json` — kamera sayısı, sürücü,
  kaynak, hedef FPS ve açılışta başlat tercihi.
- `/var/lib/raytrophi-perception/room_rig.v1.json` — kalibrasyon/oda rig'i.

Kurulum sonrası `CAMERA_IP` yerine düğümün özel LAN adresini yazarak Windows'tan
`http://CAMERA_IP:9710` adresini açın. **Kamera düğümü → Gerçek Kameralar → Tara**
yoluyla kameraları bulun. Kamera sayısını, sürücüyü, kaynağı ve hedef FPS'yi seçin.
USB kamerada sabit kaynak olarak `/dev/v4l/by-id/` altındaki cihaz yolu da girilebilir.
**Açılışta algılamayı başlat** kutusunu işaretleyip **Kamera Ayarlarını Kaydet**'e basın.
Hemen denemek için **Sunucuyu Başlat**'a basın. Akış zaten çalışıyorsa yeni ayarlarla
başlatmadan önce panelden durdurun. Kalibrasyonu aynı panelden tamamlayın.

Bir sonraki açılışta servis kayıtlı profili ve kalibrasyonu yükler. Kamera açılamazsa
sebebi paneldeki **Kamera veya kamerasız test akışı** satırından ve servis günlüğünden
okuyabilirsiniz. Player'ı bağlamak için Windows'ta kendi VBS panelini açıp aynı kamera
adresini girin.

Systemd ve yeniden başlatma kontrolü:

```bash
systemctl status raytrophi-perception.service --no-pager
journalctl -u raytrophi-perception.service -b --no-pager
sudo reboot
```

Yeniden açılıştan sonra `systemctl status` ile hizmetin durumunu, `journalctl -u
raytrophi-perception.service -b` ile yeni açılış günlüğünü ve Windows tarayıcısından
`http://CAMERA_IP:9710` ile panel erişimini doğrulayın. Bu kılavuz fiziksel USB kamera,
RGB-D SDK veya Pi performansı üzerinde QA yapıldığı iddiasında değildir; yalnızca kurulum
ve kontrol akışını tanımlar.

## 3. Önerilen kabul sırası: sentetik, sonra canlı

### A. Önce sentetik bağlantı testi

1. İki PC'yi aynı özel LAN'a veya izole bir Ethernet switch'ine bağlayın.
2. Kamera yönetim panelini açın. Kamera Windows'taysa **Kamera PC'si** rolünü seçin.
   Windows Player'ın yerel panelinde **Player PC'si** rolünü seçin. Aynı Windows
   makinesinde deniyorsanız **Aynı PC** seçin.
3. Kamera PC'sinde **Kamerasız Test (4 Çocuk)** modunu seçip **Sunucuyu Başlat**'a basın.
   **Kamera veya kamerasız test akışı** ile **Player PC için ağ akışı** satırlarını kontrol edin.
4. Player PC'sinde `RayTrophiPlayer.exe`yi açıp sahneyi yükleyin. Player'ın **F2 → Kamera
   & Oda** ekranında **Çoklu Kamera / Algılama Sunucusu** modunu seçin.
5. Kamera panelindeki IPv4 adresini Player PC'sinin yerel web paneline yazın ve
   **Player'a Bağla**'ya basın. Varsayılan bağlantı portu `9700`'dür. Aynı PC
   modunda adres otomatik olarak `127.0.0.1` seçilir.
6. **Kamera PC ile bağlantı**, **Bu PC’deki Player bağlantısı** ve **Player’a veri
   aktarımı** satırlarının sırayla hazır olduğunu görün. Yalnızca iskeleti denemek için
   **3B Avatar** seçin. **Kamera Kartı** ya da **Karma** modunda panel kart akışını da izler.

### B. Sonra canlı kamera ve kalibrasyon

1. Player köprüsünü ve Kamera PC'sindeki test sunucusunu durdurun. Kamera PC'sinde
   **Gerçek Kameralar → Tara** yoluyla kameraları bulun. Kamera sayısını girin ve
   sürücü ile kaynağı seçin. Birden fazla kamera varsa sürücü ve kaynak listelerinin
   sırası aynı olmalıdır. İlk canlı başlatmada panel bu seçimlerden varsayılan rig'i
   oluşturur. Önceden kaydedilmiş bir rig'in kamera düzenini **Gelişmiş → RoomRig JSON**
   bölümünden kontrol edin.
2. Canlı akışı başlatın. **Kalibrasyon** sekmesinde kamerayı seçin, önizlemedeki dört
   zemin köşesini sırayla işaretleyin, oda genişliğini ve derinliğini metre cinsinden
   girin ve **Kalibre Et ve Kaydet**'e basın. Ölçülmüş 3B/2B karşılıklarla kalibrasyon
   için **Gelişmiş** sekmesini kullanın.
3. Kart için ana kamerayı **Hero Kamera Olarak Seç** ile belirleyin. **Kontrol**
   sekmesindeki **Kalibrasyon dosyası · Diskte kayıtlı** satırını kontrol edin. Paneli
   yeniden başlatınca aynı rig ve ana kamera yüklenir. Mevcut bir rig'i aktarmak için
   dosyanın JSON içeriğini **Gelişmiş → RoomRig JSON** alanına yapıştırıp **JSON Kaydet**'e basın.
4. Player PC'sinde köprüyü yeniden bağlayın ve aktarım durumunu doğrulayın.

### Kalibrasyon panelinin çalışma kuralları

- **Kalibrasyon** sekmesi, seçili kameranın gerçek önizleme görüntüsünü kullanır. O kameraya
  ait önizleme gelmeden zemin noktası işaretleme devre dışıdır; başka bir kameranın görüntüsü
  üzerinde nokta işaretlenmez. Kamera seçimi değişince mevcut taslak noktalar temizlenir.
- **Gelişmiş** sekmesindeki manuel tablo her satırda 3B konumu **X/Y/Z (metre)** ve görüntü
  konumunu **U/V (piksel)** ister. Aynı düzlemdeki kalibrasyon için en az dört, düzlem dışı
  (non-coplanar) çözüm için en az altı karşılık girin.
- Seçili kamera önizlemesine tıklamak, seçili satırın U/V değerlerini doldurur;
  dışarıda ölçülmüş U/V değerleri de önizleme olmadan elle girilip kaydedilebilir.
- Kaydedilen sonuçtaki `rmse_px`, girilen karşılıklardan çözücünün hesapladığı hatadır.
  Eski paneldeki `Unexpected end of JSON input` hatası, ölçüm dizileri boşken çıkabiliyordu.
  Manuel tablo, eksik satırı ve koordinatı doğrudan gösterir.

### Kalibrasyondan sonra: Canlı Takip

Kalibrasyon tamamlandıktan sonra **Player kapalı olsa bile** Kamera PC panelini açıp
**Canlı Takip** sekmesine geçebilirsiniz. Panel, kalibre edilmiş zemin üzerinde kamera
merkezlerini, ileri yönlerini ve birleştirilmiş 3B takip noktalarını gösterir. Görünümü
**Üstten** veya **Önden** seçin ya da sahneyi sürükleyerek döndürün. Eklem ve kemik
renkleri ölçüm güvenini gösterir. **Eklem güveni** bölümünde seçili kişinin eklemlerini
tek tek inceleyebilirsiniz.

- Bir kişiyi seçip **Referans Al**'a basın. Panel, kalça konumunun X/Z farkını,
  yatay mesafeyi, en yüksek farkı ve kısa izi gösterir. Kişi yerinde dururken bu
  ölçümler, konumun zaman içinde ne kadar değiştiğini gösterir.
- Kamera seçiminde, o kameranın görüntüsü ve aynı kareye ait 2B iskeleti birlikte
  görünür. Kalibrasyondaki ana kameranın kartını **Hero kartını göster** ile açabilirsiniz.
- **Kamerasız Test** modu, sentetik 3B takip, 2B iskelet ve demo
  kartını birlikte sağlar. Bu mod bağlantı ve görünüm denemeleri içindir.

Canlı takip kareleri özel LAN içinde sunulur ve yalnızca bellekte tutulur.

### Takip kimlikli kişi kartları

**Hero Kamera Olarak Seç**, Player'daki kartların hangi görüntüden kesileceğini
belirler. Aynı Hero karesinde algılanan ve birleşik iskelette eşleşen, geçerli maskesi
olan her kişi için bir RGBA kart üretilir. Bir kare en fazla 10 kart içerir. Her kart
birleşik iskeletin kişi kimliğini taşır ve o kişinin zemin konumuna yerleşir.
Canlı Takip'teki Hero kart önizlemesi ilk uygun kesiti gösterir.

Köprü, kontrol bağlantısında `card_batches` özelliğini ister. Kamera düğümü aynı
karenin kartlarını `CardBatch(seq, cards=[(track_id, CardFrame), ...])` içinde
tek TCP iletisi olarak yollar. Player kartları kamera derinliğine göre arkadan
öne çizer. Eski köprüler ve eski Player sürümleri ilk kartı kullanır.

Dört kişilik ekran testi için Windows Player'ı **x64 Release** olarak artımlı
derleyin. Güncel köprüyle **Aynı PC → Kamerasız Test (4 Çocuk)** akışını başlatın.
Oyunu açın ve Player bağlantısında **Kamera Kartı** ya da **Karma** görünümünü
seçin. Kadraja dört kişi girdiğinde dört farklı renkte kart beklenir.
Exe'yi derledikten sonra paketli köprüyü de yenileyin ve açık web servisini
yeniden başlatın. Köprü kart akışı başlatıldığında Player'da kart görünümünü açar.

Depo testini çalıştırma:

```powershell
python -m unittest tools.perception_bridge.tests.test_multi_cards_integration -v
```

`perception.status` IPC çağrısı ve `rt.perception.status()` aynı `cards` alanını
döndürür. `max_cards` Player'ın kapasitesini, `active_track_ids` alınan son taze
kart grubunu, `drawn_track_ids` ise son UI karesinde kadraja giren kartları gösterir.
Dört kart için iki kimlik listesi de birleşik iskeletin kimlikleriyle eşleşmelidir.

## 4. Komut satırı ve Linux geliştirme notları

Paketli Windows çağrılarında `PYTHON` yerine `perception\python\python.exe`, modül yolu
olarak da `perception\bridge\multisensor\cli.py` kullanılır. Depo geliştirme ortamında
`.venv\Scripts\python.exe` kullanılabilir.

Kamera PC'sinde cihaz/arka uç taraması:

```powershell
perception\python\python.exe perception\bridge\multisensor\cli.py probe
```

Paneli bir terminalden başlatmak veya farklı bir rig dosyasını yükleyip kaydetmek için:

```powershell
perception\python\python.exe perception\bridge\multisensor\cli.py manager --rig "C:\RayTrophi\room_rig.v1.json"
```

Paket üreticisi, mevcut Windows Release çıktısından `pwsh -File scripts/package_player.ps1 -Zip`
komutuyla aynı tam arşivi oluşturur. Windows otomatik başlangıcı istenirse
`perception\launchers\Kur_Web_Servisi_Windows.ps1 -StartNow` geçerli kullanıcının
Başlangıç klasörüne panel kısayolunu ekler.

Linux kamera arşivini kaynak depodan üretmek için
`python tools/perception_bridge/package_camera_node.py` komutunu kullanın.

Sentetik sunucu ve aynı PC rölesi:

```powershell
perception\python\python.exe perception\bridge\multisensor\cli.py server `
  --synthetic --cameras 2 --kinds rgbd,rgb --host 127.0.0.1 `
  --control-port 9700 --card-port 9701 --web-port 9710
perception\python\python.exe perception\bridge\multisensor\cli.py relay `
  --server-host 127.0.0.1 --control-port 9700 --want-card --representation hybrid
```

Canlı çoklu RGB-D örneği (Kamera PC'si):

```powershell
perception\python\python.exe perception\bridge\multisensor\cli.py server `
  --rig room_rig.v1.json --driver realsense --sources 0 `
  --model perception\models\pose_landmarker.task --host 0.0.0.0 `
  --control-port 9700 --card-port 9701 --web-port 9710
```

Player PC'sinde röle:

```powershell
perception\python\python.exe perception\bridge\multisensor\cli.py relay `
  --server-host <KAMERA_PC_IP> --control-port 9700 --want-card --representation hybrid
```

Linux Kamera PC'sinde `perception/bridge`, `perception/models` ve
`perception/launchers` dizinlerini birlikte taşıyın. Linux üzerinde uygun bir Python
ortamı hazırlayın ve `requirements_linux_node.txt` dosyasına göre kamera arka ucunu
kurun. `start_perception_node_linux.sh` ile sunucuyu veya
`python3 perception/bridge/multisensor/cli.py manager` ile yerel paneli başlatın.

## 5. Windows ağ ve güvenlik duvarı kontrolü

- İki PC'yi özel yerel ağda tutun; genel internet IP'si veya alan adı kullanmayın.
- Kamera PC'sinde kontrol için `9700/TCP`, kart için `9701/TCP` trafiğine Özel ağ
  profilinde izin verin. Web paneli varsayılan olarak kendi PC'sinde `9710` portunda açılır.
- El sıkışması tamamlandıktan sonra Player paneli **İskelet UDP portu** değerini gösterir.
  Port her bağlantıda değişebilir. Güvenlik duvarı engelliyorsa Player PC'sinde paketteki
  Python için, Kamera PC'sinin IP'sinden gelen UDP trafiğine Özel ağ profilinde izin verin.
- Windows Güvenliği engellerse önce güvenlik duvarı olayını kontrol edin; paneli yönetici
  olarak çalıştırmak veya kalıcı otomatik başlangıç kurmak gerekli değildir.

## 6. Hızlı arıza ayıklama

- **Panel açılmıyor:** ZIP'in tamamını açtığınızı, `perception\python\python.exe` ile
  `RayTrophi_Kontrol_Paneli.vbs`nin aynı paket içinde bulunduğunu kontrol edin.
- **9710 kullanımda:** Eski panel bir terminalden başlatıldıysa o terminalde
  `Ctrl+C` ile kapatın. Arka plandaysa Görev Yöneticisi'nde eski algılama Python
  işlemini kapatıp yeni paketin başlatıcısını açın. Tarayıcı sekmesini kapatmak
  arka plandaki paneli durdurmaz.
- **SDK/cihaz görünmüyor:** Kamera PC'sinde `probe`/Tarama çıktısını kontrol edin;
  paketli ortamda SDK'nın bulunmaması beklenebilir ve sentetik test yine çalışmalıdır.
- **Handshake yok:** Kamera PC'sinin panelde gösterdiği özel IPv4'ü kullanın, `9700/TCP`
  kuralını ve iki PC'nin aynı LAN'da olduğunu kontrol edin.
- **Handshake var, kare yok:** iskelet UDP portu için Player güvenlik duvarı kuralını,
  canlı akışın açık olduğunu ve kamera sayısının sıfır olmadığını kontrol edin.
- **Kalibrasyon sonrası konum yanlış:** Doğru `room_rig.v1.json` yolunu, kamera sırasını,
  birimleri (metre) ve `rmse_px` değerini kontrol edip sentetikten canlıya geçiş sırasını
  tekrarlayın.
