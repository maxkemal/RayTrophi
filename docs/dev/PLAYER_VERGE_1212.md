# Son Sinyal · İstasyon çevresi ve iç ışıklar

12 Aralık 2026, x64 Release Player, RTX 3060, Vulkan Auto. Aynı kamera,
73° görüş açısı ve sahnenin yağmurlu atmosferi kullanıldı. 12 White Fir kaldırıldı.
Mevcut 430 bitkiye 1.714 küme, toplam 8.570 Wild Grass öbeği eklendi.
Fab kaynağı vlkhcbxia. Dokuz farklı LOD4 silueti ikişer çapraz yüzey olarak
üç prototipte birleştirildi. Tek 2048 RGBA atlas ve düz RTP8 geometri sahneye
gömülü. Yakından ve yukarıdan bakışta düz yüzeyler fark edilebilir.

## Çim maliyeti

İki sahnede de çamlar yok, dört iç ışık dış bölge kuralıyla gizli. Kontrolde
yalnızca yeni çim grubu çıkarıldı. 3 saniye ısınma ve 1,07 saniye aralıklı
beş ölçüm, her koşul için bir tur. Sürekli çizim açık ve sınır kaldırılmıştı.
Her iki oturumda da bu turlarda pencere arka plandaydı. Sunum sayacı sıfır
olduğundan tablo GPU süresini ve motorun ürettiği kareleri gösteriyor.

| Çözünürlük | Çimsiz GPU | Çimli GPU | Fark | Üretilen kare/sn önce → sonra |
|---|---:|---:|---:|---:|
| 720p | 5,53 ms | 6,22 ms | +0,69 ms | 157,7 → 141,0 |
| 1080p | 10,57 ms | 12,27 ms | +1,70 ms | 84,6 → 72,8 |

Görünür üçgen sayısı 896.028 → 976.346. Tek tur sonuçları anlık sistem yüküne
duyarlı. Ayrı ön plan kontrolünde çamlar kaldırılmış ve dört iç ışık açıkken
720p sunum hızı yeni çim olmadan 109,0 FPS, çimle 95,5 FPS oldu. Önceki
[çamlı referans](PLAYER_PERF_2322.md) 71,1 FPS. Bu ön plan değerlerinde dış
bölge optimizasyonu devre dışıydı.

## Bölge ve doğrulama

Oyuncu dünya Z ≥ 16 olan yaklaşım bölgesine girince giriş, test, transfer
ve rezerv ışıkları gizlenir. Yanlardan ve arka araziden bakıldığında bu
optimizasyon uygulanmaz. Bölgeden çıkınca her ışık kendi kırılma durumuna
göre açılır. Bu sahneye özel kural görünürlüğü de değiştirir. Geçiş keskindir.
Doğal doğuşta sıfır gölge yüzü, IPC ile bölge çıkışı ve girişinde 24 ve
tekrar sıfır ölçüldü. Kırık lamba koşulu dosyada doğrulandı. Fiziksel sınır
geçişinde görsel kontrol yapılmadı.

Hem teslim edilen hem ayrı klasörde yeniden üretilen sahne
`python -B scripts/test/test_son_sinyal_exterior.py` kontrolünden geçti.
Eski 239 kuralın sırası ve iç geometri korundu. Yeniden üretirken önce
Blender arka planında `scripts/son_sinyal/station_grass_fbx.py` çalıştırılır.
Ardından mevcut `scripts/son_sinyal/exterior.py` üreticisi kullanılır.
Oynatmada Blender ve Fab klasörüne gerek yoktur.
