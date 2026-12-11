# Bulutlu parkta ağaçtan çıkan balonlar

Yerel playtest sahnesi `local_assets/hayal_dunyasi/park-agac-balonlari-meyve/park.rtp`.
Sol ve sağ ağaç toplam sekiz yuvayı paylaşır. Yuvanın ağaç ataması sabittir.
Parkta bir balon patladıktan sonra `respawn_seconds` süresi dolunca
aynı ağacın yapraklarındaki hazır balonlardan biri kopup parka iner.
Ağaçtaki boş yerde bir balon daha büyür.

İsteğe bağlı `tree_spawn.canopy` alanı, sırasıyla sol ve sağ ağaç için onar
balon ağzı konumu içerir. Bir konum `[x, y, z]` biçimindedir. Balonlar
bu konum etrafında sallanır. Her renk geometrisini aynı renkteki örnekler
paylaşır. Ağaçtaki balonlar çarpışma veya boya hedefi oluşturmaz. Bu ayar
olmadan önceki sahneler `branches` noktalarında balon büyütmeye devam eder.

## Sahne ayarı ve erişim

İsteğe bağlı `game_design.balloon_demo.tree_spawn` alanı yalnız mesh balonlarla
kullanılır ve iki farklı dünya koordinatı gerektirir. İniş hedeflerini
`spawn_positions` veya mevcut oyun alanı belirler. Süreler 0.2–5 saniyedir.

```json
{
  "branches": [[-3.33, 3.85, 1.41], [3.15, 3.75, 1.50]],
  "grow_seconds": 0.8,
  "drop_seconds": 1.15
}
```

Studio Python'da `rt.paint.wet_demo("configure", config)` ve IPC'de
`paint.wet_demo` komutunun `configure` işlemi aynı doğrulamayı kullanır.
`status` iki ağaçta hazır durumdaki balon sayılarını `tree_canopy_ready`
alanında, her oyun yuvasının `spawn_tree`, `spawn_stage` ve `poppable` alanlarını
döndürür. Aşamalar `queued`, `branch`, `falling`, `gift`, `park` ve `respawn`.
İniş tamamlandığında işaretçi, el takibi ve doğrudan `pop` komutu balonu
hedefleyebilir. Hediye kutusu, parkta hazır olan en fazla beş yuvayı kullanarak
altın balonları kutudan çıkarır. Bu balonlar patladığında yuvaları yine
ait oldukları ağaçtan dolar.

## Canlı kabul

Yeni x64 Studio derlemesiyle sahneyi açın ve Play'e basın. İki ağaçtaki
onar balonun ağızlarından bağlı gibi sallanmasını kontrol edin. Parkta bir
balon patlatınca aynı ağaçtan bir balonun kopup inmesini ve boş yere yeni balon
gelmesini izleyin. Patlama sonrası bulut tepkisini, çiçeklerin açılıp kapanmasını ve
kelebekleri aynı turda kontrol edin.

Studio açıkken ve Play durmuşken ayrı terminalden otomatik kabulü çalıştırın.

```powershell
python scripts/test/rt_park_tree_balloons_ipc.py --exercise-disposable
```
