# W3b-R — nehir şeridinin ışın izleme yolu

Vulkan RT, raster ile aynı RiverCurve ve WaterRiverVertex dizisini kullanır. Her eğri için
bir statik BLAS oluşturulur. 64 baytlık tepe kayıtları waterAddr üzerinden okunur.
Eğri özeti değişince cihazın bekleyen işleri tamamlanır, yeni BLAS aynı liste yuvasına
alınır ve eski kaynaklar bırakılır. Silinen gövdenin maskeli yuvası yeniden kullanılabilir.
Gölge maskesi deniz ve göl ile aynıdır. Yeni descriptor veya ek payload yoktur.

Raster ve RT akış fazlarını, eğimi, sığlık, pürüzlülük ve köpük enerjisini
`water_river_flow.glsl` üzerinden paylaşır. RT statik şeridi kullanır. Raster cihazındaki
detay dokusu, akış atlası ve dinamik dalga yüksekliği RT cihazına aktarılmaz.
RT'de akış ve derinlik tepe verisinden, ince dalga ve köpük deseni işlemsel olarak gelir.
Şelale perdesi kapsam dışıdır. Nehre yukarıdan kırılan ışın, geçtiği gövdenin
soğurma ve saçılma parametrelerini kullanır. Nehir içinde başlayan kamera için
başlangıç ortamı tespiti eklenmedi. Donanım RT olmayan cihazlar raster yolunu kullanır.

## Doğrulama

IPC `water.rt_status` ve Python `rt.water.rt_status()` aynı sonucu verir.
`body_count` etkin RT gövdelerini, `river_count` nehir alt kümesini,
`river_blas_builds` RT ömründeki başarılı şerit kurulumlarını sayar.
Mevcut tepe ve üçgen sayıları spektral ızgara boyutlarıdır. Dört gövdelik sınır ortaktır.

Studio ve Player /Zs geçti. İki raster varyantı, raygen ve closesthit doğrulandı.
Derleme 38 ile dört SPV birlikte yayımlanmalı. Sürekli RT görünümünde, boş su yuvasıyla
ayrı terminalde `python -B scripts/test/test_water_w3b_rt.py` çalıştırılır.
Betik her düzenlemede tek yeni nehir BLAS'ı ve silme sonrası ilk gövde listesini bekler.
Canlı test yapılmadı. Trail dere geçişinde aynı kamera ve zamanda su kıyısını (≤2 piksel),
yatak taşlarının soğurmasını, 20 düzenlemede cihaz kararlılığını ve nehirsiz sahnede
önceki RT görüntüsü ile GPU süresini karşılaştırın.
