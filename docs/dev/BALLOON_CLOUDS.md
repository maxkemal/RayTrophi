# Balon Parkı bulutları

Park bulutları 3B mesh nesneleridir. Dünya konumundaki soldan sağa rota, mevcut `components.<nesne>.mover` bileşeniyle tanımlanır. İki hedef, `loop: true` ve `ping_pong: false` kullanıldığında mevcut nesne sağ uçtan sol başlangıca döner. Her iki uç da park kamerasının dışına yerleştirilir.

`park-agac-balonlari-kurtarilan/park.rtp` kopyasında mesh bulutları %25 daha
yavaş ilerler. `world.atmosphere.clouds.raster_dome_enabled` kapalıdır.
Bu ayar, hacimsel katman çizilmediğinde kullanılan 2B gök bulutlarını kontrol
eder. Python'da `rt.world.set_clouds(raster_dome_enabled=False)` ve
IPC'de `world.set_clouds` aynı alanı düzenler. `world.get_clouds` kaydedilen
değeri döndürür.

`game_design.balloon_clouds` bölümünde `{"nodes": ["HD_SkyCloud_01"]}` görünüm tepkisi için hedefleri belirtir. `paint.wet_demo` IPC ve `rt.paint.wet_demo` Python çağrısında `clouds` işlemi, boş yapılandırmayla `nodes`, `pulsing` ve `pulses` alanlarını okur. `{"nodes": [...]}` en fazla sekiz ayrı mesh transformu alır. Boş bir `nodes` listesi tepkiyi kapatır. Rota `game.components` üzerinden düzenlenir.

Başarılı balon patlaması 0,58 saniyelik bir ölçek esnemesi tetikler. Yakın ardışık patlamalar aynı esnemeyi paylaşır. Playtest durduğunda ölçek dinlenme değerine döner. Bulutların boya ve çarpışma hedefleri yoktur.

## Canlı kabul

Yeni Studio derlemesinde `park-bulutlar/park.rtp` kopyasını aç. `uv.capabilities` ile senkron atlas sınırının 25.000 olduğunu kontrol et. UV Editor’da 21.708 üçgenli `13_Park_Playhouse` için Unwrap’ı bir test kopyasında çalıştır ve Undo ile geri al.

Playtest’te bulutların soldan sağa hareket ettiğini, sağ kenardan tamamen çıktıktan sonra soldan döndüğünü ve patlamada hafifçe esnediğini kontrol et. Kısa IPC probu `python scripts/test/rt_park_clouds_ipc.py --exercise-disposable` bir patlama, hareket ve ölçeğin dinlenme durumuna dönüşünü sınar. Bu prob Studio açıkken ayrı terminalden çalıştırılır.
