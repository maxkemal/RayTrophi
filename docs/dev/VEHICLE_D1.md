# D1 · Scout için dört çeker

Aşağıdaki örnek Scout 3 tekerlek kimliklerini kullanır. Üst düzeydeki
`drivetrain` nesnesini mevcut tarife ekleyin. Oranlar ve yay değerleri
deneme başlangıcıdır. `scout.py` ve mevcut araç tarifleri değiştirilmedi.

```json
{
  "drivetrain": {
    "front": {"wheels": ["wheel_front_L", "wheel_front_R"], "rigid": true, "anti_roll": 3200},
    "rear": {"wheels": ["wheel_rear_L", "wheel_rear_R"], "rigid": true, "anti_roll": 2400},
    "low_ratio": 2.6,
    "lock_seconds": 0.25,
    "lock_torque": 3500,
    "loads": []
  }
}
```

Dört farklı tekerlek gerekir. Aks eşleşmesini parça kimlikleri belirler.
Bu modda çekişi dağıtan diferansiyeller eski `wheel.drive` ağırlıklarının
yerini alır. Blok yoksa önceki dağılım geçerlidir. `anti_roll` birimi N/m,
kilit kapasitesi Nm'dir. Rijit aks iki süspansiyonun hareketine göre açıklığı,
kamberi ve yay yükünü birlikte hesaplar. Ayrı bir aks gövdesi simüle edilmez.

İsteğe bağlı ek kütleler için `loads` örneği

```json
[
  {"mass": 25, "part": "door_L", "center": [0.82, 0.6, 0.25]},
  {"mass": 120, "center": [0, 0.45, -1.1]}
]
```

Merkezler başlangıç pozunda araç koordinatlarında metredir. Değerleri modele göre
ölçün. Kapı kütlesini gövdede ikinci kez saymayın. Kapı açılırken kütle merkezi
hareket eder. Atalet tensörü hareket boyunca yeniden hesaplanmaz.

## Komutlar ve ölçüm

Python tarafında `rt.mech.set_channel("car", "drive.range", 2)` çağrısı,
IPC tarafında `mech.set_channel` ile aynı doğrulamayı kullanır.
IPC alanları `name`, `channel`, `value` şeklindedir. `drive.range` yalnızca
0 (2H, arka), 1 (4H, varsayılan) veya 2 (4L, düşük oran) alır.
`lock.front`, `lock.center`, `lock.rear` hedefleri 0 ile 1 arasındadır.
2H'de orta kilit devre dışıdır. Tanımsız aktarma, geçersiz kademe ve aralık
dışındaki kilit değeri hata verir.

`rt.mech.state("car")["derived"]` veya IPC `mech.state` sonucunda
`drive.ratio` ve `drive.front_lock/center_lock/rear_lock` geçişin fiili
durumunu gösterir. `wheel.N` dizini tarif sırasıyla sıfırdan başlar.
`speed` imzalı çevre hızı (m/s), `omega` rad/s, `load` normal yük (N),
`torque` zemin darbesinden önceki net torktur (Nm, fren ve kilit dahil).
`vehicle.mass` kg, `vehicle.com_x/y/z` araç uzayındaki merkezdir.

## Kabul

1. x64 Release Studio ve Player için Mech bağımlılarını yeniden derleyin.
2. Bağımsız `tests/mech_vehicle_test.cpp` testinde 80 km/sa fren farkı en çok
   %3, 60/120 Hz farkı %3 altında, devrilme açısı hatası en çok %5 olmalı.
   Havada tek tekerle açık ve kilitli ilerlemeyi, 4L ile 25 cm basamağı kontrol edin.
3. Boş test sahnesi açıkken ayrı terminalde
   `python -B scripts/test/rt_mech_drive_ipc.py --four-wheel` çalıştırın.
   Test sahneye nesne ekler. Eski çekiş için ayrı bir boş sahnede bayraksız tekrarlayın.
4. Scout ile aynı zemin, lastik ve başlangıç hızında ABS2 fren mesafesini
   önceki sürümle karşılaştırın. Sentetik test Scout ölçümünün yerine geçmez.
