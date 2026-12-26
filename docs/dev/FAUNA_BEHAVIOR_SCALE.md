# F6 davranış denemesi ve F7 tırmanış testi

## Davranış denemesi

Studio Python ve Studio/Player IPC aynı `rtapi::faunaBehaviorProbe` servisini çağırır.
Deneme katalogdaki bir kara hayvanını ayrı bir `AnimalWorld` içinde çalıştırır.
Açık sahnedeki sürüyü ilerletmez. Konumlar hayvanın başlangıç noktasına göre metre
cinsinden verilir. Denemede görüş engellerini çağıran taraf sağlar.

```python
import rt

request = dict(
    species="animal.red_deer", seed=17, steps=30,
    stimuli=[dict(kind="threat", at=[6, 0, 0], intensity=1, duration_s=0.2)],
    obstacles=[[[2, -1, -3], [3, 2, 3]]],
)
result = rt.fauna.behavior.probe(**request)
assert result["trace"][0]["blocked_by_los"]
assert result == rt.fauna.behavior.probe(**request)
```

IPC yöntemi `fauna.behavior.probe` aynı alanları kabul eder. Varsayılanlar
`animal.red_deer`, tohum 1, 10 adım ve boş listelerdir. Her adım 0,1 saniyedir.
En fazla 600 adım, 64 uyaran ve 64 kutu kullanılabilir. Kutu iki karşıt köşeyle
tanımlanır. Her eksende alt sınır üst sınırdan küçük olmalıdır.

- `kind` ve `at` zorunludur. `intensity` 0–1 aralığındadır ve varsayılanı 1'dir.
- `start_s` 0–60, `duration_s` sıfırdan büyük ve en fazla 60 saniyedir.
  Varsayılan başlangıç 0, süre 1 saniyedir. Uyaran, adımın başında örneklenir.
  Başlangıç dahildir, bitiş hariçtir.
- Tam şiddette `threat` 25 m, `sound` 40 m, `food` 15 m menzillidir.
  Şiddet menzili doğrusal ölçekler. Görünür tehdit sesten, ses besinden önce gelir.
  Aynı türde yüksek şiddet, eşitlikte listedeki ilk uyaran seçilir.
- Yanıt son adımın `action`, `reason`, `stimulus`, `blocked_by_los`,
  `memory_age_s`, `at`, `step` alanlarını ve bütün adımların `trace` dizisini içerir.
  Hafıza yoksa yaş −1'dir. Son algıdan sonra iki saniye tetikte kalınır.
  Başlamış kaçış mevcut beş saniyelik kaçış süresini kullanır.
- Geçersiz kimlik, bilinmeyen alan, hatalı konum, süre veya kutu çağrı hatası döndürür.

Canlı dünyada görüş ışını Jolt çarpışma dünyasını kullanır. Fizik dünyası yoksa
ışın engellenmemiş sayılır. Yalnız çizilen, fizik gövdesi olmayan duvarlar ışını kesmez.
Silah sesi kendi olay yarıçapında duyulur. Canlı hayvanın durumu
`fauna.animals.around` ile `climbing`, `up`, `blocked_by_los`, `memory_age_s`
alanlarından izlenir. Hayvan kayıt biçimi v3, v2 kayıtlarını da okur.

## Tırmanış ve ölçüm

Sincaplar görünür, bitki olarak işaretlenmiş scatter örneklerine yaklaşır.
Gövde modeli, düz ağın alt yüzde dördünden ölçülen taban yarıçapını ve örneğin
dönüşümünü kullanır. En az 3 m yüksekliğinde, yeterince dik ve tabanı dar
bitkiler seçilir. Gövde silindirle yaklaşık temsil edilir. Ağacın kaldırılması
sınırlı hızla iniş başlatır. Örtü hücresi tek başına tırmanışa izin vermez.

1. x64 Release ortamında depo kökünden `scripts\test\build_fauna_behavior_scale.bat`
   çalıştırılır. İlk test görüş, ses, besin, karar tekrarı, tırmanışta kayıt ve
   geri yükleme, ağaç kaldırma ve 6.000 adımda sıçrama denetimini içerir.
2. İkinci test 10, 100 ve 1.000 aktif kurdu düz zeminde 10 adım ısıtır.
   Sonraki 100 adımın ortalama `advance_ms` değerini, en yüksek `memory_bytes`
   ve anahtara göre eşleştirilmiş üç boyutlu `max_step_m` değerini verir.
   Bellek hesabı dünya nesnesi ile vektör kapasitelerini kapsar. Paylaşılan
   modeller, değişken uzunluklu metinlerin ek depolaması, ayırıcı yükü ve GPU
   dahil değildir. Aynı hesap `fauna.animals.status.world_buffer_bytes` alanındadır.
3. Studio açıkken dış terminalden `python scripts/test/rt_fauna_behavior.py --live`
   çalıştırılır. Çevrimdışı kayıt denetimi için `--live` kaldırılır.
4. RoadValley'de görünür bir ağaç yanında sincap duruşu, gövde kaldırıldığında
   iniş ve fizik duvarının görüşü kesmesi kontrol edilir.
