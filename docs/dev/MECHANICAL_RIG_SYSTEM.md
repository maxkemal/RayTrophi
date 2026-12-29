# Mekanik rig ve hareket sistemi (araba, uçak, vinç, kapı)

> **Durum:** AKTİF 2026-12-28 — M1 ve M2 (kara aracı) canlı; M2c girdi sürüyor; M4 panel araç stüdyosu tasarımını bekliyor.

Araç üretimi, tam fizik paketleri ve panel: `VEHICLE_STUDIO.md` (M4'ün yerine geçer).

Amaç: parçalı bir modeli (tekerlek, kapı, kanatçık, pervane, iniş takımı) tek bir tanımla hareketli hâle
getirmek. Aynı tanım üç yerde kullanılır: Studio'da elle ya da klip olarak, oyunda sürülürken, uzakta ucuz trafik
olarak. Motor "araba" ya da "uçak" diye özel dal bilmez; bilinen şey parça türleri ve kanallardır (CLAUDE.md §9).

## 1. Neden karakter iskeleti değil

Hayvanda deri kemiklere ağırlıkla bağlıdır, mekanikte her parça katıdır ve tek eksende hareket eder. Ağırlık, IK ve kas
gerekmez; pivot, eksen, sınır ve sürücü kanal gerekir. Parça bir sahne nesnesidir; parça ağacı nesne ebeveynliğidir.
Bu yüzden `rig.*` alanına eklenmez, kendi alanı vardır: `mech.*` (`RtApiMech.h`).

## 2. Tanım (`*.mech.json` ve proje içinde aynı alanlar)

Birim metre, radyan, kilogram, saniye. Ön +Z, yukarı +Y, sağ el. Pivot ve eksen gövdenin yerel uzayındadır.

| Alan | Anlam |
|---|---|
| `body` | gövde nesnesi, `mass`, `center_of_mass` |
| `parts[]` | `id`, `object`, `parent`, `joint`, `pivot`, `axis`, `min`, `max`, `channel`, `scale`, `offset`, `rate` |
| `wheels[]` | `part`, `radius`, `width`, `travel`, `spring_hz`, `damping`, `steer` (0..1), `drive` (0..1), `brake`, `handbrake` |
| `engine` | tork eğrisi, rölanti ve üst devir, vites oranları, diferansiyel |
| `aero[]` | kanat paneli: `center`, `normal`, `chord`, `area`, `cl0`, `cl_alpha`, `stall`, `cd0`, `aspect`, `control_part`, `control_gain` |
| `thrusters[]` | `part`, `pivot`, `axis`, `max_force`, `kind` (`prop`, `jet`), `spool` |

`joint`: `fixed`, `hinge` (kapı, direksiyon, kanatçık), `slider` (amortisör, piston), `spin` (tekerlek, pervane; sınırı yok).
`rate`: kanalın saniyede en çok ne kadar değişeceği (iniş takımı 5 saniyede açılır, aniden değil).

**Kanallar** (isimli sayılar): `throttle`, `brake`, `handbrake`, `steer`, `pitch`, `roll`, `yaw`, `flaps`, `gear`,
`door.*`, `light.*`. Türetilenler: `wheel.N.spin`, `wheel.N.travel`, `wheel.N.steer`, `engine.rpm`, `thruster.N.rpm`.

## 3. Tek hesaplayıcı

```
evaluate(tanım, kanallar, durum, dt) -> parça başına yerel dönüşüm
```

- Saf fonksiyon: sahneye, fiziğe ve panele bağımlılığı yok. Studio, Player, klip ve trafik bunu çağırır.
- Kanalları **kim yazdığı** değişir: oyuncu girdisi, klip anahtarı, fizik geri bildirimi ya da yapay zekâ.
- Tekerlek dönüşü alınan yoldan gelir (`yol / yarıçap`), süreden değil; durunca durur, geri giderken ters döner.
- Direksiyonda Ackermann: iç teker daha çok döner.
- Spin açıları 2π içinde tutulur; kayıt ve yükleme aynı kareyi verir.
- Hızlı pervane tek karede yarım turdan çok dönerse bulanık disk parçasına geçilir (`blur_part`), geri sayıyormuş gibi görünmez.

## 4. Fizik kipleri

1. **Kinematik:** gövdeyi klip ya da eğri taşır; tekerlek yoldan döner, süspansiyon zemini ışınla bulur. Çok ucuz: uzak trafik ve sinematik.
2. **Kara aracı:** Jolt `VehicleConstraint` + `WheeledVehicleController`. Kendi lastik çözücümüzü yazmıyoruz.
3. **Hava aracı:** katı gövdeye her fizik alt adımında panel başına kaldırma ve sürükleme, itki, tutunma kaybı. Yerdeyken kipi 2'nin tekerlekleri (motorsuz) kullanılır.

Kuvvetler dünya hızından rüzgâr çıkarılarak hesaplanır (hava durumunun rüzgârı).

## 5. İş paketleri

### M1 · Çekirdek: tanım, hesaplayıcı, kinematik kip — Antigravity (Codex'ten devralındı, kod büyük ölçüde yazılı)

1. `include/Mech/MechRig.h` + `src/Mech/{MechRig,MechEvaluate}.cpp`: §2 tanımı, okuma/yazma ve doğrulama. Bilinmeyen alan, eksik nesne, döngülü ebeveyn, sıfır eksen açık hata verir; bozuk dosya uygulamayı kapatmaz.
2. §3 hesaplayıcısı. Durum ayrı yapıdır, proje kaydına girer.
3. Kinematik kip: gövde yolundan teker dönüşü, zemin ışınından süspansiyon ve gövde yatışı.
4. `mech.*`: `create`, `get`, `set_part`, `set_channel`, `get_channels`, `state`, `remove`, `load`, `save`. Beş dokunuş tam (API, IPC, Python, yetki, tarif). `Result` gereken başlık `RtApiResult.h`.
5. Test `tests/mech_rig_test.cpp`: 10 m yolda 0,35 m teker 28,571 rad döner; geri gidişte ters; Ackermann açıları dönüş merkezinde kesişir (hata < 1 mm); aynı kanal dizisi 30 ve 120 Hz'de aynı son poz (1e-4); kaydet/yükle aynı kare; 200 araç × 12 parça hesaplama süresi yazılır.

### M2 · Kara aracı fiziği — Antigravity (M1'den sonra)

1. `src/Mech/MechVehicleJolt.cpp` (JoltWorld.cpp 1911 satır, oraya yığma): Jolt araç kısıtı, motor, vites, diferansiyel, fren, el freni. `mech.set_mode mode=vehicle`.
2. Oyun girdisi genel `InputMap` üzerinden kanallara yazar; çekirdeğe araç adı yazılmaz.
3. Kabul ölçümleri (düz zemin, 1200 kg): 4 teker üstünde 10 s durunca kayma < 1 cm; 100 km/s'den fren mesafesi sürtünme 1,0'da 39,3 m'nin %15 içinde; sabit direksiyonda dönüş yarıçapı Ackermann'dan sapma < %10 (5 m/s); 30 derece yokuşta el freni tutar; 60 ve 120 Hz sonuç farkı < %3; araç başına ms.

### M3 · Hava aracı — Antigravity (M4'ten sonra)

1. Panel kaldırma ve sürükleme, tutunma kaybı, itki, yer etkisi; kontrol yüzeyi kanal açısından etkilenir.
2. Kabul: düz uçuş hızı `sqrt(2 m g / (rho S CL))` ile %5 içinde; motor kapalı süzülme oranı `CL/CD` ile %10 içinde; tutunma kaybı açısı aşılınca kaldırma düşer; kumanda bırakılınca 30 s'de ıraksamaz; toplam enerji itkisiz artmaz.

### M4 · Kurma ve panel — Antigravity (M2'den sonra)

1. Otomatik kurma: ada göre öneri (`wheel`, `teker`, `door`, `prop`, `flap`, `rudder`…) ve şekle göre tekerlek bulma (dönel simetri, yere en yakın dört parça). Sonuç önerilir, kullanıcı onaylar; tahmin sessizce uygulanmaz.
2. Tek mesh gelen araçlarda parça ayırma: bağlı parçalara (konum bazlı) bölme ve seçilenleri tekerlek yapma. Kaynak mesh değişmez, geri alınır.
3. Panel: Studio viewport'u, solda parça ağacı, sağda seçili parçanın eksen/pivot/sınırları, altta kanal sürgüleri. Genel tema, renkli düğme yok. Pivot ve eksen viewportta tutamaçla düzenlenir. Panelin değiştirdiği her alan `mech.*` ile de değişir.
4. Deneme modelleri: `E:/3d model_arsiv/cars_pack/*.fbx` ve `fight_jet.glb`. Yalnız yerel deneme, repoya girmez.

### Durum, 28 Aralık

- **M1:** kabul (`tests/mech_rig_test.cpp`, `scripts/test/rt_mech_ipc.py` canlı PASS).
- **M2:** araç motorda yürüyor: gaz, direksiyon, fren, geri vites canlı görüldü. Canlı test kasanın bırakıldığı yükseklik kadar gömüldüğünü yakaladı: kasa sınırı dünya koordinatlı köşelerden okunuyordu (`get_positions()` dünya aynasıdır, yerel olan `get_positions_orig()`), teker noktası da kütle merkezi kaymasını ikinci kez alıyordu. Birim testi görmedi, çünkü sınırları elle veriyordu.
- **M2c açık:** `InputMap` üzerinden klavye ve kol, tek sürülen araç, girdi bırakılınca sıfırlama.
- Gerçek araba modeliyle deneme M4'te.

## 6. Sonraki halkalar

Trafik ve yapay zekâ sürücüsü, helikopter, tekne (W6 yüzdürme hazır), paletli araç, hasar ve kopan parça, motor sesi. M2 kabulünden önce başlanmaz.

## 7. Kalite kontrol

`CHARACTER_SYSTEM.md` §6 aynen geçerli: TESLIM satırında dosyalar, çağrı yeri, test çıktısı ve denenmeyen kısım.
