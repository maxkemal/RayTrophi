# Fiziksel Animasyon API'si

Bu belge `anim.physical.*` IPC yöntemlerini ve gömülü Python karşılığını
tanımlar. Servis, mevcut iskeletli bir karakterin pozunu küçük yay tepkileriyle
değiştirir. Genel bir insan/humanoid varsayımı yapmaz; hedef karakterin
yüklenmiş iskelet düğümleri ve animasyon denetleyicisi kullanılabilir olmalıdır.
Tam sahne çarpışması, otomatik humanoid kurtarma veya robot-özel davranış bu
API'nin parçası değildir.

## Yüzeyler

IPC çağrısı JSON-RPC gövdesindeki alanları doğrudan parametre olarak alır:

```json
{"method":"anim.physical.status","params":{"character":"Hero"}}
```

Python'da her işlem tek bir sözlük alır ve sonuç sözlüğünü döndürür:

```python
import rt

rt.anim.physical.configure({
    "character": "Hero",
    "max_deg": 24.0,
    "frequency_hz": 4.0,
})
rt.anim.physical.impact({
    "character": "Hero",
    "bone": "Hero_spine_02",
    "direction": [1.0, 0.0, 0.0],
    "strength": 0.5,
})
# Animasyon ilerledikten sonra ayrı bir çağrıda durumu okuyun.
print(rt.anim.physical.status({"character": "Hero"}))
# Deneme sonunda rt.anim.physical.reset({"character": "Hero"}) çağırın.
```

IPC yöntemleri:

| Yöntem | Yetki | Sonuç |
|---|---|---|
| `anim.physical.configure` | `SceneWrite` | Yapılandırılmış durum |
| `anim.physical.impact` | `SceneWrite` | Güncel durum |
| `anim.physical.status` | `Read` | Salt-okunur güncel durum |
| `anim.physical.reset` | `SceneWrite` | Kapatılmış durum |

Player bu dört yöntemi de kabul eder. Yapılandırma çalışma zamanına aittir;
proje dosyasına kalıcı olarak yazılmaz. Proje/karakter yeniden yüklendiğinde
yeniden yapılandırılmalıdır.

## `configure`

Zorunlu alan:

- `character`: boş olmayan, sahnedeki içe aktarılmış karakter adı.

İsteğe bağlı alanlar ve sınırlar:

- `target`: boş olmayan olay hedefi adı. Belirtilmezse `character` kullanılır.
- `max_deg`: `1..60`, varsayılan `18`; yay açısının üst sınırı (derece).
- `frequency_hz`: `0.5..15`, varsayılan `3.5`.
- `propagation`: `0..0.8`, varsayılan `0.35`; darbenin üst kemiklere aktarım oranı.
- `event_strength`: `0..1`, varsayılan `0.45`; otomatik olaylardan üretilen darbe gücü.
- `sole_m`: `0..0.5`, varsayılan `0.08`; denge ayak tabanı mesafesi.
- `ground_y` düşüş düzleminin dünya uzayındaki yüksekliğidir. Aralık
  `-100000..100000` metredir. Ayaklar zemini sahnenin Jolt dünyasında sorgular.
- `fall_speed`: `0.5..20`, varsayılan `2.8`.
- `legs`: tam iki öğeli dizi. Her öğe `hip`, `knee`, `foot` adlı boş olmayan
  düğüm adlarını taşır. Her üç düğüm mevcut ağırlıklı kemik olmalı ve zincir
  `hip -> knee -> foot` olmalıdır; iki bacakta düğüm tekrarı yasaktır.
- `arms` isteğe bağlı bir veya iki kol zinciridir. Her zincir `shoulder`, `elbow`,
  `hand` alanlarını taşır. Bunlar üst kol, ön kol ve elin doğrudan bağlı, ağırlıklı
  kemikleridir. Üçü de `links` içinde kök dışında tanımlanmalıdır. Zincirler
  arasında veya bacaklarla kemik paylaşılmaz. Mixamo örneğinde sol zincir
  `LeftArm → LeftForeArm → LeftHand` şeklindedir. Omuz kuşağı bağlantısı
  `LeftShoulder` üst kolun ebeveynidir. Kemiklere içe aktarma önekini ekleyin.
- `links`: isteğe bağlı `2..32` öğeli düşüş/bağ zinciri. Her öğe `bone` ve
  isteğe bağlı `axis`, `mass`, `radius`, `limit_deg` taşır. `mass` aralığı
  `0.05..100`, `radius` `0.01..0.5`, `limit_deg` `1..150`'dir. İkinci ve sonraki
  öğeler, önceki öğeler içinde bulunan ebeveyn kemiğe bağlanmalıdır; bu durumda
  `axis` üçlü ve sıfır olmayan vektör olmalıdır. `links` kullanılıyorsa
  `ground_y` de gönderilmelidir. İlk bağlantıda eksen verilmez. Sonrakilerde eksen
  ebeveynin yerel uzayındadır. Küreler üst üste gelmeyecek yarıçaplar seçin.

Ek alanlar reddedilir. Sayısal değerler sonlu olmalıdır. Yapılandırma için
karakterin animasyon denetleyicisi, iskelet düğümleri ve ağırlıklı kemiği
olmalıdır. Harici beden pozu, rest-pose görünümü veya etkin rig-pose düzenleme
karakteri sahipleniyorsa yapılandırma reddedilir.

Başarısızlık kodları:

- `physical_character_required`
- `unknown_character`
- `physical_requires_skinned_character`
- `physical_pose_owned`
- `invalid_physical_profile`

## `impact`

Zorunlu alanlar:

- `character`: yapılandırılmış karakter.
- `direction`: sonlu üçlü, her bileşen `[-1000000,1000000]` içinde ve toplam
  uzunluğu en az `0.00001`. Servis bunu normalize eder.
- `strength`: sonlu `0..1` içinde ve **sıfırdan büyük**.

Tam olarak bir hedef türü seçilmelidir:

- `bone`: boş olmayan ve karakter iskeletinde bulunan ağırlıklı kemik adı.
- `point`: dünya uzayında sonlu üçlü; en yakın değerlendirilen ağırlıklı kemik
  ve kemik parçası seçilir. Eşitlikte kemik adı sıralaması kullanılır.

İsteğe bağlı `fall` boolean değeridir ve varsayılanı `false`'tur. `fall:true`
için yapılandırmada en az iki geçerli `links` öğesi bulunmalıdır. Nokta darbesi
tam sahne çarpışma testi yapmaz; yalnızca gönderilen noktayı mevcut pozla
eşleştirir.

Başarısızlık kodları:

- `physical_not_configured`
- `invalid_physical_impact`
- `physical_links_required`
- `physical_busy`

Bir aktörün en fazla 16 bekleyen darbesi vardır. Dolu kuyruk veya etkin düşüş
sırasında yeni darbe `physical_busy` ile reddedilir. Darbe kabul edilse bile
uygulanan görsel tepki, sonraki animasyon güncelleme adımında oluşur; IPC
yanıtı yalnızca komutun kuyruğa alındığını gösterir.

## `status` ve `reset`

Her ikisi de yalnızca `character` alanını kabul eder. `status` aşağıdaki
alanları döndürür:

```json
{
  "character":"Hero",
  "configured":true,
  "bracing":false,
  "defeated":false,
  "state":"reacting",
  "peak_deg":4.2,
  "last_bone":"Hero_spine_02",
  "joint_position":[0.0,1.1,0.0],
  "balance_margin_m":0.0,
  "diagnostic":"",
  "pending":0,
  "supports":0
}
```

`state` değerleri `balanced`, `reacting`, `stumbling`, `falling`, `ragdoll` ve
`recovering` olabilir. Son etkilenen eklem değerlendirilebiliyorsa `joint_position`
o eklemin güncel dünya konumunu taşır. `balance_margin_m` bacak takibinde öngörülen
kalça izdüşümünün destek alanı sınırına mesafesidir. Negatif değer dışarıda kaldığını
gösterir. `configured:false` iken sayısal ve metin durum alanları
varsayılan/boş değerlerdir. `diagnostic` özellikle poz henüz değerlendirilmemiş
olduğunda `waiting_for_pose` veya darbe kemiği mevcut pozda bulunamadığında
`bone_not_evaluated` olabilir. `supports`, gönderilen `legs` tanımlarından
şu an destek verenlerin sayısıdır; bacak tanımlanmamışsa sıfır olması hatayı
göstermez.

`bracing` düşüş yönüne göre en az bir kol motoru hedef aldığında etkinleşir.
İlk 0,38 fizik saniyesinden sonra motorlar serbest bırakılır. Bu alan elin yere
değdiğini kanıtlamaz. `defeated` NPC'nin ölüm klibi pozu devraldığında etkinleşir.
Bu sırada profil saklanır, darbeler `physical_busy` döndürür. Yeniden doğan NPC
eski düşüş ve yay hareketine devam etmez.

Kalkış denemesinde `supports` donmuş hedef pozun desteklenen ayaklarını sayar.
Motor, hedef kök ve en az bir ayak altında gerçek yüzey arar. Bacaksız profilde
kök sorgusu yeterlidir. Hedef yüksekliği ile zemin arasındaki tolerans 9 cm,
yüzey normalinin Y bileşeni 0,55 üzerinde olmalıdır. Engel veya destek kaybı
kalkışı keser. Koşullar yeniden sağlanınca kalkış tekrar denenir.

`reset` aktörü devre dışı bırakır ve etkin düşüş durumunu temizler. Ana poz bir
sonraki değerlendirmede görünür. Harici poz veya düzenleme görünümü pozu devralırsa
profil bırakılır. Yeniden etkinleştirmek için `configure` kullanılır.

| Tanı | Anlamı ve yapılacak kontrol |
|---|---|
| `ground_query_unavailable` | Sahne fiziğinin etkinliğini kontrol edin. |
| `leg_not_evaluated`, `fall_bone_not_evaluated` | Klip ve rig eşlemesini, sıfır ölçekli eklemleri kontrol edin. |
| `invalid_actor_transform` | Aktörün ölçek ve dönüşümünü kontrol edin. |
| `fall_setup_failed` | Zemin düzlemi, eklem yüksekliği ve Jolt gövde kurulumunu kontrol edin. |
| `fall_budget_exhausted` | Eşzamanlı düşüş sınırı doldu. Yerel tepki sürer. |
| `fall_ground_unreachable` | Altı fizik saniyesi içinde destek bulunamadı. Düzlemi kontrol edin. |
| `recovery_blocked` | Kalkış alanı dolu. Engel kalktığında sistem yeniden dener. |
| `recovery_no_support` | Hedefin altında taşıyıcı yüzey yok. Sahnenin gerçek çarpışma gövdelerini, `ground_y` ve `sole_m` değerlerini kontrol edin. |

## Otomatik olaylar

Servis ayrıca `character.hit` ve `physics.impact` olaylarını gözlemler. Olay
hedefi yapılandırmadaki `target` ile eşleşirse otomatik darbe kuyruğa alınır;
`physics.impact` için olayın pozitif `value` alanı `value/10` ile `0..1`'e
sınırlandırılıp `event_strength` ile çarpılır. Olay yönü ve noktası sonlu,
normalize edilebilir olmalıdır. İkincil fizik hedefleri yalnızca
`physics.impact` olayında kabul edilir. Bu yol da 16 darbeli aynı kuyruğu
kullanır.

## Doğrulama ve sınırlar

Çevrimdışı doğrulama, kaynakta aşağıdaki sınırların ve hata adlarının taranması
ile yapılabilir:

1. Boş/eksik `character`, bilinmeyen karakter ve iskeletsiz karakter
   reddedilmelidir.
2. `configure` için aralık dışı sayı, bilinmeyen alan, hatalı iki-bacak zinciri
   ve hatalı link ebeveyn zinciri reddedilmelidir.
3. `impact` için sıfır yön, sıfır güç, aynı anda `bone`+`point`, ikisi de yok,
   bilinmeyen kemik ve yanlış `fall` türü reddedilmelidir.
4. Kabul edilen bir darbe hemen durum döndürür; gerçek `reacting` ve sonra
   `balanced` geçişi animasyon saatine bağlıdır.

Çalışan uygulama doğrulaması için geçici, zaten animasyonlu bir karakter
ve o karakterin gerçek ağırlıklı kemiği gerekir.
`scripts/test/rt_probe_physical_animation_ipc.py` önce salt-okunur durumu alır, kendi
yapılandırmasını kurar, geçersiz istekleri sınar, bir kemik darbesi gönderir,
`reacting`/tepe açı değişimini ve sonrasındaki `balanced` durumunu bekler ve
sonunda yalnızca kendi yapılandırmasını sıfırlar. Bu doğrulama betiği tam sahne
çarpışmasını, humanoid kurtarmayı veya robot modelini doğrulamaz.

Gecikmeli/bekleyen durumlar hata değildir: `pending > 0` darbelerin henüz
animasyon adımında tüketilmediğini, `waiting_for_pose` ise iskelet pozunun o
anda yayınlanmadığını belirtir. Uygulama kapatılır veya karakter yeniden
yüklenirse çalışma zamanı aktörü ve bekleyen darbeler kaybolur.
