# KAVAL-1 / 1,3 — eklem bandı ve şahlanma kuyruğu

**KISMİ:** Atın kavalı katı, ön bilekte 100° gerçek çapraz kesişim sıfır ve iki eklemde yerel hacim sınırı geçildi. Arka eklemde girişim ve ön/arka ters yüz sınırı geçilmedi. Diğer on tür ölçüldü; güvenlik için yeni veri pasif, önceki çalışma ağları bit eşit. Üçüncü geometri denemesi yok.

## Yol ve veri

- `scripts/character/body_cage.py` içinde `tight_joints(rig,points,weights,body)`, son Catmull-Clark bölmesinden sonra ve max4 öncesi. `RayTrophiStudio/source/src/Animation/BodyCage.cpp` içinde aynı işlem, son bölmeden sonra ve skinParts/strongest öncesi. Geniş başlık/ABI, rig tanımı, geometri/topoloji ve baş/göz değiştirilmedi.
- `bodies/{bear,cat,dog,fox,hare,horse,jackal,lynx,puma,red_deer,wolf}.json`: `joint_band.enabled` yalnız atta true; diğer on tür false. Ön [0.25,0.19,0.18,0.25,0], arka [0.27,0.19,0.18,0.25,1.5]. İlk dört değer sırasıyla bileğin üst/alt ve parmak ekleminin üst/alt komşu kemik uzunluklarına oran; beşinci arka topuk çıkıntısının posterior ağırlık ötelemesi. Tahmin; ölçülmüş biyolojik sabit değil. Kuşlar ve bandı olmayan gövde olduğu gibi kalır.
- Dinlenme kemiği boyunca projeksiyon, iki cubic smoothstep. Yalnız seçili bacağın lower/wrist/toe/tip toplam ağırlığı >0.98 olan köşeler. Ayak uç ağırlığının mevcut toe/tip oranı korunur; her köşede max4 ve toplam1. Kaval ortası geometrik olarak tamamen tek wrist kemiğine taşınır, kavalın dünyadaki hareketi rijit kalır.
- AĞ-1 özel prototipi kendi hinge ağırlığını tekrar kurduğu için, onun **son** topoloji/bölmesi sonrasında aynı public helper bir kez çağrılır. Ham dönüşüm idempotent; ancak max4 öncesi/sonrası eligibility .98 farklı olabilir (atta max0.019654, geyikte0.019725). Zaten doğrudan `body_cage.make` üretilmiş son ağın üstüne ikinci kez çağrılmamalı. Canlı sayfa skin ve muscle bağlantıları root tarafından korunur.
- Aday2'de iç tarafın üst bandı yerel yarıçapla 1.5× büyütüldü, geçiş trapezoidal türevle yumuşatıldı. Daha geniş ölçüm zarfında ön ters 0, hacim kaybı %20.60; arka ters187 ve kayıp %54.43. Geniş zarf ilk adayın hacmiyle birebir kıyaslanmaz; çözüm kabul edilmedi. Daha az zararlı aday1 saklandı, yeni halka eklenmedi.

## Gerçek ağ ölçümü

`python -B scripts/test/check_joint_bands.py --out docs/dev/.captures/kaval1_review/joint_metrics.json` — 11 tür, 44 bacak, 28.11 s, 40 FAIL/44. Çıkış1 bilinçli: başarısız kalite kapısı. Her türde yeni adayın rest mesh konumları/yüzleri eskiyle bit eşit; weights normalize, max4, sonlu. On pasif tür ayrıca gerçek `make` yolu ile eski points/faces/weights bit-eşit PASS.

Metrik: wrist→toe eksenine projeksiyonla rest %20–80 orta bölge. İzole ön +100°, arka -100° kemik rotasyonu; aşağıdaki ölçü gerçek LBS. Seçili gerçek üçgenlerin merkezi rest bandında, bilek üst/alt sınırına %5 kaval payı eklenmiş. Bandın yönlü kesik kenarları her sınır halkasının merkezine kapatılır; işaretli yerel hacim (tüm gövde değil). Ters üçgen = deforme yüz normalinin aynı kemik ağırlığıyla taşınmış referans normaline skaler çarpımı ≤0; saf rijit dönüş yanlış ters sayılmaz. Gerçek kesişim yalnız atta ayrıca komşu olmayan strict edge/triangle kesişimi ile ölçüldü; koplanar çakışma bu testte sayılmaz.

Her iki yan aynı sayı; tabloda sol taraf. Rigid orta bölge: adayın rigid/tüm köşe sayısı. Hacim: eski→aday kayıp %. Ters: eski→aday.

| Tür | Etkin | Ön rigid | Ön ters | Ön hacim | Arka rigid | Arka ters | Arka hacim |
|---|---|---:|---:|---:|---:|---:|---:|
| bear | pasif | 410/410 | 96→107 | 17.16→6.54 | 436/436 | 78→305 | 19.34→77.07 |
| cat | pasif | 374/374 | 56→56 | 19.31→12.05 | 386/386 | 52→40 | 12.29→10.44 |
| dog | pasif | 374/374 | 18→0 | 16.62→10.32 | 426/426 | 53→46 | 11.68→18.13 |
| fox | pasif | 370/370 | 20→20 | 15.57→9.81 | 403/403 | 52→48 | 5.52→36.21 |
| hare | pasif | 366/366 | 18→10 | 16.10→9.93 | 383/383 | 0→14 | -1.23→44.68 |
| horse | açık | 288/288 | 18→10 | 14.59→12.52 | 341/341 | 44→49 | 14.65→10.96 |
| jackal | pasif | 359/359 | 12→10 | 15.28→10.36 | 443/443 | 17→82 | 12.23→25.07 |
| lynx | pasif | 378/378 | 44→44 | 19.73→12.95 | 386/386 | 52→43 | 14.02→7.09 |
| puma | pasif | 374/374 | 56→56 | 19.29→12.20 | 386/386 | 52→39 | 12.60→10.12 |
| red_deer | pasif | 289/289 | 6→0 | 14.29→12.09 | 341/341 | 31→2 | 14.68→11.85 |
| wolf | pasif | 372/372 | 18→10 | 16.37→10.33 | 378/378 | 40→37 | 13.66→13.60 |

At 23.002 köşe; 5.728 ağırlık satırı değişik. Ön kaval 288/yan (%100) tamamen wrist, önce 0/288, min .826649; arka 341/yan tamamen wrist, önce 144/341, min .547527. Ön 1152 üçgen, kapalı hacim 1.379800 L; arka 1241 üçgen, 2.437803 L. Ön kayıp %14.586→12.523, arka %14.652→10.957. Ön ters18→10, kesişen üçgen çifti39→0; arka ters44→49, kesişen çift34→45. Dolayısıyla hacim PASS, orta kaval PASS, ön gerçek kesişim PASS, arka kesişim/iki bölge ters yüz FAIL. Arka calcaneus 81 köşe/yan, eski wrist medyan .123826, yeni .986550; minimum .015331→.575845. Bütün çıkıntı tam katı olamadı.

Özellikle ayı arka eski %19.34→77.07 hacim ve 78→305 ters, tavşan −1.23→44.68, tilki 5.52→36.21, çakal 12.23→25.07. Bu yüzden diğer on türde kayıtlı aday **etkin değil**. Dört bacağın hepsi ölçümde opt-in açıldı, son üretim yolu eski korunuyor. Daha geniş arka bandın eklem geometrisi ve hacim koruma ile ayrı çözülmesi lazım; mevcut eşik gevşetilmedi.

## Rear kuyruğu

At `motions/horse.json` artık miras aldığı `rear` eylemini aynı zaman, eklem, ayak ve gövde kanallarıyla tamamıyla kopyalar; yalnız yeni `tail_base` kanalı, pitch anahtarlarının -1.08 katı. Tahmin: yerçekimi doğrultusuna dönmek için ilk kuyruk ekleminde gövde eğimini telafi, küçük arka pay. `rig_actions.py` ve `RigMotionSolver.cpp` yalnız bu isteğe bağlı kanal varsa mevcut tail.1 rotasyonuna ekler. Tür adı/eylem adı motor içine gömülmedi. Diğer kliplerin veri ve hesap yolu değişmedi.

217 kare, 3.6 sn. Pitch <−40° tepe bölgesinde kuyruk ucu köküne göre eski +417.78…+559.61 mm öne, yeni −122.67…−107.56 mm geriye. Tüm tepe segmentlerinin maksimum dy −155.61 mm, dz −13.14 mm; her segment aşağı ve arkaya, artık bacak arasına doğru öne katlanmıyor. Tüm klipte tip ileri max −67.02 mm. Zeminden min kuyruk yüksekliği 322.60 mm. Kuyruk dışındaki bütün joint pozisyon ve rotasyonları 217 kare bit-eşit PASS.

## Denetimler ve teslim

- `check_joint_bands.py --self-test`: PASS (gerçek iç kesişim, ayrılmış üçgen, saf rijit dönüş hacim/normal kontrolü).
- `check_joint_bands.py`: 28.11 s, 11 tür/44 bacağın sert 100° ölçümü: 4 PASS (köpek ve kızıl geyik ön iki taraf), 40 FAIL. On pasif default bit-eşit; atın kaval/hacim kabulü geçiyor, ters yüz ve arka kesişim geçmiyor.
- `python -B scripts/test/check_action_jumps.py --species horse --top 4`: PASS 20 action 0 FAIL, 36.67 s; ROLL/LIE 0/32; max32.42mm %2.45/4.
- C++ `cl /nologo /std:c++20 /EHsc /Zs /I RayTrophiStudio\source\include ...BodyCage.cpp ...RigMotionSolver.cpp`: PASS. Güvenli enabled guard eklendikten sonra BodyCage.cpp tekrar /Zs PASS. Derleme, link, Studio/live IPC yapılmadı; gerçek C++ runtime karşılaştırması kullanıcı derlemesine bağlı.
- Sayısal kanıt: `docs/dev/.captures/kaval1_review/joint_metrics.json`. Görsel (KAVAL-1 tüm paket): `docs/dev/.captures/horse_live/index.html` root tarafından güncelleniyor; bu rapor yalnız 1 ve 3 maddeleri.
