# Kontrol rigi stüdyosu: canlı ve araç için tek kontrol sistemi

> **Durum:** AKTİF 2026-12-28 — tasarım ve görseller kullanıcı onaylı; K1 ve K3a sırada (Antigravity)

Hedef Maya/Blender düzeyi: animatör kemiğe değil **kola** dokunur. Kurt, insan, böcek, kuş ve araç aynı kol dilini, aynı paneli ve aynı zaman çizelgesini kullanır.

## 1. Bugünkü durum (28 Aralık, derleme 23, canlı bakıldı)

**Çalışan çekirdek (korunur):** iki kemik IK, çok eklemli zincir (FABRIK), nişan, eğri biçimi, IK/FK geçişi ve eşleme, dirsek/diz yönü, temas, eklem sınırları, ayna, otomatik anahtar, parmak grubu, ağırlık araçları, sayısal kol (`rig.get_driven_controls`). Kurtta ön ayak, omurga ve kuyruk IPC'den çekildi: gövde izledi, hedef hatası 0.

| # | Eksik | Kanıt |
|---|---|---|
| 1 | Üretilen canlıda **hiç kol yok** | `rig.create_body wolf` sonrası `get_controls.controls = []` |
| 2 | Otomatik kurulum yalnız dört bacak veriyor; kök, gövde, göğüs, baş, kulak, çene, göz, kuyruk yok | `rig.create_controls` → 4 satır |
| 3 | Bacak kolu bilekte; pati pasif kalıyor, ayak yuvarlama yok | ekran: hedef halkası bilek/topukta |
| 4 | Bütün kollar aynı halka; hangi kol ne yapar okunmuyor | `shape: ring`, altısı da |
| 5 | Panel yalnız kemik ağacı gösteriyor; seçili kolun değeri, IK/FK'si, uzayı yok | Character Inspector |
| 6 | Kemik ağacı girintiden taşıyor, adlar kesiliyor; ayı "Canines" altında | ekran |
| 7 | Aşama listesi tür kataloğunun altında, 1080p'de yarısı ekran dışında | ekran |
| 8 | Gelişmiş araçlar ayrı Animation panelinde, 20 dosyaya dağınık; iki panel birbirini bilmiyor | `Rig*UI.cpp` / `CharacterStudioPanel.cpp` |
| 9 | Alt zaman çizelgesi karakteri izlemiyor ("Track: Default_Cube") | ekran |
| 10 | Aşama IPC'den değişmiyor, `character_studio` dışındaki sekmeler IPC'den açılmıyor | `editor.set_properties_tab` |
| 11 | Araçta hiç panel ve viewport kolu yok; yalnız `mech.*` | kod |
| 12 | Çoklu kol seçimi, uzay değiştirme, poz kitaplığı, kısıt yığını, kol biçimi düzenleme yok | kod |

## 2. Sözleşme: `ControlRig`

Kemik, araç kanalı ve tarif ölçüsü aynı kol listesine bağlanır. Çözücü yeniden yazılmaz; kol bir **sunum ve yönlendirme** katmanıdır, kendi poz verisini tutmaz.

| Alan | Anlam |
|---|---|
| `id`, `label`, `group`, `side` | kimlik ve ağaç; ayna eşi `side`'dan |
| `level` | `primary`, `secondary`, `detail` (görünürlük katmanı) |
| `shape`, `size`, `offset` | çerçeve, kök oku, ayak tabanı, el kutusu, yay, göz hedefi, sürgü, teker halkası |
| `binding` | `ik`, `fk`, `chain`, `aim`, `driven` (canlı) · `mech` (araç kanalı) · `recipe` (üretim ölçüsü) |
| `channels[]` | ad, birim, alt/üst, varsayılan, kilit, anahtarlanabilir mi |
| `space` + `spaces[]` | dünya, kök, gövde, göğüs, baş, nesne; geçiş görünen pozu korur |
| `constraints[]` | sıra, ağırlık: konum/dönme/ölçek izleme, sınır, mesafe, nişan, yüzeye oturma |
| `readonly` | motorun hesapladığı değer (teker dönüşü, devir): görünür, çekilmez |

Kurallar: kol takımı **anatomi rollerinden/araç tanımından kendiliğinden** kurulur; `create_body` ve `mech.create` sonunda hazırdır. Elle eklenen ve değiştirilen kol ayrıca saklanır, yeniden üretimde ezilmez. Kaydet/aç ve geri al tek hareket.

## 3. Kol takımları

- **Dört ayaklı:** kök, kütle merkezi, kalça, göğüs, omurga biçimi, boyun, baş, bakış hedefi, kulak ×2, çene, dil, kuyruk (uç + eğri), kürek ×2, pati ×4, diz/dirsek yönü ×4. Pati kolunda: topuk–taban–parmak yuvarlama, yana yatma, parmak kıvırma/açma.
- **İnsan:** aynısı + köprücük, el, parmak grupları, ayak yuvarlama.
- **Kuş:** kanat aç/kapa, bilek, tüy yelpazesi, kuyruk yelpazesi. **Böcek:** altı ayak + yürüyüş fazı, kanat, anten, çene.
- **Araç:** kök, gövde (yaylanma/yatma), dört teker halkası (süspansiyon), direksiyon yayı, kaput/kapı/bagaj yayları, pedal, vites, lamba, silecek. Teker dönüşü yoldan gelir, salt okunur. **Uçak:** kumanda yüzeyi yayları, takım, gaz.

## 4. Ekran

Studio viewport'u ve mevcut tema; Animation panelindeki rig araçları buraya **taşınır**, kopyalanmaz.

| Bölge | İçerik |
|---|---|
| Üst | Karakter/araç seçimi, dört kip: **Kur** (ölçü, iskelet, bağlama), **Kontrol** (poz), **Canlandır** (klip, eğri), **Dene** (fizik/oyun) |
| Sol | Tıklanır siluet kol seçici; altında kol ağacı (arama, göz, kilit), katmanlar. Tür kataloğu yalnız "Yeni" ekranında |
| Orta | Kollar gövdenin üstünde; üzerine gelince ad ve etkilediği bölge. Kip düğmesine basmadan sürüklenir |
| Sağ | Seçili kol: kanallar (değer, kilit, anahtar noktası, sıfırla), uzay, IK/FK, yön, ayak yuvarlama, sınırlar, kısıtlar; "Gelişmiş" altında ham kemik |
| Alt | Yalnız seçili kolların anahtarları, eğri görünümü, poz kitaplığı (uygula, harmanla, ayna) |

**Tek yönetici (kullanıcı kararı, 28 Aralık):** Character Studio karakterle ilgili tek paneldir. Properties'teki ayrı rig/kemik düzenleme sekmesi (`RigUI::drawRigEditing`) ve Animation panelindeki rig bölümleri **sökülür**; kısayol ya da menüden gelen "Edit bones" Studio'yu **Kur → İskelet** adımında açar.

- **Kur** adımları: Ölçü · İskelet (kemik ekle, taşı, adlandır, bağla, ayna, eklem sınırı) · Bağlama (ağırlık) · Yüzey · Yüz.
- Dışarıdan alınan ya da türü bilinmeyen iskelet de burada açılır; ölçü adımı yoksa gizlenir. Bu olmazsa ikinci panel geri gelir.
- Kip değişince seçim korunur: Kontrol'de seçili pati, İskelet'te onun kemiğidir. İskelet değişince kollar ve ağırlık yeniden kurulur, elle yapılan ekler korunur; klipler etkilenecekse önce söylenir.
- Tek etkin kip çekirdektedir (`rig.get_mode`); panel ve viewport ondan okur.

Etkileşim: tek tık seç, Shift ekle, sürükle taşı, G/R/S, X/Y/Z eksen, çift tık karşı eş, Ctrl yavaş, Alt+G/R/S sıfırla, I anahtar, F odaklan, H gizle. Sol kırmızı, sağ mavi, orta sarı, seçili turuncu (bugünkü viewport dili). Dolu kısayol varsa mevcut Studio kısayolu kazanır.

Görsel hedef (yerel, repoya girmez): `local_assets/ui_reference/ui.html` + üç PNG (Control, Build → Skeleton, araç Control). Zemin kareleri motordan, arayüz taslaktır; değerler örnektir. Renkler sabit yazılmaz, etkin temadan okunur.

## 5. Fizikle birleşme

Araç Dene kipindeyken direksiyon, süspansiyon ve teker kolları fiziği **gösterir**; animatör bir kola ağırlık vererek devralır (0 fizik, 1 el). Canlıda aynı ağırlık ragdoll, ayak basma ve ikincil hareket (kulak, kuyruk) için kullanılır. Fizik sonucu klibe pişirilir, sonra kollarla düzeltilir.

## 6. Paketler (her biri IPC, Python, yetki, betimleme ve panelden aynı anda)

| Paket | İçerik | Bağlı |
|---|---|---|
| K1 | Kol sözleşmesi, `control.*` okuma/yazma/seçme; canlıda otomatik tam takım; kök, kütle merkezi, göğüs, baş | — |
| K2 | Viewport: biçimler, üzerine gelme, çoklu seçim, eksen kilidi, siluet seçici | K1 |
| K3 | Panel: dört kip, sağ kol denetimi; dağınık rig bölümleri taşınır; aşama ve sekmeler IPC'den | K1 |
| K4 | Araç sağlayıcısı: `mech.*` kanalları kol olur; araç aynı panelde | K1 |
| K5 | Pati/ayak yuvarlama, uzay değiştirme, kulak/kuyruk/kürek/bakış | K1 |
| K6 | Zaman çizelgesi seçili kolu izler, eğri, poz kitaplığı, ayna, pişirme | K2, K3 |
| K7 | Kol ve kısıt düzenleme; ölçü kolları (`recipe`), araç tarifi motora | K3, K4 |
| K8 | Fizik/el ağırlığı, ragdoll ve sürüş kaydı | K4, K6 |

## 7. Kabul

1. Yeni kurt ve yeni araç açılınca, tek ayar yapmadan bütün kollar ekranda ve `control.list`'te.
2. Uzay ve IK/FK geçişinde görünen poz oynamaz (konum farkı < 0,1 mm, dönme < 0,05°).
3. Gövde kolu çekilirken dört pati yerinde kalır; kayma < 1 mm.
4. Panelden değişen her değer IPC'de, IPC'den değişen her değer panelde aynı; kaydet/aç sonrası aynı.
5. Sinsi: kol hareket eder ama ağırlıksız kemiğe bağlıdır, hata çıkmaz. Test, her kolun en az bir görünür köşeyi oynattığını ölçer.
