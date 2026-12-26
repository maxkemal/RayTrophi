# Yaşayan Dünya: devir notu

> **Durum:** AKTİF — 2026-12-23. Claude'un bir sonraki oturumu için. Ayrıntı bağlantılarda, burada tekrar edilmez.

**Hayvan modelleri (2026-12-23):** `assets/fauna/models/{red_deer,wolf,fox}.glb` hazır, `bakeCreature` ile sınandı, motorda henüz çizilmiyor (G3). Poz tablosu 122–159 MB, hedef 35 (G4). Tüy yalnız Blender denemesinde. Üretim: `scripts/fauna/README.md`.

> **26 Aralık:** sıradaki aşama [CREATURE_STUDIO_PLAN.md](CREATURE_STUDIO_PLAN.md) (canlı üretimi + motor eksikleri, kapı 1–3).

## Durum
- 23 Aralık · Codex §4.0.7 E4–K2 kodu ve çevrimdışı denetimleri tamamladı. Son eski çalıştırmalar Player 11:15 ve Studio 11:20. Yeni kod kullanıcı tarafından tam x64 Release derlemesi bekliyor. Commit yok.
- 26 bağımsız betik geçti. ImGui 240 ve 640 pikselde, 1 ve 1,5 ölçekte fare ve klavyeyle geçti. Balık testi 264.128, ses testi 384.015 kontrol geçti. IPC 1.031 yöntem, 1.017 tarif. Player, Android ve include kontrolleri temiz.
- E4 proje ve ilerleme kaydında yığın ve konumu tutar. Play geri alma işlemi geçici nesneler silindikten sonraki simülasyon turunda tamamlanır. Aynı isimli kaynak mesh gerekir.
- S4 için fauna.animals.status.sound_events, X7 için tracks="auto", X8 için fauna.fish.get/set/status/around hazır. Çizim su öncesi raster yolunda. RT balığı dışarıda tutar. R8 sadece en yakın güneş kademesinde sadeleştirilmiş gövde kullanır.
- T9 ve R8 maliyetleri ile X8 gerçek su sorgusunun maliyeti canlı ölçülmedi. F2 eğimli göl testi gerçek RoadValley maliyetini ölçmez.
- Claude §4.0.7 mantığını inceledi, altı hatayı düzeltti (pano §4). Balık, hayvan ve envanter testleri, değişen dört dosyada Studio/Player `/Zs` geçti. Derlendi.
- Canlı test (13:18 Studio, 13:10 Player): betikler 12/12, RoadValley iki uygulamada çalışıyor. Bulunan ve düzeltilen: kuşlar tek noktada toplanıyor ve hiç konmuyordu, kuş/balık 10 Hz sıçrıyordu, Studio Playtest'te hayvan sesi yoktu. 14:23 sürümünde hepsi canlı doğrulandı, gerçek ses klipleri ve RT canlı ışığı (R9) da çalışıyor. RT'de gece gri parlama 14:35 sürümünde düzeldi. Açık: RT'de canlılar 2B damga, gölgede düz siluet; kalıcı çözüm geometriyi TLAS'a koymak.
- Antigravity, §4.0.7 içinde M2 ve N3 testlerini bu turda yazmadığını bildirdi. Bunlar ayrı iş kalemleri.

- 23 Aralık akşam: canlılar RT'de gerçek geometri + gece göğü YAZILDI, tek TAM derleme bekliyor (`NEXT_BUILD_CHECKS.md` ilk iki başlık). Boru hayvanlar geçici; gerçek model kuyruğu §4.0.8 (Codex I1→G1→G2, Antigravity T13→V1→A1→N4).

## Claude'un rolü
Karar, görev dağılımı, son değerlendirme. Okuma, canlı test ve günlük okuma **Sonnet alt ajanına**; ajan da yalnız gerekli yeri okur, bütün panoyu değil. Kod satır satır incelenmez. Uzun denetim koşma: kullanıcı durdurdu ("plana token kalmaz").

## Sıradaki adımlar
1. Kullanıcı derler (Studio + Player, artımlı). Panonun §3'üne "DERLENİYOR" satırı, bitince sil.
2. Canlı test: `NEXT_BUILD_CHECKS.md` başı, sonra `scripts/test/rt_living_all.py`; Studio boş sahne, ardından Player RoadValley. Hiç bakılmayanlar: hayvana çarpma, kaydet/aç, Vulkan RT, kelebeğe yakın çekim, kuş, iz, ses.
3. Commit yalnız kullanıcı isteyince; `git add -A` yok.
