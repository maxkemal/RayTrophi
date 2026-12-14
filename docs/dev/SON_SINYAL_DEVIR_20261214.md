# Son Sinyal · 14 Aralık 2026

Faz 1–2 kodlandı. Ortak yüzey teması ve oyuncu/NPC adım sesleri dört yerel
sahneye bağlandı. 12 yüzey × 4 varyasyon, 65 cm temas aralığı. Kullanıcı ilk
derlemede kar ve izleri doğruladı. Canlı IPC testinde 8 cm kar ve `snow` seçildi.
Kamera sabitken 22,56 m çim ve 39,65 m beton adımları ölçüldü. Eski sınır 40 m idi.

**İlk iş** Kar sentezi, ses ritmi ve 12 m NPC sınırı için kullanıcı x64 Release
Player'ı artımlı derleyince RoadValley'de kamera sabitken dış terminalden
`python -B scripts/test/test_surface_contacts.py --live --idle` çalıştır.
Eski Player oturumundan sahneyi kaydetme. [Dinleme kontrolleri](SURFACE_CONTACTS.md)
ile yakın devriye, taze ve sıkışmış karı karşılaştır. Shader değişmedi.

**Kurtarma** Alt ajanın hatalı yazdığı ana sahne, Exterior ve RoadValley
kurtarıldı, ses geçişi uygulandı. Önceki hâllerin kurtarma kopyalarını
`.tmp/son_sinyal_recovered_1214/` altında koru. Exterior dört arşiv türeviyle
doğrulandı, özgün hash yok. Dokunulmayan ikili dosyalarda önceden var olan
`ss_cell_17` farkı Exterior testini düşürüyor. Sahne geçişini tekrarlama.

Sonraki konu [yol haritasında](SON_SINYAL_ROADMAP.md) faz 3, kar ve çamurda
hareket direnci. Önce canlı test sonucunu ve kullanıcının yönlendirmesini al.
