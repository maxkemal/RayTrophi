# Next Build Checks — Kuşlar, Character Studio ve mekanik araç (15. derleme sonrası)

> **Durum:** CANLI — 2026-12-28 gün sonu. Aşağıdaki her madde kendi başına, boş sahnede koşar.

1. **Araba yere oturur ve yürür:** `python -B scripts/test/rt_mech_drive_ipc.py` → `SUMMARY PASS`. `rests_on_wheels` FAIL ise teker bağlantı noktası ya da kasa sınırı yine dünya koordinatından geliyor. En sinsisi: sürüş maddeleri geçer, araba zeminin altında gider.
2. **Mekanik temel:** `python -B scripts/test/rt_mech_ipc.py` → 10 m yolda teker 3,4387 rad (mod 2π).
3. **Kuşlar Yaşayan Dünya'da:** `python -B scripts/test/rt_birds_ipc.py` → 7/7. Sonra Valley sahnesinde konan bir kargayı yakından izle: ayak yerde, bacak zamanında iner. Studio donup kapanırsa `SceneLog.txt` içinde `model table:` ve `Device lost` ara.
4. **Character Studio:** `python -B scripts/test/rt_character_studio_ipc.py` → PASS. Elle: şahin seç; kemikler kapalı gelir, kemik ağacı öneksiz, hareketler listelenir, sağ panel tam boy.
5. **Oyun kolu:** şimdilik gaz, direksiyon ve el freni bırakılınca takılı kalır (M2c bekliyor); bunu yeni hata sanma.
6. **Player:** Valley açılır, karga ve şahin uçar. Player bu partide canlı denenmedi.
