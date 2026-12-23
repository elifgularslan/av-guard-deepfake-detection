# SyncNet tek model demosu

Önce README.md ortamlarını kurun. V6 dosyaları local/v6/manifest.csv ve outputs/v6/baselines/B2.csv yerelde hazır olmalıdır. Bu iki dosyayı ve üretilen HTML raporlarını Git'e eklemeyin.

    .\.venv\Scripts\python.exe -m live_demo.decision data/pilot29/original.mp4
    .\.venv\Scripts\python.exe -m live_demo.decision data/pilot29/fake.mp4

Dosya seçici için video yolunu kaldırın. Mevcut tam mod çıktısını tekrar kullanmak için yalnızca kendi ürettiğiniz yerel raporu --report outputs/live_demo/demo_DOSYA.html ile seçin. Hızlı modda karar yoktur.

B2 = eksi SyncNet güveni. Mevcut integration.evaluate.cutoff, 52 pilot dışı klibin tümünde F1 değerini en yüksek yapan eşiği belirler. Düşük veya eşit güven değiştirilmiş tahminidir. Arama sınırında veya geçersiz ölçümde karar yoktur. Gecikme, EAR ve MAR bu kararda girdi değildir. 52 klip üzerinde yeniden ölçülen uyum bir test sonucu sayılmaz. Daha önceki kat bazlı sonuçlar ayrı tutulmalıdır. Video29 geliştirme sırasında incelendiği için bağımsız bir doğrulama kümesi değildir.
