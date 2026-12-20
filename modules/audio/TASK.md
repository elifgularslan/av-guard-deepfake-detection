# Elif · @elifgularslan · Ses özellikleri ve LFCC-GMM

Dal `feature/audio-elif` · Hedef `develop` · Yalnız `modules/audio/` · İnceleyen Ezgi

İlk teslim 21 Aralık 18.00 TSİ. Kendi seçtiğin izinli bir konuşma klibinde başla. Ortak pilot gelince aynı testi tekrarla.

- [ ] FFmpeg ile mono PCM çıkar. Kaynak örnekleme hızını ve videoya göre ses başlangıç farkını koru. 16 kHz kopyada 25 ms çerçeve ve 10 ms kayma ile MFCC, delta ve delta-delta hesapla. Sessiz pencereleri işaretle.
- [ ] Her pencere için özet istatistikler, spectral flatness ve kullanılabilir bantta yüksek frekans enerji oranı üret. Örnekleme sınırını açıkla. Sessizlik ve eksik ses için kaliteyi sıfırla.
- [ ] 22 Aralık 18.00. ASVspoof DF LFCC-GMM yöntemini bağımsız çalıştır. İki sınıfın log olabilirlik farkını sahte yüksek olacak şekilde yönlendir. Kullanılan eğitim kaynağını, lisansı ve resmî yöntemden farkları yaz. Sentetik ses etiketi yoksa aynı gün bildir. Ses aktarımını klonlama olarak etiketleme.
- [ ] 23 Aralık 12.00. MFCC tabanlı kendi dalının skorlarını ve LFCC-GMM karşılaştırma sonuçlarını ayrı üret. Eğitim ve eşik seçimi yalnız Ezgi'nin verdiği eğitim gruplarında. Kişi ve ses donörü sızıntısını kontrol et.

Teslim bu klasörde run.py, baseline.py, requirements.txt, test_audio.py, README.md. Sessizlik, eksik akış ve sinüs testi ekle. CSV'leri Git'e koyma.

    python -m modules.audio.run --input data/pilot.mp4 --clip pilot --duration-ms 15000
    python contract.py pilot 15000 --branch audio

Kaynak https://github.com/asvspoof-challenge/2021/tree/main/DF
