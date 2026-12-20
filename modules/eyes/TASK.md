# Serranur · @serra888 · Göz analizi ve maske doğrulama

Dal `feature/eyes-serra` · Hedef `develop` · Yalnız `modules/eyes/` · İnceleyen Ezgi

İlk teslim 21 Aralık 18.00 TSİ. Ezgi’nin eşleme tablosunu beklerken kendi seçtiğin izinli bir klipte çalış. Ortak pilot gelince aynı testi tekrarla.

- [ ] Kendi ortamında yüz noktalarını çıkar. Model ağırlıklarını local/ altında tut. Bir karede üst–alt göz kapağı ve göz köşelerini işaretleyip indeksleri README'de açıkla.
- [ ] Her göz için EAR = (iki dikey mesafenin toplamı) / (2 × yatay mesafe). Kapalı kareleri ardışık olaylara dönüştür. Kare hızını sabit varsayma. Görünmeyen yüzü kırpma olarak sayma.
- [ ] Her üreticiden bir gerçek–sahte–maske üçlüsünde başlangıç, orta, son ve müdahale geçişlerinde maskeyi bindir. Boyutu, değişen pikseli ve sıkıştırma hatalarını incele. Tüm adaylara genişlet. Sorunlu ID ve gerekçeyi özel kanaldan Ezgi’ye ilet.
- [ ] 22 Aralık 18.00. İris içindeki parlak bölgeleri eşikle, merkezleri göz genişliğine göre normalize et. Baş pozu, gözlük veya yetersiz piksel durumunda yansıma ölçümünü dışla. Kırpma süresi, sıklığı, yansıma farkı ve kaliteyi ayrı kaydet.
- [ ] 23 Aralık 12.00. Eğitim grubunda belirlenen yöntemle skor üret. Kısa klipte hiç kırpmamayı tek başına sahtecilik sayma. Gözler değişmemişse bunu sonuç olarak raporla.

Teslim dosyaları bu klasörde run.py, requirements.txt, test_eyes.py ve README.md. Testler açık/kapalı göz, sıfır genişlik, görünmeyen göz ve zaman damgası içersin. CSV'leri Git'e koyma.

    python -m modules.eyes.run --input data/pilot.mp4 --clip pilot --duration-ms 15000
    python contract.py pilot 15000 --branch eyes

Kaynak https://arxiv.org/abs/1806.02877
