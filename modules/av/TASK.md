# Ezgi · @EzgiYz · Veri, dudak-ses uyumu ve entegrasyon

Dal `feature/av-ezgi` · Yalnız `modules/av/`. Ayrı dal `feature/integration-ezgi` ortak dosyalar için. İki PR da develop'a. İnceleyen Serranur veya Elif.

- [ ] 20 Aralık. audit.py çalıştır. 1 ve 21 numaralı adaylardan başlayarak iki yöntemi ve bir ses örneğini doğrula. 22 ve 32 karışıklığını çöz. Ortak pilotun kimliği, süresi ve özel konumunu ekibe bildir. Kaynak, kişi, ses donörü, izin, yöntem ve gerçek etiketleri doğrula. En az 25 farklı geçerli üçlü koşulu riskteyse bugün bildir.
- [ ] 21 Aralık 12.00. Özel eşleme tablosu ve grup bölmelerini paylaş. Gruplamadan önce aynı kaynak, kişi veya ses donörünü paylaşan bileşenleri birleştir. Test gruplarından eğitim ve eşik seçimi yapma.
- [ ] 21 Aralık 18.00. Ağız açıklığı/genişliği ve elle doğrulanmış /p,b,m/ kapanma zamanlarıyla pilot. Yüz noktaları için Serranur'un dalını bekleme. İki modülde ortak indeks ve saat sözleşmesini yazılı paylaş.
- [ ] 22 Aralık 18.00. B1 Agarwal–Farid kapanmama oranı ve B2 SyncNet güven/gecikme sonuçlarını ayrı üret. Fonem yoksa ölçülemedi olarak raporla. ±80 ve ±160 ms kontrol kaymalarıyla yön ve hatayı test et. Önceden eğitilmiş model ve uyarlamaları belgele.
- [ ] 23 Aralık 12.00. Üç skoru birleştir. Eşit ağırlık, kalite ağırlığı ve tek tek çıkarılan dalları karşılaştır. Aynı test gruplarında üç baseline, kapsam, F1, precision, recall, ROC-AUC ve hata matrisi. Tek sınıfta AUC verme.
- [ ] 24 Aralık. Gerçek pilot, yanlış alarm ve sınırlılıklar ile prova. develop → main PR. Yedek olarak yerel sonuç ve demo kaydı tut.

Teslim modules/av altında run.py, baselines.py, requirements.txt, test_av.py, README.md. Entegrasyon dalında ortak testler, karşılaştırma, rapor ve demo.

    python -m modules.av.run --input data/pilot.mp4 --clip pilot --duration-ms 15000
    python contract.py pilot 15000 --branch av
    python contract.py pilot 15000
