# V6 sonuç denetimi

Proje kökünden Python 3.13 ortamıyla çalıştırın. Son parametre yeni bir klasör olmalıdır.

```powershell
.\.venv\Scripts\python.exe -m integration.audit52 .\local\v6\manifest.csv "$HOME\Downloads\Audio_Results_52.zip" .\outputs\fusion_v1\decisions.csv .\outputs\audit52
```

- groups.csv bilinen kimliklerin katlar arasında tekrarlanmasını denetler. Kaynak ve kişi sayısı 26, grup sayısı 25. Çapraz eşleştirilmiş iki kaynak aynı grupta. Ses donörleri 52 kaydın tamamında bilinmiyor. Manifest kontrolü eğitim sürecinin tamamını doğrulamaz.
- intervals.csv, 12 Wav2Lip klibinin her birinde pozitif kaliteye sahip iki saniyelik pencereleri karşılaştırır. Pencerenin tamamı ses değişim aralığının içinde veya dışında olmalı ve sınıra en az 250 ms uzak kalmalıdır. Önce her klip içindeki pencere skorları, sonra klipler eşit ağırlıkla ortalanır. Örtüşen pencereler bağımsız örnek sayılmaz.
- 12 klibin 11’inde aralık içi skor daha yüksek. Ortalama 0,839 ve 0,305. c036 için dışarıdaki ortalama 0,999717, içerideki 0,999700. Yuvarlama farkı grafikte gizleyebilir. Klip içinde örnekleme hızı sabittir. Bu karşılaştırma bağımsız bir kodlama kontrolü veya ses klonlama doğrulaması sağlamaz.
- errors.csv üçlü kalite ağırlıklı tahminleri 0,50 eşiğinde denetler. Dört yanlış alarm ve dört kaçırma vardır. Hataların nedeni yalnızca skorlardan çıkarılamaz. İncelenen veriyle eşik değiştirilmedi.
