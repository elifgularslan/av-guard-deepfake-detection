# AV-Guard · V6 füzyon deneyi

Proje kökünde, feature/integration-ezgi dalında, V6 göz ve AV sonuçları hazırken çalıştırın. Python ortamında numpy, scikit-learn ve matplotlib gerekir. Çıktı için yeni bir klasör seçin.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s integration -t . -v
.\.venv\Scripts\python.exe -m integration.experiment "$HOME\Downloads\Audio_Results_52.zip" ".\local\v6\manifest.csv" ".\outputs\v6" ".\outputs\fusion_v1"
```

## Deney düzeni

Video29 pilotu hariç 26 kaynak çifti ve 5 grup katı kullanıldı. Hedef visual_fake. Ses arşivindeki audio_fake alanı burada audio_change karşılığıdır. Ses farklılığı klonlama aracını veya donör kimliğini kanıtlamaz. Deney hazır kat tahminlerini okur. Ses modelini yeniden eğitmez. Dosya denetimi tek başına eğitimde sızıntı olmadığını kanıtlayamaz.

Her 2 saniyelik pencere 500 ms ilerler. Kalitesi sıfır olan dal o pencerede dışarıda kalır. Kalan skorlar eşit veya kaliteyle orantılı ağırlıklarla birleştirilir. Ardışık 10 pencerenin en az 8'i geçerliyse geçerli skorların ortalaması alınır. En yüksek ortalama klip skorudur. Göz dalında doğrulanmamış yansımalar kullanılmaz.

metrics.csv içinde main, 52 klipte ana yöntemleri karşılaştırır. Burada tek başına ses ve göz tüm klibin kalite ağırlıklı ortalamasını, av_cost önceden hesaplanmış olay skorunu kullanır. Zaman toplama etkisini ayırmak için common satırlarında *_rolling tek dallarını füzyonlarla karşılaştırın. Bu kuralla AV için c018, c022, c030 ve ses için c027 yeterli kapsama ulaşmadı. Ortak kümede 48 klip kaldı. available her yöntemin kendi kapsamıdır. Yöntem alt grupları eşleşen orijinalleri de içerir.

Ses, göz, rolling ve füzyon için eşik 0,50, B3 için 0. B1, B2 ve av_cost için her dış katın eşiği kalan katların F1 değerinden seçilir. ROC-AUC toplu klip sıralamasını ölçer. decisions.csv eşikleri ve kararları, errors.csv kalite ağırlıklı üçlü hatalarını, quality.csv kapsamı, fusion_review.csv birleşik skorları verir.

## Bulgular ve sınırlar

Kalite ağırlıklı üçlü 44/52 doğru karar verdi. Dört yanlış alarm ve dört kaçırma görüldü. VideoReTalking çiftlerinde 27/28, Wav2Lip çiftlerinde 17/24 doğru karar çıktı. Ses ve göz birlikte 45/52 doğru karar verdi, altı yanlış alarm ve bir kaçırma görüldü. Ortak 48 klipte aynı zaman kuralıyla ses F1 0,906, üçlü F1 0,863. Bu küçük örneklemde üçlü füzyonun üstünlüğü gösterilemedi.

Kaynak ses hızları sınıfla tam örtüşüyor (48 ve 24 kHz). Ortak örnekleme sonrası da kodlama izleri kalabilir. Aynı kodlama koşullarında kontrol deneyi ve bağımsız veriyle doğrulama gerekir. Donör ayrışması kesinleşmedi. Bu keşifsel sonuçlar genel dolandırıcılık tespiti başarısı olarak yorumlanmamalıdır.
