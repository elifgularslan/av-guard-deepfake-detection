# Göz dalı · 22 Aralık · Deney 1

Repo kökünde PR #7 ile birlikte çalışır. Kişi ve kaynak paylaşan klipler aynı fold'da tutulur. Donör bilgisi eksik olduğundan donör bağımsızlığı gösterilemez.

    python -m integration.eye_oof Serra_Eyes_Review_Package.zip manifest.csv outputs/eyes_check

Girdi yalnızca 2 saniyelik pencerelerdeki kırpma başlangıcı sayısı ve ortalama süresidir. Görünürlük kalite ağırlığıdır. Kırpma olmayan pencere geçerlidir. Süresi eğitim medyanı ile doldurulur. Reflection, FPS, yöntem, maske, klip kimliği ve referans görüntüsü tahmin özelliği değildir. Klip etiketi her pencereye yayıldığı için bu zayıf denetimdir. Müdahale zamanını göstermez.

Her dış fold için diğer dört fold üzerinde medyan, ölçekleyici ve L2 lojistik regresyon yeniden öğrenilir. Her klibin eğitim ağırlığı toplam 1 olur. Test pencerelerinin skorları görünürlük ile ağırlıklandırılarak klip puanına dönüştürülür. 0,5 eşiği sabit tutuldu. Kalibrasyon yapılmadı. Pencereler bağımsız test örneği sayılmaz. 52 videoda keşif amaçlı değerlendirmedir. Yanlış alarm oranı 13/26, kaçırma oranı 11/26.
