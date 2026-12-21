# MAR örnekleme duyarlılığı

Proje kökünde feature/av-ezgi dalındaki av_cost.py ve baselines.py ile çalışır. Yeni bir çıktı dizini kullan.

    python -m unittest modules.av.test_mar_sampling -v
    python -m modules.av.mar_sampling AVGuard_AV54.zip manifest_v5_review_only.csv outputs/sampling

Video29 pilotu hariç 26 çift. Her grubun orijinalleri yalnız kendi değiştirilmiş sürümleriyle aynı alt kümeye alınır. Her AUC, alt kümedeki tüm pozitif ve negatif skorları karşılaştırır. Eşitlik 0,5 sayılır. higher yalnız kendi orijinalinden daha yüksek puan alan değiştirilmiş klip sayısıdır. Pencereler bağımsız örnek sayılmaz.

- native kayıtlı kare zamanlarını kullanır. Her klibin B1 ve AV Cost değerleri önce arşivle karşılaştırılır.
- nearest24/25/30 en yakın MAR ölçümünü seçer. İlk kare zamanından son ölçüme kadar ilerler. Eşit uzaklıkta önceki örneği alır.
- linear24 komşu açıklıkları doğrusal ara değerlerle birleştirir. Eksik uç noktaları doldurmaz. 100 ms üzerindeki boşlukların içi tüm deneylerde eksik kalır.
- Fonem zamanları sabittir. Görüntü yeniden kodlanmaz, yüz modeli veya SyncNet yeniden çalışmaz. Bu analiz sadece çıkarılmış sinyalin örnekleme duyarlılığını sınar. FPS veya kodek etkisini tamamen dışlamaz.
- B1 ve AV Cost yönü sabittir. Test skorlarına göre işaret veya eşik seçilmez. Bu veriyi gördükten sonra yapılan tasarım değişiklikleri keşifseldir.
