# Deney protokolü

## 1 · Veri kabulü

Drive listesinde Video1–31, v32–38 ve 7 ekran kaydı görünüyor. 1–15 VideoReTalking grubu. Wav2Lip için 21, 23–30, 32–37 aday. 22'nin maskeleri görülüyor, fake_v32 iki kez listeleniyor. 16–20 ses dosyalarının adları farklı kaynaklara işaret ediyor. Bu bilgileri içerik incelemesiyle doğrulayın.

Önce iki üreticiden birer örnek ve bir ses örneği seçin. Her kaynak için source_id, person_id, audio_source_id, yöntem, dil, izin, audio_fake, visual_fake, maske kaynağı, müdahale aralıkları ve inceleyen kişiyi yerel tabloda tutun. Orijinal, değiştirilmiş ve maskeyi yan yana izleyin. Konuşma, göz ve dudak görünürlüğünü kontrol edin. 25 farklı kaynak için en az 512×512, 15 saniye, en az 5 saniye görsel müdahale ve aynı zaman çizelgesinde ikili maske hedefleyin. Yetersiz videoyu büyütüp veya döngüye alıp saymayın.

Mümkünse üretim sırasında kullanılan gerçek birleştirme maskesini alın. Siyah değişmeyen, beyaz müdahale edilen piksellerdir. Kayıpsız gri FFV1 ile saklayın. Tekrar kodlama farkları veya tüm ağız dikdörtgeni gerçek piksel etiketi sayılamaz. Tahmini maskeleri ayrı raporlayın. Yalnız ses değiştiğinde görüntü maskesi siyahtır. Bu örnekler görsel kotaya girmez. Ses aktarımı klonlamayı kanıtlamaz. Eksik veri için izinli yetişkinlerle nötr, kurgu olduğu açık kayıtlar kullanın. Konuya özgü senaryo gereksinimini hocayla netleştirin.

## 2 · Karşılaştırmalar

1. Agarwal ve Farid (2020), Detecting Deep-Fake Videos From Phoneme-Viseme Mismatches. /p,b,m/ zamanlarında dudak kapanmama oranı. Türkçe konuşmada ilk pilotta zamanları elle doğrulayın. Olay yoksa eksik ölçüm bildirin. https://openaccess.thecvf.com/content_CVPRW_2020/papers/w39/Agarwal_Detecting_Deep-Fake_Videos_From_Phoneme-Viseme_Mismatches_CVPRW_2020_paper.pdf
2. Chung ve Zisserman, SyncNet. Konuşma pencerelerinde ses-görüntü eşleşme güveni ve gecikmesi. Senkronizasyon çıktısını sahtecilik skoruna dönüştüren eşik yalnız iç doğrulamada belirlenir. https://www.robots.ox.ac.uk/~vgg/software/lipsync/
3. ASVspoof 2021 DF LFCC-GMM. Gerçek ve sahte konuşma için iki Gauss karışımının log olabilirlik farkı. Eğitimde doğrulanmış sentetik ses yoksa yayımlanmış DF eğitim verisiyle ayrı eğitim ve alan farkı açıklaması gerekir. https://github.com/asvspoof-challenge/2021/tree/main/DF

Her yöntemin özgün kodundan sapmaları kaydedin. Baseline sonuçları henüz yok. Göz analizi için ek okuma Li ve diğerleri, In Ictu Oculi, https://arxiv.org/abs/1806.02877

## 3 · Önerilen yöntem

- 2 saniyelik pencereyi 0,5 saniye kaydırın. Sesin ve görüntünün gerçek zaman damgalarını koruyun. 25 fps bir karede 40 ms çözünürlük verir. Bilinen ±80 ve ±160 ms kaymalarla gecikme yönü ve hata ölçülsün.
- Dudak iç açıklığını ağız genişliğine bölün. /p,b,m/ çevresinde en yakın kapanmaya uzaklık ve kapanma oranı çıkarın. Fonem güveni düşükse kaliteyi düşürün.
- Göz açıklığı oranından kırpma süreleri ve video genelinde sıklığı hesaplayın. İki gözde kornea parlama noktalarını göz genişliğine göre normalize edip baş pozu düzeltmesiyle karşılaştırın. Düşük çözünürlük, gözlük, yan poz veya görünmeyen yansıma durumunda ölçümü dışlayın. Kısa videoda kırpmama tek başına yeterli kanıt değildir.
- Ses için MFCC, delta, delta-delta ile ayrı yüksek bant enerji oranı çıkarın. Ortak örnekleme hızındaki geçerli frekansları kullanın. Sessizlik ve kodek etkisini kontrol edin.
- Her dal için eğitimde standardizasyon ve L2 lojistik regresyon deneyin. Ses dalı ses etiketini, göz dalı görsel etiketi kullanır. AV uyumunu elle doğrulanmış olaylarla değerlendirin. Maske yalnız etiket ve değerlendirme içindir. Orijinal dosya çıkarım sırasında verilmez.
- fusion.py üç dalın 0–1 skorlarını geçerli ölçüm kaliteleri ile ağırlıklandırır. Her pencerede toplam(q*s)/toplam(q) hesaplar. Geçerli merkezlerin en az %80 olduğu yaklaşık beş saniyelik dizilerden en yüksek ortalamayı seçer. Başlangıç tahminidir, kesin müdahale sınırı değildir. Kanıt yoksa karar vermez. Eşit ağırlık ve basit ortalamayla ayrı ayrı kıyaslayın.

## 4 · Deney ve sunum

Aynı kişi, kaynak ve ses donörünü paylaşan kayıtları aynı grupta birleştirin. En az beş bağımsız grup ve sınıf dengesi varsa grup bazlı beş katlı çapraz doğrulama kullanın. Aksi halde grup sayısını azaltın. Tek bağlı grup varsa yeni bağımsız veri toplayın. Bölmeyi pencerelerden önce yapın. Test verisiyle eşik ayarlamayın. Her kaynak için aynı sayıda gerçek ve sahte örneğe öncelik verin. Kodlama ayarları eşlenmiş bir kontrol deneyi ekleyin.

Birincil hedef herhangi bir müdahale. Tüm yöntemlerde aynı test gruplarıyla video bazında F1, precision, recall, ROC-AUC, karışıklık matrisi ve karar verilen örnek oranını verin. Eksik tahminleri gizlemeyin. Ortak kapsama ve yöntem bazında ayrı sonuç gösterin. Ses ve görüntü alt gruplarını ayırın. Zaman tahmini için zamansal IoU kullanın. Piksel IoU ve Dice ancak bir tahmini maske üretildiğinde anlamlıdır. Her dalı çıkarıp sonuç değişimini kaydedin. Her iki üretici farklı kişilerdeyse üretici etkisiyle kişi etkisinin karışabileceğini tartışın.

Demo sırası veri üçlüsü, özellik grafikleri, üç karşılaştırma, birleşik skor, bir yanlış alarm ve sınırlılıklar. Her üye bir özelliği elle hesaplayabilmeli ve kendi modülünün hangi durumda yanılacağını açıklayabilmeli.
