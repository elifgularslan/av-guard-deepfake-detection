# Ortak veri ve teslim sözleşmesi v1

Saatler Türkiye saati. 25 Aralık sunumu için önerilen takvim.

| Teslim | Kontrol |
|---|---|
| 20 Aralık | Repo, erişimler, pilot ID ve ortam |
| 21 Aralık 12.00 | Ezgi eşleme tablosunu ve grup bölmelerini özel paylaşır |
| 21 Aralık 18.00 | Her modül kendi pilotunu çalıştırır, draft PR ve tek komut verir |
| 22 Aralık 18.00 | Özellikler, B1, B2, B3 ve kapsama raporları |
| 23 Aralık 12.00 | Ayrı modül PR'ları, test grubu skorları ve sınırlılıklar |
| 23 Aralık 18.00 | Entegrasyon, karşılaştırma ve hata incelemesi |
| 24 Aralık 12.00 | Kod dondurma, rapor, demo ve prova |

## Tek kaynak

Ezgi özel Drive'da manifest.csv tutar. Alanlar clip_id, relative_path, duration_ms, source_id, person_id, audio_source_id, group_id, fold, audio_fake, visual_fake, method, mask_path, consent_verified. Her sürüme farklı anonim clip_id verin. Kimlik, donör ve kaynak eşleşmelerini ayrık gruplara kilitleyin. Bilinmeyen etiketi boş bırakın. Eğitim dışında etiket, maske, dosya adı ve yöntem bilgisini özellik olarak kullanmayın.

Her üye sadece kendi çıktı klasörüne yazar. Her fold için ayrı kök kullanın. Örneğin outputs/fold_1/eyes/c001.csv. Sonuçlar yalnız ilgili test grubundan gelmeli. Eğitimde elde edilen dönüşümleri sabitleyin. Kanıtı olmayan skoru üretmeyin. Pilot aşamasında sözleşme testini demo_contract.py ile yapın.

## Aynı zaman ekseni

İlk görüntü karesi t=0. Sesin başlangıç farkı korunur. Ezgi tarafından ölçülen duration_ms tam milisaniyeye aşağı yuvarlanır. Baştan sona 2000 ms tam pencereler, 500 ms adım. Son eksik pencere atılır. 15000 ms için 0–13000 arasında 27 satır. Maske ve ses hizası için gerçek zaman damgalarını kullanın.

| Girdi | Çıktı |
|---|---|
| modules/av | outputs/av/pilot.csv |
| modules/eyes | outputs/eyes/pilot.csv |
| modules/audio | outputs/audio/pilot.csv |

Örnek ilk üç satır sentetiktir.

```csv
clip_id,start_ms,score,quality
pilot,0,0.76,0.90
pilot,500,0,0
pilot,1000,0.42,0.75
```

score 0–1 arasında manipülasyon şüphesi, quality 0–1 arasında ölçüm kalitesi. Ölçülemeyen pencereyi atlamayın, 0,0 yazın. Etikete bakarak kalite seçmeyin. Kalite formülünü ve skor dönüşümünü kendi README dosyanıza yazın. Üç dal da ölçemiyorsa sistem karar vermez. İlk 5 saniyelik skor dizisi müdahalenin kesin sınırı değildir. Birleştirilmiş değer kalibre edilmiş olasılık değildir.

    python contract.py pilot 15000 --branch audio
    python contract.py pilot 15000
    python contract.py c001 15000 --root outputs/fold_1

İlk komut tek dalı doğrular. Diğer ikisi üç dosya da varsa çalışır. Özellikler ve baseline sonuçları bu üç dizinin dışında tutulur. B1, B2, B3 için outputs/baselines/B1.csv vb. kullanın. Başlık clip_id,fold,score,available. Yüksek skor sahte yönünde. Ölçüm eksikse skor boş, available=0. Mevcut ölçümde available=1. Yöntemler arası kapsamı raporlayın.
