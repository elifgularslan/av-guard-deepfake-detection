# Ezgi · Ses ile dudak kapanmasını karşılaştırma

Bu ilk pilot tek konuşmacı, dik görüntü, belirgin dudaklar ve elle zamanlanmış sesler içindir. Fonem tanıyıcı veya eğitilmiş sınıflandırıcı içermez. Kodun hiçbir aşamasında gerçek etiket ya da maske girdi olarak kullanılmaz.

## 1. Veri seçimi

Önce proje kökünde PowerShell ile çalıştırın. Dataset yolunu kendi konumunuza göre değiştirin. Drive kullanıyorsanız kökteki 01_audit.ipynb ile aynı raporları üretebilirsiniz.

    $py = ".\.venv\Scripts\python.exe"
    $root = "$HOME\Downloads\DIP_Dataset"
    & $py audit.py $root
    Import-Csv reports\pairs.csv | Where-Object { $_.id -in '1','21','22','32' } | Format-List

25'ten az aday varsa denetim 1 koduyla tamamlanır. İki raporu yine inceleyin. 1 ve 21 farklı üretici adaylarıdır. 22 ve 32 için isim karışıklığını çözmeden kabul vermeyin. Seçilen gerçek ve değiştirilmiş eşte kişi, izin, görünür konuşma, yön, boyut ve ses başlangıcını doğrulayın. Aynı sayının aynı çekim olduğunu yalnız addan çıkarmayın.

## 2. Yerel hazırlık

    & $py -m pip install -r modules\av\requirements.txt
    New-Item -ItemType Directory -Force local | Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile local\face_landmarker.task
    & $py -m unittest modules.av.test_av -v

Pilot olarak seçtiğiniz videonun yolunu girin. Örnek yalnız ilk dosya ve görüntü doğrulandıysa geçerlidir.

    $video = Join-Path $root "Video1.mp4"
    & $py -m modules.av.run --input $video --clip c001r
    Get-Content outputs\features\c001r_mar.csv -TotalCount 8

Her karede ffprobe zaman damgası ile FFmpeg RGB görüntüsü eşleşir. t=0 ilk video karesidir. İki yüz, yüz kaybı veya 20 pikselden dar ağız için satır boş kalır. Genişlik ve yükseklikle piksele çevrilmiş landmark mesafeleriyle MAR = d(13,14)/d(61,291). Örneğin dudak arası 3 px, genişlik 100 px ise 0,03. Küçük değer daha kapalı ağız demektir. Önce birkaç karede indeksleri görsel doğrulayın. Modelin yüz görünürlüğü konuşmacı doğruluğunu garanti etmez.

## 3. Yalnız sesi dinleyerek işaretleme

    Start-Process .\modules\av\annotate.html

Aynı videoyu seçin. Yavaş oynatıp /p/, /b/, /m/ duyulan bölümün ortasını işaretleyin. İşaretin üzerine basmak siler. Görüntüye göre sesi yeniden zamanlamak ölçümü yanlı yapar. CSV indir ile kaydedin. Tarayıcı oynatma zamanının ilk video karesiyle aynı kökene sahip olduğunu kontrol edin. Başlangıçta ses ofseti veya dönüş bilgisi olan videoları pilotta kullanmayın. Zaman damgası hassasiyeti tarayıcı ve insan hatasıyla sınırlıdır.

    Copy-Item "$HOME\Downloads\events.csv" local\c001r.csv
    & $py -m modules.av.run --input $video --clip c001r --events local\c001r.csv
    Get-Content outputs\features\c001r_events.csv -TotalCount 10

Her klipte ayrı kimlik ve olay dosyası kullanın. Sahte videonun sesi değişmiş olabilir. Süre tam 15000 ms ise doğrulama komutu aşağıdadır, aksi halde terminaldeki duration_ms değerini kullanın.

    & $py contract.py c001r 15000 --branch av

## 4. Yorum ve sınırlar

Her olayın ±120 ms çevresinde en düşük MAR seçilir. En az üç geçerli kare, en az yarı kapsama ve olayın iki yanında veya tam zamanında ölçüm gerekir. En düşük MAR 0,05 üzerindeyse kapanmama sayılır. B1 pilotu geçerli olaylardan kapanmayanların oranıdır. Örneğin 8 olaydan 2'si kapanmadıysa B1 = 0,25. Olay yoksa değer yoktur. B1 bir literatür uyarlamasıdır. Eşik ve zaman aralığı pilot varsayımlarıdır, eğitim gruplarında doğrulanmalıdır.

İmzalı gecikme = minimum MAR zamanı − ses zamanı. Pozitif değer dudak minimumunun geç olduğunu gösterir. Kapanma yoksa bu fark gerçek bir kapanma gecikmesi değildir. Dal skoru kapanmayan olay için 1, diğerlerinde mutlak gecikme / 120 olup pencere içinde ortalanır. Kalite, geçersiz olayları sıfır sayan ortalama geçerli kare oranıdır. Tek olaya da yüksek kalite verebilir. Sessiz veya işaretsiz pencerede skor ve kalite 0,0 olur. Bu bir olasılık değildir.

outputs/features altındaki B1_pilot dosyası geçici tek klip özetidir. outputs/av altı ortak CSV'dir. Olay parametresi olmadan çalıştırınca önceki skor dosyaları güncellenmez. Bir klip için iki sonuç da aynı kapanma bilgisini kullandığından bunları bağımsız kanıt saymayın. B2 SyncNet, grup bölmeleri, tam baseline karşılaştırması ve deneyler sonraki aşamadır. Testte ±160 ms için arama yarıçapı 200 ms'ye genişletilir. Bu sentetik birim kontrolü gerçek video deneyi değildir.

Kaynaklar

- https://openaccess.thecvf.com/content_CVPRW_2020/papers/w39/Agarwal_Detecting_Deep-Fake_Videos_From_Phoneme-Viseme_Mismatches_CVPRW_2020_paper.pdf
- https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
