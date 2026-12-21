# Audio Analysis Module (`modules/audio`) — Elif Gül Arslan

Bu modül, AV-Guard (Project 12) kapsamında videolardaki **ses manipülasyonu belirtilerini** analiz eder. İki bağımsız bileşen içerir:
1. **Önerilen Ses Dalı (`run.py`, `features.py`)**: FFmpeg ile zaman hizalı mono PCM çıkarımı, 16 kHz MFCC + Delta + Delta-Delta, kaynak örnekleme hızında Spectral Flatness & High-Frequency Energy Ratio, etiket-bağımsız kalite (`quality`) hesabı ve grup bazlı çapraz doğrulamalı L2 Lojistik Regresyon sınıflandırıcısı.
2. **Literatür Karşılaştırması — B3 (`baseline.py`)**: ASVspoof 2021 DF **LFCC-GMM** (Linear Frequency Cepstral Coefficients + İki Sınıflı Diyagonal Gauss Karışım Modeli).

---

## 1. Kurulum ve Tek Komutla Çalıştırma

### Kurulum (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r modules/audio/requirements.txt
```
> **Gereksinim:** Sistem `PATH` üzerinde `ffmpeg` ve `ffprobe` bulunmalıdır.

### Pilot / Tek Video Çalıştırma (21 Aralık Teslimi)
```powershell
.\.venv\Scripts\python.exe -m modules.audio.run --input data/pilot.mp4 --clip pilot --duration-ms 15000 --plot-out outputs/audio_pilot_diag.png --features-out outputs/audio_pilot_features.csv
.\.venv\Scripts\python.exe contract.py pilot 15000 --branch audio
```
- Çıktı: `outputs/audio/pilot.csv` (`clip_id,start_ms,score,quality`)
- Grafik ve ham özellik CSV'leri `outputs/audio/` **dışına** yazılır ve `.gitignore` kapsamındadır (GitHub'a yüklenmez).

### Grup Bazlı Çapraz Doğrulama (Ezgi'nin `manifest.csv` Dosyası Gelince)
```powershell
# 1) Önerilen MFCC + Spektral + L2 Lojistik Regresyon dalı
.\.venv\Scripts\python.exe -m modules.audio.run --train-manifest data/manifest.csv --dataset-root data --output-root outputs --weights-dir weights

# 2) Literatür Baseline (B3: ASVspoof 2021 DF LFCC-GMM)
.\.venv\Scripts\python.exe -m modules.audio.baseline --manifest data/manifest.csv --dataset-root data --out outputs/baselines/B3.csv
```
> **Eğer projede sentetik ses etiketi (`audio_fake=1`) yoksa:** `baseline.py` harici ASVspoof 2021 DF eğitim klasörleriyle eğitilip (`--train-bonafide-dir`, `--train-spoof-dir`, `--save-model`) ardından `--model` parametresiyle çalıştırılabilir; bu durumda alan farkı (domain shift) raporda açıkça belirtilmelidir.

### Birim Testleri
```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```
- `modules/audio/test_audio.py`: sessizlik, eksik ses akışı, sinüs dalgası, ses-görüntü başlangıç ofseti, MFCC/Delta boyutları, veri sızıntısı kontrolü, sözleşme uyumu (`contract.read_branch`) ve LFCC-GMM yönelim testlerini içerir.
- Temel CI ortamında (`requirements.txt` yalnızca `numpy` içerir) `scikit-learn` gerektiren testler `@unittest.skipUnless` ile güvenli biçimde işaretlenmiştir.

---

## 2. Zaman Ekseni, Örnekleme Sınırı ve Pencereleme

- **Ortak Zaman Ekseni (`docs/CONTRACT.md`):** İlk video karesi $t=0$ kabul edilir. `ffprobe` ile videonun ve sesin akış başlangıç zamanları ($t_{v,0}$ ve $t_{a,0}$) okunur ve ofset $\Delta t = t_{a,0} - t_{v,0}$ korunur.
- **Pencereleme:** `contract.grid(duration_ms)` kullanılarak 2000 ms uzunluğunda, 500 ms adımlı tam pencereler üretilir (15000 ms için $0, 500, \dots, 13000$ ms olmak üzere 27 pencere).
- **Örnekleme Hızı ve Nyquist Sınırı:**
  - Ses iki kopya olarak işlenir:
    1. **Kaynak örnekleme hızı ($f_s$, örn. 44.1 kHz / 48 kHz):** Spektral düzlük ve yüksek frekans enerji oranı burada hesaplanır. Nyquist teoremi gereği temsil edilebilen en yüksek frekans $f_{\text{Nyq}} = f_s / 2$'dir. Örnekleme kenarındaki anti-aliasing süzgeç zayıflamasından kaçınmak için kullanılabilir bant $[50\text{ Hz},\; 0.95 \cdot f_{\text{Nyq}}]$ olarak tanımlanır.
    2. **16 kHz kopya:** MFCC ve ASVspoof LFCC özellikleri standart 16 kHz konuşma bandında ($f_{\text{Nyq}} = 8\text{ kHz}$) çıkarılır.
  - **Kodek ve Yeniden Örnekleme Etkisi:** Düşük bit hızlı AAC/MP3 sıkıştırması yüksek frekansları kesebilir (ör. 11–16 kHz üstü sıfırlanabilir). Bu yüzden değerlendirmede kodlama ayarları eşlenmiş kontrol deneyi önerilir.

---

## 3. Matematiksel Formüller

### 3.1 Ön Vurgulama (Pre-emphasis)
Yüksek frekanslı konuşma bileşenlerini dengelemek için:
$$y[n] = x[n] - \alpha \, x[n-1], \quad \alpha = 0.97$$

### 3.2 Çerçeveleme ve Güç Spektrumu
25 ms çerçeve (16 kHz'de $L=400$ örnek), 10 ms kayma ($H=160$ örnek) ve Hamming penceresi $w[n]$ uygulanır. $N_{\text{FFT}}=512$ noktalı ayrık Fourier dönüşümü ile güç spektrumu:
$$P[k] = \frac{1}{N_{\text{FFT}}} \left| \sum_{n=0}^{L-1} y[n]\,w[n]\,e^{-j 2\pi k n / N_{\text{FFT}}} \right|^2$$

### 3.3 MFCC, Delta ve Delta-Delta (16 kHz)
Frekans $f$'den Mel ölçeğine dönüşüm:
$$m(f) = 2595 \log_{10}\left(1 + \frac{f}{700}\right)$$
$M=40$ üçgen Mel süzgeci $H_m[k]$ ile log-Mel enerjileri $S[m] = \ln\left(\sum_k P[k] H_m[k] + \epsilon\right)$ hesaplanır ve ortonormal Tip-II DCT ile ilk 20 katsayı ($c_0, \dots, c_{19}$) elde edilir. Dinamik değişimler için 1. ve 2. türev (regresyon delta, $N=2$):
$$\Delta c_t = \frac{\sum_{n=1}^{N} n (c_{t+n} - c_{t-n})}{2 \sum_{n=1}^{N} n^2}, \qquad \Delta^2 c_t = \Delta(\Delta c_t)$$
Her 2 saniyelik pencerede 20 MFCC, 20 $\Delta$, 20 $\Delta^2$ için ortalama ve standart sapma alınarak **120** kepstral özet özellik üretilir.

### 3.4 Spektral Düzlük (Spectral Flatness / Wiener Entropisi)
Kullanılabilir banttaki ($K$ frekans kutusu) güç spektrumunun geometrik ortalamasının aritmetik ortalamasına oranıdır:
$$\text{SFM} = \frac{\exp\left(\frac{1}{K}\sum_{k \in \mathcal{B}} \ln(P[k] + \epsilon)\right)}{\frac{1}{K}\sum_{k \in \mathcal{B}} (P[k] + \epsilon)} \in [0, 1]$$
- Saf sinüs dalgası (tonal) için $\text{SFM} \approx 0$, beyaz gürültü için $\text{SFM} \approx 1$'dir.

### 3.5 Yüksek Frekans Enerji Oranı (HFER)
AAC/MP3 kodeklerinin 15–16 kHz üstünü sert kesmesinin spektral düzlüğü sıfıra çökertmesini önlemek için ortak konuşma bandı üst sınırı $f_{\text{top}} = \min(8000\text{ Hz},\; 0.95\,f_{\text{Nyq}})$ ve yüksek bant bölme frekansı $f_{\text{split}} = \min(4000\text{ Hz},\; 0.5\,f_{\text{top}})$ seçilir:
$$\text{HFER} = \frac{\sum_{f_k \in [f_{\text{split}},\, f_{\text{top}}]} P[k]}{\sum_{f_k \in [50\text{ Hz},\, f_{\text{top}}]} P[k] + \epsilon} \in [0, 1]$$
Spektral özelliklerin (SFM, HFER, %95 spectral roll-off, RMS dBFS) pencere içi ortalama ve standart sapmalarıyla birlikte toplam **128 boyutlu** pencere özellik vektörü oluşur.

### 3.6 Etiket-Bağımsız Kalite (`quality`) Formülü
Sessizlik eşiği $-52\text{ dBFS}$ ve aktif çerçeve oranı eşiği $\%15$'tir. Eğer ses akışı yoksa, pencere ses kapsaması $<0.5$ ise veya pencere sessizse **`quality = 0`** ve **`score = 0`** yazılır. Aksi halde:
$$q = q_{\text{speech}} \cdot q_{\text{level}} \cdot q_{\text{clip}} \cdot q_{\text{bw}} \cdot q_{\text{cov}} \in [0, 1]$$
- $q_{\text{speech}} = \text{clip}\left(\frac{r_{\text{active}} - 0.15}{0.55}, 0.15, 1.0\right)$ (penceredeki konuşma yoğunluğu)
- $q_{\text{level}} = \text{clip}\left(\frac{\text{dBFS} + 52}{25}, 0.15, 1.0\right)$ (sinyal seviyesi)
- $q_{\text{clip}} = \text{clip}(1 - 5 r_{\text{clip}}, 0.2, 1.0)$ (kırpılma/doyum cezası)
- $q_{\text{bw}} = \text{clip}(f_s / 16000, 0.25, 1.0)$ (örnekleme hızı yeterliliği)
- $q_{\text{cov}}$: pencerenin ses akışıyla örtüşme oranı

### 3.7 Skor Dönüşümü (`score`)
- **Eğitimli Mod (`--model`):** Yalnız eğitim katmanlarında (train folds) öğrenilen `StandardScaler` ve L2 düzenli Lojistik Regresyon ile:
  $$s = \sigma(\mathbf{w}^\top \mathbf{z} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{z} + b)}} \in [0, 1]$$
- **Pilot / Etiketsiz Mod (geçici):** Eğitim verisi paylaşılana kadar boru hattını doğrulamak amacıyla SFM ve HFER sapmalarından türetilen kalibresiz bir ön gösterge üretilir; kesin değerlendirmede kullanılmaz.

---

## 4. Literatür Karşılaştırması: ASVspoof 2021 DF LFCC-GMM (`baseline.py`)

- **Yöntem:** 16 kHz mono seste 20 ms çerçeve, 10 ms kayma, $[0, 8000\text{ Hz}]$ aralığında 20 **doğrusal aralıklı (linear)** üçgen süzgeç + DCT ile 20 LFCC + 20 $\Delta$ + 20 $\Delta^2$ = 60 boyutlu özellik vektörü çıkarılır.
- **Sınıflandırıcı:** Gerçek (`bonafide`) ve sahte (`spoof`) aktif çerçeveler üzerinde iki ayrı diyagonal kovaryanslı Gauss Karışım Modeli ($\lambda_{\text{bonafide}}, \lambda_{\text{spoof}}$) eğitilir.
- **Skor Yönelimi (Sahte = Yüksek):**
  $$\text{LLR}(X) = \frac{1}{T} \sum_{t=1}^{T} \left[ \log p(\mathbf{x}_t \mid \lambda_{\text{spoof}}) - \log p(\mathbf{x}_t \mid \lambda_{\text{bonafide}}) \right]$$
- **Resmî ASVspoof 2021 Kodundan Sapmalar:**
  1. Resmî MATLAB/Python kodunda $\text{LLR} = \log p(\text{bonafide}) - \log p(\text{spoof})$ (gerçek yüksek) şeklindedir; proje sözleşmesi gereği işaret ters çevrilerek **sahte yüksek** yapılmıştır.
  2. Resmî ASVspoof 2021 DF protokolünde $K=512$ GMM bileşeni kullanılır; küçük veri setlerinde aşırı öğrenmeyi (overfitting) önlemek için varsayılan $K=64$ seçilmiş ve çerçeve sayısına göre otomatik üst sınır ($\le T/5$) konmuştur (`--n-components 512` ile resmî ayar kullanılabilir).
  3. Sessiz çerçeveler ($-52\text{ dBFS}$ altı) GMM yoğunluk tahminini bozmaması için elenir.
- **Kaynak & Lisans:** ASVspoof 2021 Challenge DF Baseline (`https://github.com/asvspoof-challenge/2021/tree/main/DF`, açık araştırma kodu). Harici ASVspoof 2021 DF verisi kullanılırsa veri seti ODC-By / ASVspoof kullanım koşullarına tabidir.

---

## 5. Veri Sızıntısı Kontrolü ve Sınırlılıklar

- Her klibin benzersiz bir clip_id değeri, fold ve group_id bilgisi gerekir. Dolu source_id ve dosya yolları da fold sınırlarını aşamaz. Bilinmeyen kimliklerde ortak kaynak ve donörleri elle doğrulayın.
- Ses dalı iki doğrulanmış sınıf gerektirir. audio_fake boşsa klip kendi test grubunda skor alabilir. Eğitim ve metrik hesabı dışında kalır. Eğitim grubunda iki kullanılabilir sınıf yoksa o grubun test pencerelerinde score ve quality sıfırdır. coverage tüm klipleri, n_evaluated etiketli ve skor almış klipleri kapsar.
- Yüzde 95 roll-off frekansını analiz bandının üst sınırına bölüyoruz. Bu değişiklikten sonra önceki özellikleri yeniden çıkarın ve lojistik regresyonu yeniden eğitin. Kodek ve örnekleme hızı etkilerini ayrıca değerlendirin.

- **Sızıntı Kontrolü:** `check_fold_leakage()` fonksiyonu eğitim başlamadan önce `group_id`, `person_id` ve `audio_source_id` sütunlarının eğitim ve test katmanları arasında çakışmadığını doğrular.
- **Bu Modül Hangi Durumlarda Yanılabilir? (Sunum Notu):**
  1. **Yalnız Görüntü Manipülasyonu (Face-swap / Lip-sync):** VideoReTalking veya Wav2Lip kliplerinde ses tamamen orijinal bırakılmışsa ses dalı doğal olarak "gerçek" sinyali verir; bu bir hata değil, çok-kipli birleştirmenin (`fusion.py`) neden gerekli olduğunun kanıtıdır.
  2. **Agresif Yeniden Kodlama / Telefon Kanalı:** Düşük bit hızlı sıkıştırma veya 8 kHz telefon sesi yüksek frekansları sildiği için gerçek bir konuşmayı sahte gibi gösterebilir (yanlış alarm).
  3. **Arka Plan Gürültüsü ve Müzik:** Yüksek arka plan gürültüsü spektral düzlüğü (SFM) artırır ve MFCC/LFCC dağılımını kaydırır.
  4. **Alan Farkı (Domain Shift):** İngilizce ASVspoof 2021 verisiyle eğitilen LFCC-GMM modeli, farklı mikrofon/kodek koşullarına sahip Türkçe konuşmalarda kalibrasyon kaybı yaşayabilir.
  5. **Ses Aktarımı vs. Ses Klonlama:** Başka bir gerçek kişinin sesini videoya montajlamak (audio splicing/transfer) sentetik TTS/VC izi taşımaz; bu nedenle ses aktarımı klonlama olarak etiketlenmez.

---

## 6. Akademik Kaynaklar

1. Davis, S. B., & Mermelstein, P. (1980). *Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences.* IEEE Transactions on Acoustics, Speech, and Signal Processing, 28(4), 357–366.
2. Sahidullah, M., Kinnunen, T., & Hanilçi, C. (2015). *A comparison of features for synthetic speech detection.* Proc. Interspeech 2015, 2087–2091.
3. Yamagishi, J., Wang, X., Todisco, M., Sahidullah, M., Patino, J., Nautsch, A., Liu, X., Lee, K. A., Kinnunen, T., Evans, N., & Delgado, H. (2021). *ASVspoof 2021: accelerating progress in spoofed and deepfake speech detection.* Proc. ASVspoof 2021 Workshop.
4. ASVspoof 2021 DF Baseline Repository: https://github.com/asvspoof-challenge/2021/tree/main/DF

---

## 7. Ortak Pilot ve Veri Doğrulama Bulguları

### 7.1 Ortak Pilot Çifti (`Video29` vs `fake_Video29`)
Doğrulama komutları:
```powershell
python -m modules.audio.run --input "data\DIP_Dataset\Video29.mp4" --clip Video29 --duration-ms 20653 --plot-out "outputs\Video29_diag.png"
python contract.py Video29 20653 --branch audio
python -m modules.audio.run --input "data\DIP_Dataset\videolarwav2lip-ega\fake\fake_Video29.mp4" --clip fake_Video29 --duration-ms 20714 --plot-out "outputs\fake_Video29_diag.png"
python contract.py fake_Video29 20714 --branch audio
```

| Klip | Süre (`duration_ms`) | Örnekleme Hızı | Ofset | Pencere (Kullanılabilir) | Ort. SFM | Ort. HFER | Ort. RMS |
|---|---|---|---|---|---|---|---|
| `Video29` (Orijinal) | `20653 ms` | `48000 Hz` (`aac`) | `+0.0000 s` | `38 / 38` | `0.0011` | `0.0001` | `-43.2 dBFS` |
| `fake_Video29` (Wav2Lip + Klon Ses) | `20714 ms` | `24000 Hz` (`aac`) | `+0.0000 s` | `38 / 38` | `0.0058` | `0.0052` | `-35.8 dBFS` |

- `Video29` ile `fake_Video29` arasındaki dalga formu çapraz korelasyonu `0.0341` olduğundan, `fake_Video29` orijinal sesin kopyası değil yeni üretilmiş sentetik/klon ses içerir (`24 kHz` tipik TTS/vocoder örnekleme hızı, SFM ~5.3 kat ve HFER ~50 kat daha yüksek).

### 7.2 `Video16–20` Ses Aktarımı Doğrulaması (`ses_degistirilmis_videolar/`)
Beş dosyanın tamamı donör videolarıyla 16 kHz mono dalga formu çapraz korelasyonu ve MFCC kosinüs benzerliği üzerinden doğrulandı:

| Dosya | Donör Video | Donör Korelasyonu (`xcorr`) | Kayma (`lag`) | MFCC Kosinüs | Karar |
|---|---|---|---|---|---|
| `Video16_ses_Video20.mp4` | `Video20.mp4` | `0.9986` | `0.0 ms` | `1.0000` | Ses aktarımı (sentetik DEĞİL) |
| `Video17_ses_Video16.mp4` | `Video16.mp4` | `0.9994` | `0.0 ms` | `1.0000` | Ses aktarımı (sentetik DEĞİL) |
| `Video18_ses_Video17.mp4` | `Video17.mp4` | `0.9993` | `0.0 ms` | `1.0000` | Ses aktarımı (sentetik DEĞİL) |
| `Video19_ses_Video18.mp4` | `Video18.mp4` | `0.9997` | `0.0 ms` | `1.0000` | Ses aktarımı (sentetik DEĞİL) |
| `Video20_ses_Video19.mp4` | `Video19.mp4` | `0.9994` | `0.0 ms` | `1.0000` | Ses aktarımı (sentetik DEĞİL) |

- **Etiketleme kuralı:** Bu 5 klip sentetik/klon ses (`audio_fake=1`) olarak etiketlenmez; gerçek insan sesinin başka bir videoya aktarılmasıdır.
- **Sızıntı kuralı:** `16←20, 17←16, 18←17, 19←18, 20←19` döngüsel donör bağlantısı nedeniyle `manifest.csv` içinde bu 5 klip aynı `group_id` altında kilitlenmelidir.

### 7.3 54 Videoluk Toplu Özellik Çıkarımı ve 27 Çiftlik Sentetik Ses Denetimi (`AVGuard_Features_54.csv`)
- **Kapsam:** `54/54` klip (`27` orijinal + `14` VideoReTalking + `13` Wav2Lip), toplam **`2035 / 2035` pencere** (0 uyuşmazlık), **`1982` kullanılabilir (`%97.4`)**, `53` sessiz (`quality = 0`, `%2.6`).
- **Sentetik / Klon Ses Dağılımı (Orijinal vs. Sahte Pencere Korelasyonu — `c037↔c017` ve `c050↔c034` çapraz eşleşme doğrulaması sonrası):**
  - **Tam süre sentetik ses (`14` video):** VideoReTalking grubunun tamamı (`v01–v05`, `v07–v15` — 14/14 klip).
  - **Kısmi sentetik ses (`13` video):** Wav2Lip grubunun tamamı (`v21, v23, v25–v30, v33–v37` — 13/13 klip). Çapraz eşleşme doğrulamasıyla `c037` (`fake_v33`) ↔ `c017` (`v36`) çiftinde `0–3 sn` (`xcorr=0.95–1.00`) ve `10–21.5 sn` (`xcorr=0.95–0.99`, `-41.3 ms` kayma) orijinal, yalnız `2.0–10.5 sn` (`14/40` pencere) sentetik; `c050` (`fake_v36`) ↔ `c034` (`v33`) çiftinde `0–3 sn` (`xcorr=1.00`) ve `11–22 sn` (`xcorr=0.98–1.00`, `-9.3 ms` kayma) orijinal, yalnız `2.0–11.5 sn` (`16/41` pencere) sentetik olduğu doğrulandı.
- **Kullanılan Yöntem:** 16 kHz mono PCM üzerinde `2000 ms` pencere / `500 ms` adım, `±200 ms` maksimum gecikmeli normalize dalga formu çapraz korelasyonu (`|xcorr| < 0.35`), 20-boyutlu MFCC L2 uzaklığı, SFM ve HFER karşılaştırması.
- **Örnekleme Hızı ve Sızıntı Notu:** 27 orijinal klibin tamamı `48000 Hz`, 27 sahte klibin tamamı `24000 Hz` örnekleme hızındadır. Bu farkın sınıflandırıcıya kestirme ipucu (shortcut) olmasını önlemek için MFCC ve LFCC ortak `16 kHz` kopya üzerinden, spektral özellikler ve roll-off normalizasyonu ise ortak üst sınır (`min(8000 Hz, 0.95 * f_Nyq)`) üzerinden hesaplanır.
- **B3 (LFCC-GMM) Eğitim Planı:** 27 orijinal ve 27 sentetik sesli klip bulunduğu için, ortak `manifest.csv` katmanları paylaşıldığında B3 doğrudan proje içi grup-CV eğitim bölmelerinde eğitilecektir.


