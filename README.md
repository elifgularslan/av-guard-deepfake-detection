# AV-Guard · Project 12

Serranur Türkoğlu · Ezgi Yağız · Elif Gül Arslan

Aile bireyini taklit eden videolarda ses ve yüz manipülasyonu belirtilerini araştırıyoruz. Sistem dolandırıcılık niyetini belirleyemez. Bu paket proje altyapısıdır. Denetim ve skor birleştirme çalışır. Eğitim, üç analiz dalı ve gerçek deneyler görev dosyalarında tanımlıdır.

## Windows PowerShell ile başlangıç

Arşivi boş bir dizine açın. Git, Python, FFmpeg ve FFprobe gerekir. Kurucu Ezgi için GitHub CLI kurulumu ve ilk giriş aşağıdadır. Kurulumdan sonra yeni bir terminal açın.

    winget install --id GitHub.cli --source winget
    gh auth login --hostname github.com --git-protocol https --web

Proje kökünde yalnız Ezgi çalıştırır. İlk komut, dosya listesi onaylandığında özel EzgiYz/av-scam-detection deposunu oluşturur ve main ile develop dallarını gönderir. develop varsayılan olur. İkinci komut serra888 ve elifgularslan hesaplarına yazma daveti gönderir ve üç görev açar. Pending durumunda davet kabulünden sonra invite komutunu tekrar çalıştırın.

    py -3.13 tools/team.py start
    py -3.13 tools/team.py invite

Depo önceden oluşturulduysa start oluşturma aşamasında durur. Yalnız tamamen boş ve özel bir depo ise yerel main üzerinde git remote add origin https://github.com/EzgiYz/av-scam-detection.git çalıştırıp start komutunu tekrarlayın. İçerik varsa depoyu klonlayıp ayrı dalda inceleyin. Git kimliği eksikse proje kökünde git config user.name ve git config user.email ile değerleri ayarlayın.

PowerShell yürütme ilkesi değişikliği gerekmez. Sanal ortamın Python dosyasını doğrudan çalıştırın. Aşağıdaki modül örneklerinde de python yerine .\.venv\Scripts\python.exe kullanılabilir. Modül paketleri için gerektiğinde farklı ortam kullanın.

## Ekip için hızlı başlangıç

Davet kabulünden sonra GitHub'a giriş yapılmış bilgisayarda aşağıdaki komutları kullanın. Ezgi mevcut proje dizininden devam eder.

    git clone https://github.com/EzgiYz/av-scam-detection.git
    cd av-scam-detection
    git fetch origin

Yalnız kendi satırınızdaki komutu çalıştırın.

| Kişi | Komut | Dosyalar ve kabul koşulları |
|---|---|---|
| Serranur | `git switch -c feature/eyes-serra origin/develop` | [modules/eyes](modules/eyes/TASK.md) |
| Elif | `git switch -c feature/audio-elif origin/develop` | [modules/audio](modules/audio/TASK.md) |
| Ezgi | `git switch -c feature/av-ezgi origin/develop` | [modules/av](modules/av/TASK.md) |

Python ve FFmpeg kullanın. Örnekte eyes yerine kendi modülünüzün adını yazın.

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt -r modules/eyes/requirements.txt
    .\.venv\Scripts\python.exe -m unittest discover -v
    .\.venv\Scripts\python.exe demo_contract.py

Pilot girişini özel Drive'dan alın. [Ortak çıktı formatı](docs/CONTRACT.md) ile kendi dalınızı doğrulayın. Modül testlerinde ağır paketleri gerekirse test içinde yükleyin. Temel CI'da olmayan paketleri gerektiren testleri açıkça işaretleyin ve kendi ortamınızdaki sonucu PR'a yazın.

## PR akışı

Örnek Serranur içindir. Diğerleri yalnız kendi dizinini ve commit mesajını değiştirir.

    git status --short
    git add modules/eyes/
    git diff --cached --stat
    git commit -m "feat(eyes): extract blink features and report coverage"
    git fetch origin
    git merge origin/develop
    .\.venv\Scripts\python.exe -m unittest discover -v
    git push -u origin HEAD
    gh pr create --base develop --web

CLI yoksa GitHub'da Compare & pull request ile base olarak develop seçin. Erken geri bildirim için draft PR açın. Ortak dosya gereksinimlerini issue altına yazın. Kod ve sonuç incelemesinden sonra Ezgi birleştirir. Ezgi'nin PR'ını bir ekip arkadaşı inceler. develop ve main'e doğrudan push yapmayın. Entegrasyon dalını en güncel origin/develop üzerinden açın. 24 Aralık'ta develop → main teslim PR'ı açın.

## Kaynaklar

- [Veri denetimi ve Colab](docs/AUDIT.md)
- [Deney tasarımı ve literatür](docs/EXPERIMENTS.md)
- [Format, zaman çizelgesi ve teslimler](docs/CONTRACT.md)

Yüz, ses, maske, ham özellikler, kimlik ve izin kayıtları, ağırlıklar ve notebook çıktıları özel kalır. .gitignore tek başına tüm uzantıları garanti etmez. Commit öncesi dosyaları inceleyin.


## AV-Guard V6 | Evaluation and demonstration

The evaluation uses 52 clips from 26 source pairs with five grouped folds. The quality-weighted system correctly classified 44 clips (F1 0.8462). The audio-and-eyes ablation classified 45 correctly. The exploratory SyncNet blend classified 43 correctly. These findings describe this dataset only.

- [Evaluation, limitations and demonstration commands](docs/PILOT_AND_SYNC.md)
- [Grouped fusion experiment](integration/EXPERIMENT.md)
- [Local video analysis](live_demo/README.md)

Run tests with python -m unittest discover -v from the project root. Keep videos, labels, CSV files, weights and generated reports private.
