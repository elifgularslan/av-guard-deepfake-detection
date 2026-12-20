## İlk çalıştırma

Colab için 01_audit.ipynb dosyasını açın. Denetim kodu defterin içinde. Drive'daki paylaşılan DIP_Dataset klasörüne Drive'ım altında aynı adla kısayol ekleyin. Defterin yalnızca kendi hesabınızda çalıştırdığınız kopyasına Drive izni verin. Sonuçları indirin. Kod değişirse python build_notebook.py ile defteri yenileyin.

Windows PowerShell içinde proje kökünden çalıştırın.

    .\.venv\Scripts\python.exe audit.py "$HOME\Downloads\DIP_Dataset"

Yol örnektir. Alt klasörleri koruyun. Python 3.10+ ve FFmpeg gerekir. 25 adayın altında komut raporları yazıp 1 döndürür. İlk test FFmpeg'in libx264 ve FFV1 desteğini gerektirir.

## Raporları okuma

- reports/inventory.csv tüm desteklenen videoları, çözünürlüğü, süreyi, kare sayısını ve ses akışını listeler. Ses akışının varlığı konuşmayı doğrulamaz.
- reports/pairs.csv her maske seçeneğine bir satır ayırır. Önce fake_count ve original_count satırlarına bakın. Aynı adlı dosyaları silmeden önce kaynak kişiyi ve kareleri kontrol edin. İki maske de geçerse birini seçin. Numarayı yalnız bir kez sayın.
- candidate otomatik ön elemeden geçti demektir. ID benzersizliği içerik benzersizliğini kanıtlamaz. Aynı çekimi farklı adla tekrar saymayın. Görüntüyü, konuşanı, kullanım iznini ve maske bindirmesini elle inceleyin.
- mask_alignment boyut, kare sayısı veya ilk kareye göre zaman çizelgesi farkını gösterir. 2 ms tolerans teknik tercihtir. review_source_alignment kaynak boyutu değiştiğinde veya süre farkı 50 ms'yi aştığında elle inceleme ister.
- non_binary griye açıldığında 0 veya 255 dışında değer bulunduğunu gösterir. MP4 sıkıştırması bu soruna yol açabilir. Önce kayıpsız kaynağı arayın. active_s değeri 128 ve üzerinde en az bir piksel bulunan karelerin toplam süresidir. Tek piksel gürültüsü bu süreyi şişirebilir. Son kare süresi eksikse medyan kare aralığı kullanılır.
- Yalnız ses değişimlerini, genel örnekleri ve ekran kayıtlarını ayrı inceleyin. Yüz ve ses doğrulanmadan dosya adından kesin etiket atamayın.

