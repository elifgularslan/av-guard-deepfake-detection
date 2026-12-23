# AV-Guard • Yerel video ölçümü

Proje kökünde integration/ENVIRONMENTS.md içindeki iki ortamı kurun. FFmpeg ve FFprobe PATH içinde olmalıdır. Ana ortam local/face_landmarker.task dosyasını, tam mod ayrıca kurulu local/syncnet_python/SyncNetModel.py ve local/syncnet_v2.model dosyalarını kullanır. Otomatik model indirme yoktur.

    .\.venv\Scripts\python.exe -m unittest live_demo.test_live -v
    .\.venv\Scripts\python.exe -m live_demo.app data/pilot29/original.mp4 --fast
    .\.venv\Scripts\python.exe -m live_demo.app data/pilot29/fake.mp4
    .\.venv\Scripts\python.exe -m live_demo.app

Son komut Tk dosya seçicisini açar. Göz ortamının yolu farklıysa --eyes ile python.exe yolunu belirtin. Hızlı mod SyncNet'i atlar. Tam mod CPU üzerinde sürebilir. Yerel, güvenilir, 2–90 saniyelik, döndürme etiketi olmayan, tarayıcıda oynatılabilen H.264/AAC MP4 önerilir. Kısa veya sessiz videolarda SyncNet ölçümü gelmeyebilir.

Göz ölçümü ayrı Python sürecinde FaceMesh ve adaptif EAR ile yapılır. Renkli noktalar ana ortamın Face Landmarker çıktısıdır. İki izleyici küçük konum farkları üretebilir. MAR iç dudak açıklığının ağız genişliğine oranıdır. Ses grafiği 16 kHz mono örneklerin 20 ms içindeki mutlak tepe genliğini gösterir. SyncNet kayması ve güveni klip düzeyindedir. Ses başlangıç farkı ses örneklerine uygulanır. Grafiklere tıklayın veya kapanma adaylarını seçin.

Her çalıştırmada outputs/live_demo içinde bir HTML üretilir. Tarayıcı videoyu özgün yerel yolundan oynatır. HTML yerel dosya yolu ve yüz ölçümleri içerir, paylaşmayın ve repoya eklemeyin. Eğitilmiş füzyon tahmini yapılmaz. Model temelli ölçümler CPU işleminden sonra gösterilir. 52 kliplik deney ayrı tutulur.
