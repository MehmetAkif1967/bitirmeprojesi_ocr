# Doküman Sınıflandırma ve OCR Sistemi (BM495)

İlk sürüm: belge yükleme, YOLOv11 ile el yazısı ve imza tespiti, sonuçların sayfa üzerinde gösterimi.

**Henüz yok:** maskeleme, metin tanıma (TrOCR, PaddleOCR), metin birleştirme, sınıflandırma, TXT dışa aktarma, React arayüzü. Şu anki sayfa geçici, sade bir HTML sayfasıdır.

## Klasörler

- `arka_yuz/` FastAPI uygulaması ve işçi süreci
- `testler/` otomatik testler
- `veri/` veri üretme, eğitim ve deneme betikleri
- `veri_seti/` 1.500 sentetik belge
- `modeller/yolo_baslangic/` ilk eğitilen model ve test sonucu
- `depo/` yüklenen belgeler ve sonuçları (paylaşmayın)

## Çalıştırma

Python 3.11 ortamında, proje klasöründe:

    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
    python -m uvicorn arka_yuz.main:app --host 127.0.0.1 --port 8000

Ardından http://127.0.0.1:8000 adresini açın. Uç nokta listesi `/docs` sayfasındadır.

Testler: `python -m pytest testler`
