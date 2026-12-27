# Doküman Sınıflandırma ve OCR Sistemi (BM495)

Çek, senet, fatura, makbuz ve banka dekontu belgelerini okuyup sınıflandıran web uygulaması.

Akış: YOLOv11 ile el yazısı ve imza tespiti, maskeleme, TrOCR (el yazısı) ve PP-OCRv6 (basılı metin), metin birleştirme, kural tabanlı sınıflandırma, gerekirse ResNet-18 + BERTurk + MLP.

**Eksikler:** TrOCR Türkçe için eğitilmedi (hazır İngilizce model, sonuçları hatalı). Arayüz geçici bir HTML sayfası, React sürümü yok.

## Klasörler

- `arka_yuz/` FastAPI uygulaması; `hat.py` işlem hattını uygulamaya bağlar
- `ocr_document/` metin tanıma ve sınıflandırma modülleri, sınıflandırıcı eğitimi, 1.000 belgelik pilot veri (Mahmut Eren Sarıcaoğlu)
- `veri/` veri üretme, eğitim ve ölçüm betikleri
- `veri_seti/` 1.500 belge, el yazısı ve imza kutularıyla
- `modeller/` eğitilen tespit modeli; `hat_sonucu.json` birleşik hattın ölçümü
- `gercek_test/` gerçek belgelerle deneme
- `testler/` otomatik testler
- `depo/` yüklenen belgeler (paylaşılmaz)

## Çalıştırma

Python 3.11 ortamında, proje klasöründe:

    python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
    python -m uvicorn arka_yuz.main:app --host 127.0.0.1 --port 8000

Ardından http://127.0.0.1:8000 adresini açın. İlk açılışta hazır modeller (yaklaşık 2 GB) indirilir, bu sırada yükleme "model hazır değil" yanıtı verir. Ekran kartında yaklaşık 3 GB bellek gerekir; ekran kartı yoksa işlemciyle, daha yavaş çalışır.

Testler: `python -m pytest testler`

Komut satırından: `cd ocr_document` ve `python run_pipeline.py --input edonusum-001.44.png`

Sınıflandırıcı eğitimi: `cd ocr_document` ve `python train_pilot_mlp.py`. Pilot görüntüler depoda yer kazanmak için PNG yerine JPEG olarak duruyor; kayıtlı model PNG sürümüyle eğitildi.

## Ölçüm (`python veri/hat_olc.py`)

| Test kümesi | Belge | Doğruluk | Makro F1 |
|---|---|---|---|
| `synthetic_pilot`, sınıflandırıcının eğitildiği üretici | 150 | 1,00 | 1,00 |
| `veri_seti`, sınıflandırıcının hiç görmediği üretici | 225 | 0,80 | 0,79 |

İki küme de sentetiktir. Sonuçlar gerçek belgelerdeki başarıyı göstermez.
