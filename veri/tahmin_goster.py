"""Test kümesinden her türe ait ilk örnekte modelin tahminlerini çizer (yeşil: el yazısı, kırmızı: imza).

Kullanım: python veri/tahmin_goster.py <best.pt> <cikti.png>
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

kok = Path(__file__).resolve().parent.parent / "veri_seti" / "goruntuler" / "test"
model, kareler = YOLO(sys.argv[1]), []
for tur in ("cek", "senet", "makbuz", "dekont", "fatura"):
    for f in sorted(kok.glob(f"{tur}_*.jpg"))[:2]:
        a = cv2.imdecode(np.fromfile(f, np.uint8), 1)
        for k in model.predict(a, imgsz=640, conf=0.25, verbose=False)[0].boxes:
            x1, y1, x2, y2 = map(int, k.xyxy[0]); renk = (0, 0, 255) if int(k.cls) else (0, 160, 0)
            cv2.rectangle(a, (x1, y1), (x2, y2), renk, 3); cv2.putText(a, f"{float(k.conf):.2f}", (x1, y1 - 5), 0, .7, renk, 2)
        s = min(700 / a.shape[1], 520 / a.shape[0]); a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        z = np.full((530, 710, 3), 255, np.uint8); z[:a.shape[0], :a.shape[1]] = a; kareler.append(z)
cv2.imencode(".png", np.vstack([np.hstack(kareler[i:i + 2]) for i in range(0, 10, 2)]))[1].tofile(sys.argv[2])
