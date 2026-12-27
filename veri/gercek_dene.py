"""Eğitilmiş modeli gerçek belge fotoğraflarında dener; kutuları çizer ve sayıları yazar.

Kullanım: python veri/gercek_dene.py <best.pt> [imgsz]
"""
import collections, json, sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

kok = Path(__file__).resolve().parent.parent / "gercek_test"; boy = int(sys.argv[2]) if len(sys.argv) > 2 else 640
cik = kok / f"tahminler_{boy}"; cik.mkdir(exist_ok=True); m = YOLO(sys.argv[1]); ozet = {}
for f in sorted((kok / "goruntuler").glob("*.jpg")):
    a = cv2.imdecode(np.fromfile(f, np.uint8), 1); s = 1600 / max(a.shape[:2])
    if s < 1: a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    n = collections.Counter()
    for k in m.predict(a.copy(), imgsz=boy, conf=0.25, verbose=False)[0].boxes:
        x1, y1, x2, y2 = map(int, k.xyxy[0]); c = int(k.cls); n["imza" if c else "el_yazisi"] += 1; renk = (0, 0, 255) if c else (0, 160, 0)
        cv2.rectangle(a, (x1, y1), (x2, y2), renk, 3); cv2.putText(a, f"{float(k.conf):.2f}", (x1, max(15, y1 - 5)), 0, .7, renk, 2)
    cv2.imencode(".jpg", a)[1].tofile(cik / f.name); ozet[f.stem] = dict(n); print(f.stem, dict(n))
(cik / "sayilar.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf8")
