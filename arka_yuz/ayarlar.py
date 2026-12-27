"""Uygulama ayarları. Her biri ortam değişkeniyle değiştirilebilir."""
import os
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
DEPO = Path(os.environ.get("BM495_DEPO", KOK / "depo"))
MODEL = Path(os.environ.get("BM495_MODEL", KOK / "modeller" / "yolo_baslangic" / "best.pt"))
MAX_DOSYA = int(os.environ.get("BM495_MAX_DOSYA", 20 * 1024 * 1024))
MAX_SAYFA = int(os.environ.get("BM495_MAX_SAYFA", 20))
MAX_PIKSEL = 60_000_000
PDF_DPI = 200
SINIFLANDIRICI = Path(os.environ.get("BM495_SINIFLANDIRICI", KOK / "ocr_document" / "checkpoints" / "fusion_mlp_pilot.pt"))
GUVEN_ESIGI = 0.25
DUSUK_GUVEN = 0.60
UZUN_KENAR = 1600
