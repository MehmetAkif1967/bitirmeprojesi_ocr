from pathlib import Path

CLASSES = [
    "Cheque",           # Cek
    "Promissory_Note",  # Senet
    "Invoice",          # Fatura
    "Receipt",          # Makbuz
    "Bank_Slip",        # Banka dekontu
]

YOLO_MODEL_PATH = "yolo11n.pt"
TROCR_MODEL_NAME = "microsoft/trocr-base-handwritten"
BERTURK_MODEL_NAME = "dbmdz/bert-base-turkish-cased"

YOLO_CONF_THRESHOLD = 0.25
LOW_CONFIDENCE_THRESHOLD = 0.60
MAX_IMAGE_LONG_SIDE = 1600
LINE_Y_TOLERANCE_RATIO = 0.60

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)