from pathlib import Path

CLASSES = [
    "Cheque",           # Cek
    "Promissory_Note",  # Senet
    "Invoice",          # Fatura
    "Receipt",          # Makbuz
    "Bank_Slip",        # Banka dekontu
]

_ROOT = Path(__file__).resolve().parent
YOLO_MODEL_PATH = str(_ROOT.parent / "modeller" / "yolo_baslangic" / "best.pt")
FUSION_WEIGHTS_PATH = str(_ROOT / "checkpoints" / "fusion_mlp_pilot.pt")
TROCR_MODEL_NAME = "microsoft/trocr-base-handwritten"
BERTURK_MODEL_NAME = "dbmdz/bert-base-turkish-cased"

YOLO_CONF_THRESHOLD = 0.25
LOW_CONFIDENCE_THRESHOLD = 0.60
MAX_IMAGE_LONG_SIDE = 1600
LINE_Y_TOLERANCE_RATIO = 0.60

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)