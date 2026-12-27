"""YOLOv11n ile el yazısı satırı ve imza tespiti eğitimi; en iyi ağırlığı ayrı test kümesinde ölçer.

Kullanım: python veri/egit_yolo.py --epoch 30 [--oran 1.0] [--ad yolo_baslangic]
"""
import argparse, json, shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

KOK = Path(__file__).resolve().parent.parent


def hazirla(hedef):
    """Ultralytics images/labels adlarını beklediği için veri setini kısa bir yola bu adlarla kopyalar."""
    for a, b in (("goruntuler", "images"), ("etiketler", "labels")):
        shutil.copytree(KOK / "veri_seti" / a, hedef / b, dirs_exist_ok=True)
    y = hedef / "veri.yaml"
    y.write_text(yaml.safe_dump({"path": str(hedef), "train": "images/train", "val": "images/val", "test": "images/test",
                                 "names": {0: "el_yazisi", 1: "imza"}}, allow_unicode=True), encoding="utf8")
    return y


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--epoch", type=int, default=30); p.add_argument("--oran", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=12); p.add_argument("--ad", default="yolo_baslangic")
    p.add_argument("--calisma", default=str(Path.home() / "bm495-ortam" / "calisma")); a = p.parse_args()
    cal = Path(a.calisma); veri = hazirla(cal / "veri")
    m = YOLO(str(KOK / "modeller" / "yolo11n.pt"))
    # Yazı yönü anlamlı olduğundan yatay çevirme kapalı
    m.train(data=str(veri), epochs=a.epoch, imgsz=640, batch=a.batch, workers=4, fraction=a.oran, seed=2026, fliplr=0.0,
            project=str(cal / "sonuc"), name=a.ad, exist_ok=True, verbose=False, plots=a.oran == 1.0)
    en_iyi = YOLO(str(cal / "sonuc" / a.ad / "weights" / "best.pt"))
    r = en_iyi.val(data=str(veri), split="test", imgsz=640, batch=a.batch, workers=2, project=str(cal / "sonuc"), name=a.ad + "_test", exist_ok=True, verbose=False)
    s = {"epoch": a.epoch, "egitim_orani": a.oran, "test_kumesi": "sentetik, 225 görüntü", "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4),
         "sinif": {r.names[c]: dict(zip(("kesinlik", "duyarlilik", "AP50", "AP50_95"), (round(float(v), 4) for v in r.box.class_result(i)))) for i, c in enumerate(r.box.ap_class_index)}}
    (cal / "sonuc" / a.ad / "test_sonucu.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf8"); print("SONUC", json.dumps(s, ensure_ascii=False))
