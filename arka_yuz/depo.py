"""Sonuç ve işlem durumu yönetimi: JSON dosyaları (SDD 5.5, 6.1)."""
import json
import os
import shutil
import time
from pathlib import Path

from . import ayarlar


def _isler() -> Path: return ayarlar.DEPO / "isler"
def belge_dizini(document_id: str) -> Path: return ayarlar.DEPO / "belgeler" / document_id


def hazirla():
    _isler().mkdir(parents=True, exist_ok=True)
    (ayarlar.DEPO / "belgeler").mkdir(parents=True, exist_ok=True)


def _dene(islem):
    """Windows'ta başka süreç dosyayı açıkken oluşan kısa süreli erişim hatalarında yeniden dener."""
    for i in range(40):
        try:
            return islem()
        except PermissionError:
            if i == 39:
                raise
            time.sleep(0.025)


def yaz(yol: Path, veri: dict):
    gecici = yol.with_name(yol.name + ".tmp")
    gecici.write_text(json.dumps(veri, ensure_ascii=False), encoding="utf-8")
    _dene(lambda: os.replace(gecici, yol))


def oku(yol: Path) -> dict | None:
    try:
        return json.loads(_dene(lambda: yol.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None


def is_oku(job_id): return oku(_isler() / f"{job_id}.json")
def is_yaz(kayit): yaz(_isler() / f"{kayit['job_id']}.json", kayit)


def is_guncelle(job_id, status, error=None):
    kayit = is_oku(job_id)
    kayit.update(status=status)
    kayit.pop("error", None)
    if error:
        kayit["error"] = error
    is_yaz(kayit)


def tum_isler() -> list[dict]:
    k = [oku(p) for p in _isler().glob("*.json")]
    return sorted((x for x in k if x), key=lambda x: x["uploaded_at"], reverse=True)


def belge_isi(document_id) -> dict | None:
    b = oku(belge_dizini(document_id) / "belge.json")
    return is_oku(b["job_id"]) if b else None


def sil(kayit):
    shutil.rmtree(belge_dizini(kayit["document_id"]))
    (_isler() / f"{kayit['job_id']}.json").unlink(missing_ok=True)
