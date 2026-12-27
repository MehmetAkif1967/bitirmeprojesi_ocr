"""moganai/turkish-synthetic-documents (CC BY 4.0) parçasından fatura seçip veri setine ekler.

150 tarama + 150 fotoğraf; 210/45/45 ayrım. Faturalarda el yazısı/imza olmadığından YOLO etiketleri boştur.
Tekrar çalıştırılırsa eski fatura kayıtlarının yerine yazar.
Kullanım: python fatura_ekle.py <parquet> <veri_seti> [adet]
"""
import json, random, sys
from pathlib import Path
import pyarrow.parquet as pq

kaynak, kok, adet = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 300
t = pq.read_table(kaynak, columns=["image", "id", "tur", "text", "gorunum"], filters=[("tur", "=", "fatura")]).to_pylist()
random.Random(2026).shuffle(t)
sec = [x for ikili in zip([x for x in t if x["gorunum"] == "foto"][:adet // 2], [x for x in t if x["gorunum"] == "tarama"][:adet // 2]) for x in ikili]
assert len(sec) == adet, f"yalnızca {len(sec)} uygun fatura var"
kayit = []
for i, x in enumerate(sec):
    kume = "train" if i < adet * .7 else "val" if i < adet * .85 else "test"; ad = f"fatura_{i:05d}"
    (kok / "goruntuler" / kume / f"{ad}.jpg").write_bytes(x["image"]["bytes"]); (kok / "etiketler" / kume / f"{ad}.txt").write_text("")
    kayit.append({"dosya": f"goruntuler/{kume}/{ad}.jpg", "tur": "fatura", "kume": kume, "gorunum": x["gorunum"], "el_yazisi_tipi": None,
                  "kaynak": f"moganai/turkish-synthetic-documents:{x['id']}", "metin": x["text"], "satirlar": []})
j = kok / "belgeler.jsonl"; eski = [s for s in j.read_text(encoding="utf8").splitlines() if json.loads(s)["tur"] != "fatura"]
j.write_text("\n".join(eski + [json.dumps(k, ensure_ascii=False) for k in kayit]) + "\n", encoding="utf8"); print(len(kayit), "fatura eklendi; toplam", len(eski) + len(kayit))
