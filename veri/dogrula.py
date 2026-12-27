"""Veri setini denetler: görüntü/etiket eşleşmesi, kutu sınırları, kopyalar ve kümeler arası el yazısı ayrımı."""
import collections, hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
k = Path(sys.argv[1]); kay = [json.loads(s) for s in open(k / "belgeler.jsonl", encoding="utf8")]
hata, oz, sinif, tip = [], set(), collections.Counter(), collections.defaultdict(set)
def oku(x):
    ham = (k / x["dosya"]).read_bytes()
    return hashlib.md5(ham).hexdigest(), cv2.imdecode(np.frombuffer(ham, np.uint8), 1) is not None
with ThreadPoolExecutor(6) as havuz: okunan = list(havuz.map(oku, kay))
for x, (h, saglam) in zip(kay, okunan):
    f = k / x["dosya"]
    if h in oz: hata.append(("kopya", f.name))
    oz.add(h)
    if x["el_yazisi_tipi"]: tip[x["kume"]].add(x["el_yazisi_tipi"])
    if not saglam: hata.append(("okunamadı", f.name))
    for s in (k / x["dosya"].replace("goruntuler", "etiketler")).with_suffix(".txt").read_text().split("\n"):
        if not s: continue
        c, *v = s.split(); a, b, w, y = map(float, v); sinif[x["kume"], c] += 1
        if w <= 0 or y <= 0 or a - w / 2 < -1e-5 or a + w / 2 > 1 + 1e-5 or b - y / 2 < -1e-5 or b + y / 2 > 1 + 1e-5: hata.append(("kutu", f.name))
diskte = len(list(k.glob("goruntuler/*/*.jpg")))
print("belge", len(kay), "diskte", diskte, "hata", len(hata), hata[:5]); print("tür/küme", dict(collections.Counter((x["tur"], x["kume"]) for x in kay)))
print("kutular (0 el yazısı, 1 imza)", dict(sinif)); print("görünüm", dict(collections.Counter(x["gorunum"] for x in kay)))
t = list(tip.values()); print("el yazısı tipi kümeler arasında ortak mı:", any(t[i] & t[j] for i in range(len(t)) for j in range(i)))
sys.exit(bool(hata) or diskte != len(kay))
