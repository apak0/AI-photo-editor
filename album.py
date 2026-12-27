"""Akıllı Albüm: fotoğrafları YOLO26 ile içeriğine göre düzenler."""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

KATEGORILER = {
    "insanlar": {"person"},
    "hayvanlar": {"bird", "cat", "dog", "horse", "sheep", "cow",
                  "elephant", "bear", "zebra", "giraffe"},
    "araclar": {"bicycle", "car", "motorcycle", "airplane", "bus",
                "train", "truck", "boat"},
    "yemekler": {"banana", "apple", "sandwich", "orange", "broccoli",
                 "carrot", "hot dog", "pizza", "donut", "cake"},
}
UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def kategorileri_bul(etiketler):
    bulunan = [ad for ad, siniflar in KATEGORILER.items() if siniflar & set(etiketler)]
    return bulunan or ["diger"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("girdi", type=Path, help="Fotoğraf klasörü")
    p.add_argument("--cikti", type=Path, default=Path("sonuc"))
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--guven", type=float, default=0.4, help="Güven eşiği (0-1)")
    args = p.parse_args()

    if not args.girdi.is_dir():
        p.error(f"Klasör bulunamadı: {args.girdi}")
    cikti = args.cikti.resolve()
    fotograflar = [f for f in sorted(args.girdi.rglob("*"))
                   if f.suffix.lower() in UZANTILAR
                   and cikti not in f.resolve().parents]
    if not fotograflar:
        p.error("Klasörde desteklenen fotoğraf yok.")

    model = YOLO(args.model)
    (cikti / "isaretli").mkdir(parents=True, exist_ok=True)
    satirlar, ozet = [], Counter()

    for i, foto in enumerate(fotograflar, 1):
        # Alt klasörlerdeki aynı adlı dosyalar birbirini ezmesin
        ad = "__".join(foto.relative_to(args.girdi).parts)
        try:
            r = model.predict(str(foto), conf=args.guven, verbose=False)[0]
            etiketler = [r.names[int(c)] for c in r.boxes.cls]
            r.save(filename=str(cikti / "isaretli" / ad))
            kategoriler = kategorileri_bul(etiketler)
            for k in kategoriler:
                (cikti / k).mkdir(exist_ok=True)
                shutil.copy2(foto, cikti / k / ad)
                ozet[k] += 1
        except Exception as hata:
            print(f"Atlandı: {foto} ({hata})")
            continue

        sayim = Counter(etiketler)
        satirlar.append([str(foto), ";".join(kategoriler),
                         sayim["person"],
                         "; ".join(f"{n} x{a}" for n, a in sayim.items())])
        print(f"[{i}/{len(fotograflar)}] {foto.name} -> {', '.join(kategoriler)}")

    with open(cikti / "rapor.csv", "w", newline="", encoding="utf-8-sig") as f:
        yazici = csv.writer(f)
        yazici.writerow(["dosya", "kategoriler", "kisi_sayisi", "nesneler"])
        yazici.writerows(satirlar)

    print("\nÖzet:", dict(ozet))
    print("Sonuçlar:", cikti)


if __name__ == "__main__":
    main()
