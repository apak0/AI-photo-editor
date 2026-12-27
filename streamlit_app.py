import csv
import io
import zipfile
from collections import Counter

import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

from album import kategorileri_bul


@st.cache_resource
def model_yukle():
    return YOLO("yolo26n.pt")


st.title("📷 Akıllı Albüm")
guven = st.slider("Güven eşiği", 0.1, 0.9, 0.4)
dosyalar = st.file_uploader("Fotoğrafları seçin (en fazla 20)",
                            type=["jpg", "jpeg", "png", "webp"],
                            accept_multiple_files=True)

if dosyalar and st.button("Düzenle", type="primary"):
    model = model_yukle()
    paket, tablo = io.BytesIO(), io.StringIO()
    yazici = csv.writer(tablo)
    yazici.writerow(["dosya", "kategoriler", "kisi_sayisi", "nesneler"])
    with zipfile.ZipFile(paket, "w") as z:
        for i, d in enumerate(dosyalar[:20], 1):
            try:
                resim = ImageOps.exif_transpose(Image.open(d)).convert("RGB")
                r = model.predict(resim, conf=guven, verbose=False)[0]
            except Exception as hata:
                st.warning(f"{d.name} işlenemedi: {hata}")
                continue
            etiketler = [r.names[int(c)] for c in r.boxes.cls]
            sayim = Counter(etiketler)
            kategoriler = kategorileri_bul(etiketler)
            st.image(r.plot()[..., ::-1],
                     caption=f"{d.name}: {', '.join(kategoriler)}")
            for k in kategoriler:
                z.writestr(f"{k}/{i:02d}_{d.name}", d.getvalue())
            yazici.writerow([d.name, ";".join(kategoriler), sayim["person"],
                             "; ".join(f"{n} x{a}" for n, a in sayim.items())])
        z.writestr("rapor.csv", tablo.getvalue().encode("utf-8-sig"))
    st.download_button("Düzenlenmiş albümü indir (ZIP)", paket.getvalue(),
                       "album.zip", "application/zip")
