# Akıllı Albüm (Ultralytics YOLO26)

Bir klasördeki fotoğrafları tarar, nesneleri tanır ve şunları üretir:
- `insanlar/`, `hayvanlar/`, `araclar/`, `yemekler/`, `diger/` klasörlerine kopyalar
- `isaretli/`: kutu ve etiket çizilmiş fotoğraflar
- `rapor.csv`: her fotoğraftaki nesneler ve kişi sayısı

## Kurulum ve çalıştırma
    pip install -r requirements.txt
    python album.py fotograflarim
    python album.py fotograflarim --cikti sonuc2 --guven 0.6 --model yolo26s.pt

İlk çalıştırmada model otomatik indirilir (internet gerekir).
Orijinal fotoğraflar değiştirilmez. Bir fotoğraf birden fazla kategoriye girebilir.

Not: Ultralytics AGPL-3.0 lisanslıdır; kapalı kaynak ticari kullanım için ayrı lisans gerekir.
"# AI-photo-editor" 
