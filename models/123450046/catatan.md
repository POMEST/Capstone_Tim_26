# Catatan Jalur Transformer (trf) — NIM 123450046

## Pilihan Arsitektur & Alasan
- **Patch Embedding (`Conv1d`, `patch_size=10`, `stride=10`)**:
  Jendela masukan 1 detik bergrid 400 Hz (`[400, 7]`) diubah menjadi 40 token berdimensi `d_model=64`. Pendekatan patch lebih efisien dibanding self-attention penuh pada 400 langkah waktu (mengurangi kompleksitas attention dari $400^2$ menjadi $40^2$) sekaligus meredam derau sampel tunggal.
- **Transformer Encoder (`num_layers=2`, `nhead=4`, `dim_feedforward=128`, `norm_first=True`, `GELU`)**:
  Pre-LN (`norm_first=True`) menjaga kestabilan gradien pada dataset berukuran sedang/kecil. Token `[CLS]` dan positional embedding dipelajari untuk meringkas pola global antar-patch dalam satu jendela 1 detik.
- **Optimizer (`AdamW`, `lr=1e-3`, `CosineAnnealingLR`) & Loss**:
  `AdamW` dengan `CosineAnnealingLR` cocok untuk Transformer karena memisahkan *weight decay* dari pembaruan adaptif. Bobot kelas frekuensi-terbalik digunakan pada `CrossEntropyLoss` agar kelas yang lebih sedikit tetap terwakili pada metrik **F1-makro**.

## Cara Menjalankan
```bash
python models/123450046/run.py --seed 1
```
Untuk evaluasi akhir (hanya sekali di Sprint 2):
```bash
python models/123450046/run.py --seed 1 --final
```
