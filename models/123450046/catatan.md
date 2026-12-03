# Catatan Jalur Transformer (trf) — NIM 123450046

## Pilihan Arsitektur & Alasan
- **Patch Embedding (`Conv1d`, `patch_size=10`, `stride=10`)**:
  Jendela masukan 1 detik bergrid 400 Hz (`[400, 7]`) diubah menjadi 40 token berdimensi `d_model=64`. Pendekatan patch lebih efisien dibanding self-attention penuh pada 400 langkah waktu (mengurangi kompleksitas attention dari $400^2$ menjadi $40^2$) sekaligus meredam derau sampel tunggal.
- **Transformer Encoder (`num_layers=2`, `nhead=4`, `dim_feedforward=128`, `norm_first=True`, `GELU`)**:
  Pre-LN (`norm_first=True`) menjaga kestabilan gradien pada dataset berukuran sedang/kecil. Token `[CLS]` dan positional embedding dipelajari untuk meringkas pola global antar-patch dalam satu jendela 1 detik.
- **Optimizer (`AdamW`, `lr=1e-3`, `weight_decay=1e-4`, `CosineAnnealingLR`) & Regularisasi**:
  `AdamW` dengan `CosineAnnealingLR` memisahkan *weight decay* dari pembaruan adaptif. Regularisasi memakai `Dropout(0.2)`, *gradient clipping* (`max_norm=2.0`), augmentasi latih (*cyclic time shift* + *Gaussian noise* `0.02`), dan bobot kelas frekuensi-terbalik pada `CrossEntropyLoss` agar kelas yang lebih sedikit tetap terwakili pada metrik **F1-makro**.

## Hasil Sprint 1 (Data Primer Meja `data/sesi_meja_t26/`, `data_hash`: `af7acc147432cbea131238eecc5f629e`)
| Model / Konfigurasi | Seed | `val_acc` | `val_macro_f1` | Durasi (s) | Catatan |
|---|---|---|---|---|---|
| Baseline linear (`src.common.baseline`) | 1 | 0.488889 | 0.418796 | 1.0 | Batas bawah (`results/baseline/metrics.json`) |
| Pembanding non-DL (`src.protokol.pembanding_rf`) | 2026 | 0.770370 | 0.669402 | 4.4 | Statistik + FFT + Random Forest (`results/pembanding_rf/metrics.json`) |
| **KipasTransformer (`models/123450046/run.py`)** | **42** | **0.733333** | **0.665060** | **32.3** | 74.564 parameter, latensi `0.131 ms/jendela`, epoch terbaik `27/30` |

## Cara Menjalankan & Verifikasi
```bash
python models/123450046/run.py --seed 42
python models/123450046/verifikasi.py
```
Untuk evaluasi akhir (hanya sekali di Sprint 2):
```bash
python models/123450046/run.py --seed 42 --final
```

## Rencana Sprint 2 (Hyperparameter Tuning, Ablation >= 2, & 3 Seed)
- Evaluasi 3 seed (`--seed 1`, `--seed 2`, `--seed 3`) pada konfigurasi terbaik.
- Ablation: `--sensor getaran` vs `--sensor arus`, `--pool cls` vs `--pool mean`, `--no-augment`, `--no-class-weight`.
- Pemasangan `onnx` & `onnxscript` untuk mencatat ukuran berkas `model.onnx` (KB) dan latensi di laptop meja.
