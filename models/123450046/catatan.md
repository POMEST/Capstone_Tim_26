# Catatan Jalur Transformer (trf) — NIM 123450046

## Pilihan Arsitektur & Penyempurnaan Sprint 2
- **Patch Embedding (`Conv1d`, `patch_size=20`, `stride=20`)**:
  Jendela masukan 1 detik bergrid 400 Hz (`[400, 7]`) diubah menjadi 20 token berdimensi `d_model=64`. Pada Sprint 2 ukuran patch diperbesar dari `10` (Sprint 1) menjadi `20` (50 ms/token) karena terbukti meningkatkan `val_macro_f1` dari `0.6319` ke `0.6651` (seed 1) sekaligus memangkas biaya attention.
- **Transformer Encoder (`num_layers=2`, `nhead=4`, `dim_feedforward=128`, `norm_first=True`, `GELU`)**:
  Pre-LN (`norm_first=True`) menjaga kestabilan gradien pada dataset berukuran sedang/kecil (`473` jendela latih). Token `[CLS]` dan positional embedding dipelajari untuk meringkas pola global antar-patch (`77.764` parameter; ukuran ONNX `358.8 KB`).
- **Optimizer (`AdamW`, `lr=1e-3`, `CosineAnnealingLR`) & Loss**:
  `AdamW` (`weight_decay=1e-4`) dengan `CosineAnnealingLR` (30 epoch) dan bobot kelas frekuensi-terbalik pada `CrossEntropyLoss` agar kelas minoritas (75% tutupan) tetap terwakili pada metrik **F1-makro**.

## Catatan Protokol Split (S0 vs S1)
Pada `src/protokol/data.py`, 8 blok fisik dibagi menjadi `blok_latih_val` (4 blok: 1 blok per kelas) dan `blok_test` (4 blok: 1 blok per kelas). Karena `blok_latih_val` hanya memiliki 1 blok per kelas, validasi pada protokol baku (`X_val`, 135 jendela) bersifat **dalam-blok (S0)**, sedangkan evaluasi **lintas-blok (S1)** berada pada `blok_test` yang belum dijalankan di Sprint 2 sesuai aturan larangan `--final`. Oleh karena itu angka Sprint 2 di bawah mencerminkan **S0**, dan batas interpretasi ini dicatat untuk laporan tim.

## Eksperimen Ablation (Data Meja `sesi-20261117-160506`, Seed 1)

### Ablation 1 — Kontribusi Kanal Sensor (`patch=10`, `pool=cls`)
| Varian | Perintah | Kanal | Params | val_acc | val_macro_f1 |
|---|---|---|---|---|---|
| X0: Semua sensor (Sprint 1) | `python models/123450046/run.py --seed 1 --patch-size 10` | 7 (IMU + arus) | 74,564 | 0.7259 | 0.6319 |
| X1: Getaran saja | `python models/123450046/run.py --seed 1 --patch-size 10 --sensor getaran` | 6 (IMU) | 73,924 | 0.7333 | **0.6873** |
| X2: Arus saja | `python models/123450046/run.py --seed 1 --patch-size 10 --sensor arus` | 1 (arus) | 70,724 | 0.2741 | 0.4095 |

**Kesimpulan:** Sinyal getaran IMU (`X1`, `val_macro_f1 = 0.6873`) membawa informasi utama pembeda tutupan kipas, sedangkan arus saja (`X2`, `0.4095`) lemah dan jauh di bawah kombinasi maupun getaran saja.

### Ablation 2 — Ukuran Patch & Mode Pooling (`sensor=semua`)
| Varian | Perintah | Token | Params | val_acc | val_macro_f1 |
|---|---|---|---|---|---|
| Baseline Sprint 1 (`patch=10`, `cls`) | `python models/123450046/run.py --seed 1 --patch-size 10` | 40 | 74,564 | 0.7259 | 0.6319 |
| `patch=20`, `cls` (Final Sprint 2) | `python models/123450046/run.py --seed 1 --patch-size 20` | 20 | 77,764 | **0.7481** | **0.6651** |
| `patch=10`, `pool=mean` | `python models/123450046/run.py --seed 1 --patch-size 10 --pool mean` | 40 | 74,500 | 0.7111 | 0.6603 |

**Kesimpulan:** Memperbesar `patch_size` dari `10` ke `20` meningkatkan `val_macro_f1` (+0.0332) dan `val_acc` (+0.0222) pada semua sensor dengan jumlah token setengahnya.

### Diagnostik Kecepatan Kipas (`patch=20`, `sensor=semua`, Seed 1)
| Kecepatan (`kipas`) | n jendela val | val_acc | val_macro_f1 |
|---|---|---|---|
| 120 | 53 | 0.9245 | 0.6331 |
| 190 | 41 | 0.3659 | 0.1788 |
| 255 | 41 | 0.9024 | 0.6793 |

**Kesimpulan:** Pada split validasi S0, performa cukup baik di kecepatan `120` (`0.6331`) dan `255` (`0.6793`), namun jatuh di kecepatan menengah `190` (`0.1788`, kemungkinan dipengaruhi ketimpangan kondisi/kelas pada validasi).

## Hasil 3 Seed Konfigurasi Akhir (`patch_size=20`, `sensor=semua`, tanpa `--final`)
| Seed | Epoch terbaik | val_acc | val_macro_f1 | Latensi (ms/jendela) | Ukuran ONNX (KB) |
|---|---|---|---|---|---|
| 1 | 16/30 | 0.748148 | 0.665131 | 1.012 | 358.8 |
| 2 | 14/30 | 0.725926 | 0.651296 | 0.817 | 358.8 |
| 3 | 22/30 | 0.755556 | 0.674702 | 0.166 | 358.8 |
| **Rerata ± SD** | — | **0.7432 ± 0.0154** | **0.6637 ± 0.0118** | — | **358.8** |

> Di atas tebakan acak 4 kelas (`0.25`) pada protokol S0; sesuai saran pembimbing, jalur Transformer berperan sebagai pembanding/diagnostik di atas protokol baku.

## Cara Menjalankan
```bash
python models/123450046/run.py --seed 1
python models/123450046/run.py --seed 2
python models/123450046/run.py --seed 3
```
*(Jangan jalankan `--final` di Sprint 2; `--final` hanya dijalankan sekali pada evaluasi akhir oleh Penjaga Data.)*
