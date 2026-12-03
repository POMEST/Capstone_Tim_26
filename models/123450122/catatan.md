# Catatan model 123450122 (Jalur TL — Transfer Learning)

## Arsitektur & adaptasi masukan
- **Masukan protokol**: `[N, 400, 7]` (jendela 1 detik pada grid 400 Hz; 6 kanal IMU `ax, ay, az, gx, gy, gz` + 1 kanal arus `kipas`).
- **Representasi 2D + Cabang Statistik**:
  - Spektrogram log-STFT (`n_fft=64`, `hop_length=8`, jendela Hann) 7 kanal dikelompokkan menjadi citra 3-kanal RGB (`R` = akselerometer `ax, ay, az`, `G` = giroskop `gx, gy, gz`, `B` = `arus`), di-resize bilinear ke `[N, 3, 64, 64]`, lalu dinormalisasi hanya dengan statistik `X_train`.
  - Cabang statistik (`cabang_stat`: `mean`, `std`, `rms` per kanal → 21 fitur, dinormalisasi dari `X_train` saja) diproyeksikan ke `64` dimensi agar informasi level DC arus kipas dan amplitudo getaran tidak hilang oleh normalisasi citra dan *global average pooling*.
- **Backbone & Strategi fine-tuning**: `ResNet-18` pralatih ImageNet-1K (`ResNet18_Weights.DEFAULT`) dengan `conv1`, `bn1`, `layer1`, dan `layer2` dibekukan (termasuk `BatchNorm2d` pada blok beku dijaga tetap dalam mode `eval()`), sedangkan `layer3`, `layer4`, `cabang_stat`, dan `head` (`Dropout(0.3) -> Linear(576, 4)`) di-*fine-tune*.

## Alasan optimizer
- `AdamW` (`lr=3e-4`, `weight_decay=1e-2`) dengan `CosineAnnealingLR` dipilih karena adaptasi bobot pralatih pada dataset latih kecil (`473` jendela pada data meja) membutuhkan pembaruan langkah adaptif dan *decoupled weight decay* agar stabil.

## Regularisasi & penanganan ketidakseimbangan kelas
- Pembekuan blok awal ResNet-18 (`conv1`–`layer2` dalam mode `eval()`), `weight_decay=1e-2`, `Dropout(0.3)`, `label_smoothing=0.05`, serta bobot kelas terbalik terhadap frekuensi data latih (`[167, 134, 121, 51]`) pada `cross_entropy` untuk menjaga performa metrik **F1-makro**.

## Hasil Sprint 1 (Data Primer Meja `data/sesi_meja_t26/`, `data_hash`: `af7acc147432cbea131238eecc5f629e`)
| Model / Konfigurasi | Seed | `val_acc` | `val_macro_f1` | Durasi (s) | Berkas hasil |
|---|---|---|---|---|---|
| Baseline linear (`src.common.baseline`) | 2026 | 0.555556 | 0.501734 | 1.6 | `results/baseline/metrics.json` |
| Pembanding non-DL (`src.protokol.pembanding_rf`) | 2026 | 0.770370 | 0.669402 | 4.4 | `results/pembanding_rf/metrics.json` |
| **TL ResNet-18 Hybrid (`models/123450122/run.py`)** | **1** | **0.548148** | **0.513380** | **126.9** | `results/123450122/metrics.json` |

Catatan diagnostik Sprint 1:
- Pada percobaan awal (STFT 7->3 kanal tanpa cabang DC/RMS dan `BatchNorm` blok beku masih di mode `train()`), `val_macro_f1` hanya mencapai `0.356854` karena *overfitting* pada 473 sampel latih dan hilangnya level DC arus kipas.
- Pengelompokan citra RGB `[acc, gyro, arus]`, menjaga `BatchNorm2d` blok beku pada mode `eval()`, serta penambahan cabang statistik `mean/std/rms` menaikkan `val_macro_f1` menjadi `0.513380` (melampaui baseline linear `+0.0116`, tetapi masih di bawah pembanding non-DL Random Forest `0.669402`).

*(Sebelumnya pada data simulasi dummy `data/sesi_simulasi/`, `data_hash`: `32f8c4f2f268315a3cd57fdf11691978`, arsitektur awal memperoleh `val_acc = 0.989474`, `val_macro_f1 = 0.988044`.)*

## Pencarian hyperparameter & Ablation (>= 2) — rencana Sprint 2
- Pencarian `lr` (`1e-4`, `3e-4`, `5e-4`), `dropout` (`0.3`, `0.4`, `0.5`), dan ukuran spektrogram (`64x64` vs `96x96`).
- Ablation 1: tanpa `cabang_stat` (spektrogram STFT saja) vs hybrid (STFT + `cabang_stat`).
- Ablation 2: backbone alternatif lebih ringan (`MobileNetV3-Small`) vs `ResNet-18`, serta beku total vs *fine-tune* `layer3–layer4`.
- Evaluasi 3 seed (`--seed 1`, `--seed 2`, `--seed 3`), ekspor ONNX (ukuran KB), dan latensi inferensi (ms).
