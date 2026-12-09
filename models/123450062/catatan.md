# Catatan model 123450062 (Jalur CNN — 1D CNN)

**Kasus Tim 26**: Deteksi penghalang aliran udara kipas (klasifikasi 4 kelas: 0%, 25%, 50%, 75%).  
**Masukan**: Sinyal multi-kanal getaran IMU (6 sumbu, 400 Hz) + arus kipas (1 kanal, 200 Hz → grid 400 Hz), jendela 1 detik (`[N, 400, 7]` → dinormalisasi ke `[N, 7, 400]`), protokol Sprint 2 dengan filter celah `≤ 50 ms` (`427` latih / `79` validasi `S0`, `711` uji lintas-blok).  
**Arsitektur**: `KipasCNN1D` (`models/123450062/model.py`) — 3 blok `Conv1d` (kanal `32 -> 64 -> 128`, kernel `11 -> 7 -> 5`, `BatchNorm1d`, `ReLU`, `MaxPool1d(2)` pada blok 1–2) + *dual global pooling* (`AdaptiveAvgPool1d + AdaptiveMaxPool1d`) + kepala linear `256 -> 4` (**59.236 parameter**, ukuran ONNX **232,9 KB**, latensi 1 jendela **0,53–1,11 ms** di CPU laptop).

## Penyempurnaan Sprint 2 & alasan optimizer / regularisasi

Dari temuan Sprint 1 (model mudah *overfit* ke sidik blok pada `427` jendela latih), Sprint 2 menaikkan regularisasi pada `run.py`:
- **Optimizer**: **AdamW** (`lr=1e-3`, `weight_decay=1e-3` dinaikkan dari `1e-4`) + `CosineAnnealingLR` (25 epoch) + *gradient clipping* (`max_norm=2.0`) + bobot kelas frekuensi-terbalik pada `CrossEntropyLoss` untuk menjaga metrik **F1-makro** saat kelas `75%` hanya memiliki `28` jendela latih (`2` validasi).
- **Regularisasi**: **Dropout** dinaikkan (`0.30 → 0.40`), **augmentasi derau Gaussian** dinaikkan (`0.02 → 0.06` + geser waktu siklik `±10` sampel), serta **label smoothing `0.05`**. Peningkatan ini menaikkan F1-makro lintas-blok (`S1`) dari `0.4125` menjadi `0.4283` (seed 1).
- **Kepatuhan `--final`**: seluruh eksperimen tidak menjalankan `--final` (`n_test = 0`, tidak ada `pred_test.npy`).

## Pencarian konfigurasi penyempurnaan (S0 vs S1, `seed = 1`, protokol `≤ 50 ms`)

| Varian | Konfigurasi utama | `S0` `acc` | `S0` `macro_f1` | `S1` `acc` | `S1` `macro_f1` | Catatan |
|---|---|---|---|---|---|---|
| `cnn_s1_lama` | `k=(11,7,5)`, `drop=0.30`, `wd=1e-4`, `noise=0.02`, `ls=0` | 0.6456 | 0.6420 | 0.4768 | 0.4125 | Konfigurasi Sprint 1 |
| **`cnn_s2_reg` (terpilih)** | **`k=(11,7,5)`, `drop=0.40`, `wd=1e-3`, `noise=0.06`, `ls=0.05`** | **0.6709** | **0.5357** | **0.5345** | **0.4283** | **Tertinggi di S1 (dipilih untuk 3 seed)** |
| `cnn_s2_k7` | `ch=(32,64,64)`, `k=(7,7,7)`, `drop=0.35`, `ls=0.05` | 0.6835 | 0.6576 | 0.5232 | 0.4108 | Lebih tinggi di S0, lebih rendah di S1 |
| `cnn_s2_k15` | `k=(15,11,7)`, `drop=0.40`, `ls=0.05` | 0.7215 | 0.6314 | 0.5091 | 0.4009 | Kernel lebar rentan *overfit* ke blok |

---

## Ablation Sprint 2 (`models/123450062/eksperimen_sprint2.py`, protokol `≤ 50 ms`, `seed = 1`)

### Ablation 1 — Validasi dalam-blok (`S0`) vs lintas-blok (`S1`) *(utama)*

- `S0`: split protokol standar `src.protokol.data.muat()` (`427` latih / `79` validasi di dalam `blok 1–4`).
- `S1`: latih seluruh `blok 1–4` (`506` jendela, `ulangan_blok 1`), evaluasi lintas pemasangan kertas pada `blok 5–8` (`711` jendela, `ulangan_blok 2`) tanpa `--final`.

| Model | `S0` `acc` | `S0` `macro_f1` | `S1` `acc` | `S1` `macro_f1` | Selisih `S1 - S0` (F1) |
|---|---|---|---|---|---|
| `CNN 1-D` (`cnn_s2_reg`, seed 1) | 0.6709 | 0.5357 | **0.5345** | **0.4283** | −0.1074 |
| `CNN 1-D` (`cnn_s2_reg`, 3 seed) | 0.6920 ± 0.0263 | 0.5797 ± 0.0513 | **0.5138 ± 0.0370** | **0.4137 ± 0.0250** | **−0.1660** |
| `SVM-linear` (`Statistik + FFT`) | 0.7342 | 0.6690 | 0.3854 | 0.2739 | −0.3951 |
| `SVM-rbf` (`Statistik + FFT`) | 0.4557 | 0.2987 | 0.3699 | 0.2346 | −0.0641 |

**Kesimpulan**: Performa lintas-blok (`S1`) turun `0,166` F1-makro dibanding dalam-blok (`S0`) pada CNN karena sidik blok/pemasangan kertas (`NMI(blok, kelas) = 1,0`; sidik blok kelas berpenghalang `0,894–0,937` di `reports/diagnostik_sprint2.md`), namun CNN (`0,4137 ± 0,0250`) tetap di atas tebakan acak 4 kelas (`0,25`) dan melampaui `SVM-linear` (`0,2739`).

### Ablation 2 — Getaran saja vs Arus saja vs Keduanya pada `S1` *(utama)*

| Varian (`cnn_s2_reg`, `seed=1`) | Kanal | `S1` `acc` | `S1` `macro_f1` | Catatan |
|---|---|---|---|---|
| `X0`: Keduanya (IMU + arus) | 7 | 0.5345 | 0.4283 | Gabungan standar |
| **`X1`: Getaran IMU saja** | **6** | **0.5556** | **0.4352** | **Sedikit lebih unggul di S1 karena bebas pergeseran arus** |
| `X2`: Arus kipas saja | 1 | 0.2897 | 0.1913 | Gagal lintas-blok (di bawah tebakan acak `0.25`) |

**Kesimpulan**: Pada evaluasi lintas-blok `S1`, sinyal getaran IMU (`X1`, `0,4352`) membawa hampir seluruh informasi penghalang, sedangkan arus saja (`X2`, `0,1913`) gagal menggeneralisasi karena pergeseran *baseline* arus antar-blok (`10–25 mA`) dan perilaku non-monoton.

### Ablation 3 — Diagnostik Kecepatan (`120` vs `190` vs `255`) & Per-Kelas pada `S1` (`X0`, `seed=1`)

| Kecepatan (`kipas`) | `n` (`S1`) | `acc` | `macro_f1` |
|---|---:|---:|---:|
| `120` | 240 | 0.5958 | 0.4737 |
| `190` | 229 | 0.4978 | 0.3759 |
| `255` | 242 | 0.5083 | 0.3565 |

- **F1 per kelas pada `S1`**: `0%` = `0.6996`, `25%` = `0.6466`, **`50%` = `0.0000`**, `75%` = `0.3670`.
- **Kesimpulan**: Kelas `50%` runtuh total (`0,0000`) dan kecepatan tinggi (`255`: `0,3565`) paling terganggu lintas-blok akibat pergeseran *baseline* arus dan perbedaan pemasangan kertas.

### Ablation 4 — Non-DL (`SVM`) vs `CNN 1-D` (F1 `S1`, Latensi, & Ukuran)

| Model | `S1` `macro_f1` | Latensi 1 jendela (ms) | Ukuran Artefak |
|---|---:|---:|---|
| `SVM-linear` (`Statistik + FFT`) | 0.2739 | 1.510 ms | — (49 fitur) |
| `SVM-rbf` (`Statistik + FFT`) | 0.2346 | 1.296 ms | — (49 fitur) |
| **`CNN 1-D` (`cnn_s2_reg`, 3 seed)** | **0.4137 ± 0.0250** | **0.53–1.11 ms** | **232.9 KB (`results/123450062/model.onnx`)** |

**Kesimpulan**: Pada protokol `≤ 50 ms`, `CNN 1-D` lebih cepat pada inferensi 1 jendela dan lebih unggul `0,14` F1-makro dibanding `SVM` pada uji lintas-blok `S1`, meski tetap terbatas oleh data satu sesi (`506` latih) dan jatuhnya kelas `50%`.

---

## Hasil 3 Seed Konfigurasi Akhir (Protokol Sprint 2 `S0` `src.protokol.data.muat()`, Tanpa `--final`)

| Seed | `val_acc` | `val_macro_f1` | `S1` `macro_f1` (lintas-blok) | Latensi 1 jendela (ms) | Ukuran ONNX (KB) |
|---|---|---|---|---|---|
| 1 | 0.670886 | 0.535730 | 0.428306 | 0.528 | 232.9 |
| 2 | 0.721519 | 0.636054 | 0.427986 | 0.579 | 232.9 |
| 3 | 0.683544 | 0.567213 | 0.384805 | 1.107 | 232.9 |
| **Rerata ± SD** | **0.6920 ± 0.0263** | **0.5797 ± 0.0513** | **0.4137 ± 0.0250** | **0.738 ± 0.321** | **232.9** |

`data_hash` di `results/123450062/metrics.json`: `af7acc147432cbea131238eecc5f629e` (sama dengan `data/MANIFEST.json`).
