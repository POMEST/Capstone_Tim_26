# Catatan Analis — Pembanding Non-Deep Learning (Tim 26)

Dokumen ini mencatat hasil ablation dan evaluasi 3 seed untuk pembanding non-*deep learning* Tim 26 (`src/protokol/pembanding_rf.py`: **Statistik + FFT + Random Forest**, 49 fitur) serta batas bawah `src/common/baseline.py` pada data primer meja (`data_hash: af7acc147432cbea131238eecc5f629e`).

## 1. Jalur Cepat Ablation S0 vs S1 dan Sensor (X0 / X1 / X2) — `seed=1`

- **S0 (dalam-blok)**: split standar `src.protokol.data.muat()` (`train=473`, `val=135` pada `blok 1–4`).
- **S1 (lintas-blok)**: latih seluruh `blok 1–4` (`608` jendela), evaluasi lintas pemasangan kertas pada `blok 5–8` (`774` jendela, tanpa `--final`).

| Varian Sensor | Dimensi Fitur | `S0` `acc` | `S0` `macro_f1` | `S1` `acc` | `S1` `macro_f1` | Catatan |
|---|---|---|---|---|---|---|
| `X0` (Semua: IMU + arus) | 49 | **0.7481** | **0.6583** | 0.3837 | 0.2499 | S1 jatuh setara acak (`0.25`) akibat *overfit* sidik blok |
| `X1` (Getaran IMU saja) | 42 | 0.5630 | 0.4478 | **0.3992** | **0.2718** | Sedikit lebih tahan pada S1 dibanding `X0` |
| `X2` (Arus kipas saja) | 7 | 0.4889 | 0.4576 | 0.2519 | 0.2056 | Paling lemah di S1 (pergeseran *baseline* arus antar-blok) |

**Diagnostik kecepatan pada `S1` (`X0`, `seed=1`)**:
- `kipas = 120`: `acc = 0.5000`, `macro_f1 = 0.3514`
- `kipas = 190`: `acc = 0.3150`, `macro_f1 = 0.1834`
- `kipas = 255`: `acc = 0.3346`, `macro_f1 = 0.2210`

## 2. Ablation Fitur (Statistik vs FFT vs Gabungan) — `seed=1`

| Varian Fitur (`--fitur`) | Dimensi | `S0` `acc` | `S0` `macro_f1` | `S1` `acc` | `S1` `macro_f1` |
|---|---|---|---|---|---|
| `semua` (Statistik + FFT) | 49 | **0.7481** | **0.6583** | 0.3837 | 0.2499 |
| `statistik` (RMS, puncak, kurtosis) | 21 | 0.6296 | 0.5007 | **0.4406** | **0.3287** |
| `fft` (4 pita energi 0–200 Hz) | 28 | 0.6963 | 0.5306 | 0.3721 | 0.2338 |

**Kesimpulan ablation fitur**: Pada evaluasi dalam-blok (`S0`), gabungan `statistik + FFT` terbaik (`0.6583`), tetapi pada evaluasi lintas-blok (`S1`) fitur `statistik` saja jauh lebih tahan (`0.3287` vs `0.2499`) karena energi pita FFT absolut sensitif terhadap pergeseran *baseline* antar-pemasangan kertas.

## 3. Ablation Bobot Kelas (`none` vs `balanced`) — `seed=1`

| `--class-weight` | `S0` `acc` | `S0` `macro_f1` | `S1` `acc` | `S1` `macro_f1` |
|---|---|---|---|---|
| `none` (default) | **0.7481** | **0.6583** | 0.3837 | 0.2499 |
| `balanced` | 0.7111 | 0.5709 | **0.4302** | **0.2918** |

**Kesimpulan bobot kelas**: `class_weight="balanced"` menaikkan `F1-makro` lintas-blok `S1` (`0.2499 → 0.2918`) karena kelas minoritas (`75%`) pada blok latih 1 tidak lagi tertindas, meski menurunkan `S0` (`0.6583 → 0.5709`).

## 4. Hasil 3 Seed Konfigurasi Akhir Non-DL (`src.protokol.pembanding_rf`, `S0`)

| Seed | `val_acc` | `val_macro_f1` | Latensi (ms/jendela) | Berkas |
|---|---|---|---|---|
| 1 | 0.748148 | 0.658329 | 1.955 | `results/pembanding_rf/metrics.json` |
| 2 | 0.703704 | 0.576190 | 0.532 | `results/pembanding_rf/metrics.json` |
| 3 | 0.703704 | 0.566008 | 0.639 | `results/pembanding_rf/metrics.json` |
| **Rerata ± SD** | **0.7185 ± 0.0257** | **0.6002 ± 0.0506** | **1.042 ± 0.793** | — |

Pembanding linear starter (`src.common.baseline --seed 2026`): `val_acc = 0.5556`, `val_macro_f1 = 0.5017`.
**Kesimpulan umum**: Pada `S0`, `pembanding_rf` mencapai `0.6002 ± 0.0506`, namun pada protokol lintas-blok `S1` jatuh ke `0.2499` (setara acak) dan masih di bawah `Bi-LSTM` (`S1 = 0.4679`), sehingga jalur non-DL ini berfungsi sebagai **batas bawah** dan belum cukup andal untuk purwarupa lintas-blok tanpa penyaringan fitur/blok lebih lanjut.
