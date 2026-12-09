# Catatan model 123450122 (Jalur TL — Transfer Learning)

## Arsitektur & penyempurnaan Sprint 2
- **Masukan protokol Sprint 2**: `[N, 400, 7]` setelah filter celah `≤ 50 ms` pada jam ESP32 (`427` latih / `79` validasi / `711` uji — sebaran latih `[157, 114, 128, 28]`, validasi `[42, 22, 13, 2]`).
- **Representasi 2D + Cabang Statistik**:
  - Spektrogram log-STFT (`n_fft=64`, `hop_length=8`, jendela Hann) 7 kanal dikelompokkan menjadi citra 3-kanal RGB (`R` = akselerometer `ax, ay, az`, `G` = giroskop `gx, gy, gz`, `B` = `arus`), di-resize bilinear ke `[N, 3, 64, 64]`, lalu dinormalisasi hanya dengan statistik `X_train`.
  - Cabang statistik (`cabang_stat`: `mean`, `std`, `rms` per kanal → `21` fitur, dinormalisasi dari `X_train` saja) menjaga informasi level DC arus kipas dan amplitudo getaran.
- **Penyempurnaan Sprint 2**: menambah augmentasi derau Gaussian (`--noise-std 0.08`) pada spektrogram dan statistik saat latih, menaikkan dropout head ke `0.35`, `weight_decay=2e-2`, dan `epochs=25` untuk menekan *overfitting* pada `427` jendela latih.
- **Backbone & Strategi fine-tuning**: `ResNet-18` pralatih ImageNet-1K (`ResNet18_Weights.DEFAULT`) dengan `conv1`–`layer2` dibekukan (mode `eval()` untuk `BatchNorm2d`), sedangkan `layer3`, `layer4`, `cabang_stat`, dan `head` dilatih (`10.497.284` parameter terlatih).

## Alasan optimizer & regularisasi
- `AdamW` (`lr=3e-4`, `weight_decay=2e-2`) dengan `CosineAnnealingLR` menjaga kestabilan pembaruan adaptif pada *backbone* pralatih.
- Regularisasi: pembekuan `conv1`–`layer2` (`eval()`), `Dropout(0.35)`, `noise_std=0.08`, `label_smoothing=0.05`, serta bobot kelas terbalik terhadap frekuensi data latih untuk menjaga metrik **F1-makro**.

## Pencarian & Perbandingan Pembanding (Protokol Sprint 2, `n_val = 79`, `data_hash`: `af7acc147432cbea131238eecc5f629e`)
| Model / Jalur | Seed | `val_acc` | `val_macro_f1` | Durasi (s) | Catatan |
|---|---|---|---|---|---|
| Baseline linear (`src.common.baseline`) | 2026 | 0.708861 | 0.470486 | 1.3 | Batas bawah Sprint 2 |
| Pembanding non-DL (`src.protokol.pembanding_rf`) | 2026 | 0.544304 | 0.269345 | 4.3 | Statistik + FFT + RF (`0.728 ms/jendela`) |
| **TL ResNet-18 Hybrid (`models/123450122/run.py`)** | **1–3 (rerata ± sb)** | **0.5781 ± 0.0387** | **0.4778 ± 0.0638** | **141.6 ± 3.4** | Latensi `2.437 ± 0.074 ms/jendela` |

---

## Ablation Sprint 2 (1 Seed, `seed = 1`, Protokol `≤ 50 ms`, Tanpa `--final`)

### 1. Ablation Modalitas: Getaran saja vs Arus saja vs Keduanya (Saran #2)
| Varian | Perintah | `val_acc` | `val_macro_f1` | `kipas=120` F1 | `kipas=190` F1 | `kipas=255` F1 | Durasi (s) |
|---|---|---|---|---|---|---|---|
| **X0: Keduanya (konfigurasi akhir)** | `python models/123450122/run.py --seed 1` | 0.6203 | 0.5466 | 0.4605 | 0.3301 | 1.0000 | 145.5 |
| X1: Getaran 6 kanal saja | `python models/123450122/run.py --seed 1 --sensor getaran --tanpa-simpan` | 0.4430 | 0.3572 | 0.1531 | 0.2692 | 1.0000 | 147.6 |
| X2: Arus kipas saja | `python models/123450122/run.py --seed 1 --sensor arus --tanpa-simpan` | 0.8861 | 0.8561 | 1.0000 | 0.6275 | 0.2381 | 142.5 |

**Kesimpulan**: Pada validasi dalam-blok (`S0`), arus kipas saja (`X2`, `0.8561`) sangat mudah memisahkan level DC antar-blok latih (`blok 1–4`), tetapi rentan gagal lintas-blok karena pergeseran tegangan bus `10–25 mA` di `blok 5–8`, sedangkan getaran saja (`X1`, `0.3572`) jauh lebih lemah pada kecepatan rendah (`120`).

### 2. Ablation Komponen Arsitektur & Augmentasi TL
| Varian | Perintah | `val_acc` | `val_macro_f1` | Durasi (s) | Latensi (ms/jendela) |
|---|---|---|---|---|---|
| **T0: Hybrid + Augmentasi (konfigurasi akhir)** | `python models/123450122/run.py --seed 1` | 0.6203 | 0.5466 | 145.5 | 2.515 |
| T1: Tanpa augmentasi | `python models/123450122/run.py --seed 1 --no-augment --tanpa-simpan` | 0.4430 | 0.3508 | 143.4 | 2.355 |
| T2: Tanpa `cabang_stat` (STFT 2D saja) | `python models/123450122/run.py --seed 1 --no-stat --tanpa-simpan` | 0.5570 | 0.4169 | 139.2 | 3.555 |

**Kesimpulan**: Penambahan augmentasi Gaussian (`+0.1958` F1-makro vs `T1`) dan cabang statistik DC/RMS (`+0.1297` F1-makro vs `T2`) keduanya krusial mencegah *overfitting* dan mempertahankan level sinyal pada `ResNet-18`.

### 3. Catatan S0 vs S1, Sidik Blok, dan Kecepatan (`120` vs `255`)
- **Sidik blok (dari [diagnostik_sprint2.md](file:///c:/Users/melin/workbench-workspace/capstone-deep-learning/reports/diagnostik_sprint2.md))**: membedakan blok ulangan 1 vs 2 pada kelas penghalang yang sama menghasilkan akurasi `0.9710–0.9871` (`F1 = 0.8941–0.9374`) pada kelas berpenghalang (`25%/50%/75%`), dibandingkan `0.5595` (`F1 = 0.5180`) pada `tanpa penghalang`, sehingga skor validasi dalam-blok (`S0`) belum membuktikan pengenalan penghalang lintas-pemasangan.
- **Status `S1` (`--final`)**: sesuai arahan Sprint 2 (*"Jangan menjalankan `--final` (data uji) di Sprint 2"*), evaluasi lintas-blok pada blok uji `[5, 6, 7, 8]` belum disentuh dan menunggu koordinasi bersama pembimbing.
- **Diagnostik per kecepatan (`S0`, 3 seed)**: kecepatan `255` konsisten mencapai `F1 = 1.0000` (`n=9`), sedangkan kecepatan rendah/menengah (`120` F1 `0.1944–0.4605` dan `190` F1 `0.2854–0.3301`) paling sulit dibedakan.

---

## Hasil 3 Seed Konfigurasi Akhir (Protokol Sprint 2, Tanpa `--final`)
| Seed | `val_acc` | `val_macro_f1` | Epoch terbaik | Durasi (s) | Latensi (ms/jendela) | `kipas=120 / 190 / 255` F1 |
|---|---|---|---|---|---|---|
| 1 | 0.620253 | 0.546561 | 16/25 | 145.5 | 2.515 | 0.4605 / 0.3301 / 1.0000 |
| 2 | 0.569620 | 0.466487 | 11/25 | 139.6 | 2.367 | 0.3250 / 0.2945 / 1.0000 |
| 3 | 0.544304 | 0.420405 | 17/25 | 139.7 | 2.429 | 0.1944 / 0.2854 / 1.0000 |
| **Rerata ± SD** | **0.5781 ± 0.0387** | **0.4778 ± 0.0638** | — | **141.6 ± 3.4** | **2.437 ± 0.074** | — |

Batas berlaku: pada protokol Sprint 2 (`≤ 50 ms`), kelas minoritas `75%` (Blok 1) hanya menyisakan `28` jendela latih dan `2` jendela validasi (`[42, 22, 13, 2]`), sehingga simpangan baku antar-seed cukup besar (`±0.0638`) dan hasil akhir lintas-blok baru dapat dipastikan setelah evaluasi `--final` bersama pembimbing.
